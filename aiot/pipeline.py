"""Per-source worker: stream -> tracker -> rules -> events, plus source-health events."""
from __future__ import annotations

import logging
import threading
import time
from collections import Counter, deque
from typing import Optional

import numpy as np

from .analyzers import Analyzer
from .events import EventStore
from .evidence import ClipRecorder, percentile
from .rules import ZoneIntrusionRule
from .stream import State, StreamSource
from .timeutil import iso
from .vision import draw

log = logging.getLogger(__name__)


class SourcePipeline:
    def __init__(self, source: StreamSource, tracker, rules: list[ZoneIntrusionRule], store: EventStore,
                 clips: Optional[ClipRecorder] = None, offline_grace_s: float = 10.0, stats_window: int = 1000,
                 analyzers: Optional[list[Analyzer]] = None, stabilizer=None):
        self.source = source
        # optional aiot.stabilize.Stabilizer: frames are warped onto the first frame's grid before the
        # detector, zone rules and analyzers see them, so ROIs drawn once stay on the water
        self.stabilizer = stabilizer
        self.analyzers = list(analyzers or [])
        self._analyzer_ms: dict[str, deque[float]] = {a.name: deque(maxlen=stats_window) for a in self.analyzers}
        self.analyzer_errors: Counter = Counter()
        self.tracker = tracker
        self.rules = rules
        self.store = store
        self.clips = clips
        if clips is not None and clips.on_status is None:
            clips.on_status = store.update_clip
        # a source that has never delivered a frame is reported offline after this long
        self.offline_grace_s = offline_grace_s
        self.latest_observation: Optional[dict] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.processing_fps = 0.0
        self.frames_processed = 0
        self.inference_errors = 0
        self.event_counts: Counter = Counter()
        self._infer_ms: deque[float] = deque(maxlen=stats_window)
        self._latency_ms: deque[float] = deque(maxlen=stats_window)
        self._last_done: Optional[float] = None
        self._prev_status: Optional[str] = None  # "online" / "offline" / "ended"
        self._started_at: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "SourcePipeline":
        self._started_at = time.time()
        self.source.start()
        self._thread = threading.Thread(target=self._run, name=f"pipe-{self.source.source_id}", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.source.stop()
        if self._thread:
            self._thread.join(timeout=5)
        if self.clips:
            self.clips.flush()

    @property
    def finished(self) -> bool:
        return self.source.state == State.ENDED and self._thread is not None and not self._thread.is_alive()

    def health(self) -> dict:
        return {**self.source.health(), "processing_fps": round(self.processing_fps, 1)}

    def metrics(self) -> dict:
        """Run statistics for the report: throughput, latency percentiles, drops, events."""
        def stats(values):
            v = list(values)
            return {"p50": _r(percentile(v, 50)), "p95": _r(percentile(v, 95)), "max": _r(max(v) if v else None)}

        h = self.source.health()
        received = h["frames_received"]
        return {
            "source_id": self.source.source_id,
            "uptime_s": round(time.time() - self._started_at, 1) if self._started_at else 0.0,
            "frames_received": received,
            "frames_processed": self.frames_processed,
            "frames_dropped": h["frames_dropped"],
            "drop_rate": round(h["frames_dropped"] / received, 3) if received else None,
            "input_fps": h["fps"],
            "processing_fps": round(self.processing_fps, 1),
            "infer_ms": stats(self._infer_ms),
            "analyzer_ms": {name: stats(v) for name, v in self._analyzer_ms.items()},
            "analyzer_errors": dict(self.analyzer_errors),
            "latency_ms": stats(self._latency_ms),
            "reconnects": h["reconnects"],
            "inference_errors": self.inference_errors,
            "events": dict(self.event_counts),
            "clips_written": self.clips.clips_written if self.clips else 0,
            "clips_failed": self.clips.clips_failed if self.clips else 0,
        }

    def _emit(self, event_type: str, t: float, result: dict, frame: Optional[np.ndarray] = None) -> dict:
        event_id = EventStore.new_id(self.source.source_id, t)
        clip = None
        if self.clips is not None and frame is not None:
            clip = self.clips.start_clip(event_id, t)
        ev = self.store.emit(self.source.source_id, event_type, t, result, frame, event_id=event_id, clip_name=clip)
        self.event_counts[event_type] += 1
        return ev

    def _run(self) -> None:
        sid = self.source.source_id
        while not self._stop.is_set():
            self._check_health()
            if self.clips is not None:
                self.clips.finish_due(time.time())
            pkt = self.source.read(timeout=0.5)
            if pkt is None:
                if self.source.state == State.ENDED:
                    self._check_health()
                    break
                continue
            t0 = time.time()
            frame = pkt.frame
            if self.stabilizer is not None:
                try:
                    frame = self.stabilizer.apply(pkt.frame)
                except Exception:  # noqa: BLE001 - a stabiliser fault must not stop detection
                    log.exception("[%s] stabilisation failed, using the raw frame", sid)
            try:
                tracks = self.tracker.update(frame)
            except Exception as e:  # noqa: BLE001 - report, never treat as "nothing detected"
                log.exception("[%s] inference failed", sid)
                self.inference_errors += 1
                self.latest_observation = {"source_id": sid, "status": "error", "error": str(e),
                                           "measured_at": iso(pkt.measured_at)}
                continue
            infer_ms = (time.time() - t0) * 1000

            # analyzers first: a zone with foam_max needs this frame's foam mask
            measurements, analyzer_events, drawn = self._run_analyzers(frame, pkt.measured_at)
            foam_mask = self._foam_mask(frame) if any(r.foam_max is not None for r in self.rules) else None
            fired = [(rule, ev) for rule in self.rules
                     for ev in rule.update(tracks, pkt.measured_at, foam_mask=foam_mask)]
            alert_ids = set().union(*(r.inside_ids for r in self.rules)) if self.rules else set()
            annotated = draw(frame, tracks, [(r.zone_id, r.polygon) for r in self.rules], alert_ids)
            for a in drawn:
                a.draw(annotated)
            if self.clips is not None:
                self.clips.push(annotated, pkt.measured_at)
            for rule, payload in fired:
                self._emit(rule.event_type, pkt.measured_at, payload, annotated)
            for event_type, payload in analyzer_events:
                self._emit(event_type, pkt.measured_at, payload, annotated)

            done = time.time()
            if self._last_done is not None and done > self._last_done:
                inst = 1.0 / (done - self._last_done)
                self.processing_fps = 0.9 * self.processing_fps + 0.1 * inst if self.processing_fps else inst
            self._last_done = done
            latency_ms = (done - pkt.received_at) * 1000
            self.frames_processed += 1
            self._infer_ms.append(infer_ms)
            self._latency_ms.append(latency_ms)
            self.latest_frame = annotated
            self.latest_observation = {
                "source_id": sid,
                "status": "ok",
                "seq": pkt.seq,
                "measured_at": iso(pkt.measured_at),
                "counts": dict(Counter(t.cls_name for t in tracks)),
                "tracks": [
                    {"track_id": t.track_id, "class": t.cls_name, "confidence": round(t.conf, 3),
                     "bbox": [round(v, 1) for v in t.bbox],
                     "zones": [r.zone_id for r in self.rules if t.track_id in r.inside_ids]}
                    for t in tracks
                ],
                "infer_ms": round(infer_ms, 1),
                "latency_ms": round(latency_ms, 1),
                "analyzers": measurements,
            }
            if self.stabilizer is not None:
                self.latest_observation["camera"] = self.stabilizer.measurement()
            if "foam_coverage" in measurements:  # flat copy: the field the dashboard reads
                self.latest_observation["foam_coverage"] = measurements["foam_coverage"]

    def _foam_mask(self, frame: np.ndarray) -> Optional[np.ndarray]:
        for a in self.analyzers:
            if a.name == "foam_coverage" and getattr(a, "frame_mask", None) is not None:
                return a.frame_mask(frame.shape)
        return None

    def _run_analyzers(self, frame: np.ndarray, t: float, annotated: Optional[np.ndarray] = None):
        """Run every enabled analyzer; a failing one reports status=error (never a fake 0%).
        Returns measurements, events and the analyzers that succeeded (to draw later); with
        ``annotated`` they are drawn onto it at once."""
        measurements: dict[str, dict] = {}
        events: list[tuple[str, dict]] = []
        ok: list[Analyzer] = []
        for a in self.analyzers:
            t0 = time.time()
            try:
                res = a.process(frame, t)
            except Exception as e:  # noqa: BLE001 - isolate analyzers from each other
                log.exception("[%s] analyzer %s failed", self.source.source_id, a.name)
                self.analyzer_errors[a.name] += 1
                measurements[a.name] = {"status": "error", "error": str(e), "updated_at": iso(t)}
                continue
            self._analyzer_ms[a.name].append((time.time() - t0) * 1000)
            if res.measurement is not None:
                measurements[a.name] = res.measurement
            events.extend((a.event_type or a.name, payload) for payload in res.events)
            ok.append(a)
            if annotated is not None:
                a.draw(annotated)
        return measurements, events, ok

    def _check_health(self) -> None:
        h = self.source.health()
        if self.source.state == State.ENDED:
            status = "ended"
        elif h["healthy"]:
            status = "online"
        elif self._prev_status is None:
            # never seen a frame yet: only call it offline once the grace period is over,
            # so a slow-starting camera does not raise a false alarm
            if self._started_at is None or time.time() - self._started_at < self.offline_grace_s:
                return
            status = "offline"
        else:
            status = "offline"
        prev, self._prev_status = self._prev_status, status
        if status == prev or (prev is None and status == "online"):
            return
        event_type = {"online": "source_recovered", "offline": "source_offline", "ended": "source_ended"}[status]
        detail = {k: h[k] for k in ("state", "last_frame_age_s", "reconnects", "last_error")}
        self._emit(event_type, time.time(), detail)


def _r(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(v, 1)
