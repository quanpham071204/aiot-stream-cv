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
                 analyzers: Optional[list[Analyzer]] = None, stabilizer=None,
                 analyze_fps: Optional[float] = None, detect_fps: Optional[float] = None,
                 analyze_warmup_frames: int = 10):
        self.source = source
        # analyze_fps: run the analyzers (foam, overflow...) on at most this many frames per second; detect_fps:
        # the same for the object detector and zone rules. The tank state changes over minutes, so 1-2 fps is
        # enough for the analyzers; objects drifting past need more. Frames in between are only stabilised with
        # the last transform and drawn with the last overlay, so the preview and evidence clips keep the camera
        # rate. None = every frame. The first analyze_warmup_frames frames are always analysed, so references
        # learnt from N frames (foam reference, overflow background) stay consecutive.
        for name, v in (("analyze_fps", analyze_fps), ("detect_fps", detect_fps)):
            if v is not None and not v > 0:
                raise ValueError(f"{name} must be > 0 or None")
        if analyze_warmup_frames < 0:
            raise ValueError("analyze_warmup_frames must be >= 0")
        self.analyze_fps, self.detect_fps = analyze_fps, detect_fps
        self.analyze_warmup_frames = analyze_warmup_frames
        self.frames_analysed = 0
        self.frames_detected = 0
        # optional hook called after every analysed frame with (observation, stabilised frame): evaluation scripts
        self.on_observation = None
        self._last_analysed_at: Optional[float] = None
        self._last_detected_at: Optional[float] = None
        self._last_tracks: list = []
        self._last_drawn: list[Analyzer] = []
        self._last_measurements: dict = {}
        # optional aiot.stabilize.Stabilizer: frames are warped onto the first frame's grid before the
        # detector, zone rules and analyzers see them, so ROIs drawn once stay on the water
        self.stabilizer = stabilizer
        self.analyzers = list(analyzers or [])
        self._analyzer_ms: dict[str, deque[float]] = {a.key: deque(maxlen=stats_window) for a in self.analyzers}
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

    def run_until_end(self) -> None:
        """Process in the calling thread until the source ends (recorded clips: evaluation and tests)."""
        self._started_at = time.time()
        self.source.start()
        self._run()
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
            "frames_analysed": self.frames_analysed,
            "frames_detected": self.frames_detected,
            "analyze_fps": self.analyze_fps,
            "detect_fps": self.detect_fps,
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
            t = pkt.measured_at
            analyse = self._due(t, self.analyze_fps, self._last_analysed_at, self.frames_analysed)
            detect = self._due(t, self.detect_fps, self._last_detected_at, self.frames_detected)
            frame, valid = pkt.frame, None
            if self.stabilizer is not None:
                try:
                    # camera drift is slow: estimate at the analysis rate, reuse the transform in between
                    frame = self.stabilizer.apply(pkt.frame) if analyse else self.stabilizer.warp(pkt.frame)
                    if analyse:   # the warp's black border is not scene: analyzers leave it out
                        valid = self.stabilizer.valid_mask(frame.shape)
                except Exception:  # noqa: BLE001 - a stabiliser fault must not stop detection
                    frame, valid = pkt.frame, None
                    log.exception("[%s] stabilisation failed, using the raw frame", sid)
            if not (analyse or detect):
                self._show_only(frame, pkt)
                continue
            tracks, infer_ms = self._last_tracks, None
            if detect:
                try:
                    tracks = self.tracker.update(frame)
                except Exception as e:  # noqa: BLE001 - report, never treat as "nothing detected"
                    log.exception("[%s] inference failed", sid)
                    self.inference_errors += 1
                    self.latest_observation = {"source_id": sid, "status": "error", "error": str(e),
                                               "measured_at": iso(t)}
                    continue
                infer_ms = (time.time() - t0) * 1000
                self._last_detected_at = t
                self.frames_detected += 1

            # analyzers first: a zone with foam_max needs this frame's foam mask
            measurements, analyzer_events, drawn = self._last_measurements, [], self._last_drawn
            if analyse:
                measurements, analyzer_events, drawn = self._run_analyzers(frame, t, valid=valid)
                self._last_analysed_at = t
                self.frames_analysed += 1
            fired = []
            if detect:
                foam_mask = self._foam_mask(frame) if any(r.foam_max is not None for r in self.rules) else None
                fired = [(rule, ev) for rule in self.rules for ev in rule.update(tracks, t, foam_mask=foam_mask)]
            alert_ids = set().union(*(r.inside_ids for r in self.rules)) if self.rules else set()
            annotated = draw(frame, tracks, [(r.zone_id, r.polygon) for r in self.rules], alert_ids)
            for a in drawn:
                a.draw(annotated)
            self._last_tracks, self._last_drawn, self._last_measurements = tracks, drawn, measurements
            if self.clips is not None:
                self.clips.push(annotated, t)
            for rule, payload in fired:
                self._emit(rule.event_type, t, payload, annotated)
            for event_type, payload in analyzer_events:
                self._emit(event_type, t, payload, annotated)

            latency_ms = self._frame_done(annotated, pkt)
            if infer_ms is not None:
                self._infer_ms.append(infer_ms)
            self.latest_observation = {
                "source_id": sid,
                "status": "ok",
                "seq": pkt.seq,
                "measured_at": iso(t),
                "counts": dict(Counter(tr.cls_name for tr in tracks)),
                "tracks": [
                    {"track_id": tr.track_id, "class": tr.cls_name, "confidence": round(tr.conf, 3),
                     "bbox": [round(v, 1) for v in tr.bbox],
                     "zones": [r.zone_id for r in self.rules if tr.track_id in r.inside_ids]}
                    for tr in tracks
                ],
                "infer_ms": None if infer_ms is None else round(infer_ms, 1),
                "latency_ms": round(latency_ms, 1),
                "analyzers": measurements,
            }
            if self.stabilizer is not None:
                self.latest_observation["camera"] = self.stabilizer.measurement()
            if "foam_coverage" in measurements:  # flat copy: the field the dashboard reads
                self.latest_observation["foam_coverage"] = measurements["foam_coverage"]
            if "tanks" in measurements:  # one entry per tank of this camera, in config order
                self.latest_observation["tanks"] = measurements["tanks"]
            if analyse and self.on_observation is not None:
                self.on_observation(self.latest_observation, frame)

    def _due(self, t: float, fps: Optional[float], last: Optional[float], done: int) -> bool:
        if fps is None or done < self.analyze_warmup_frames:
            return True
        # 1 ms slack: 12 frames at 24 fps are 0.4999.. s apart in float, still one 2 fps step
        return last is None or t - last >= 1.0 / fps - 1e-3

    def _show_only(self, frame: np.ndarray, pkt) -> None:
        """A frame between two analysed ones: last tracks, zones and analyzer overlays, no detection."""
        alert_ids = set().union(*(r.inside_ids for r in self.rules)) if self.rules else set()
        annotated = draw(frame, self._last_tracks, [(r.zone_id, r.polygon) for r in self.rules], alert_ids)
        for a in self._last_drawn:
            try:
                a.draw(annotated)
            except Exception:  # noqa: BLE001 - an overlay fault must not stop the preview
                log.exception("[%s] analyzer %s draw failed", self.source.source_id, a.name)
        if self.clips is not None:
            self.clips.push(annotated, pkt.measured_at)
        self._frame_done(annotated, pkt)

    def _frame_done(self, annotated: np.ndarray, pkt) -> float:
        """Bookkeeping for every frame shown (analysed or not); returns its latency in ms."""
        done = time.time()
        if self._last_done is not None and done > self._last_done:
            inst = 1.0 / (done - self._last_done)
            self.processing_fps = 0.9 * self.processing_fps + 0.1 * inst if self.processing_fps else inst
        self._last_done = done
        latency_ms = (done - pkt.received_at) * 1000
        self.frames_processed += 1
        self._latency_ms.append(latency_ms)
        self.latest_frame = annotated
        return latency_ms

    def _foam_mask(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Foam of every tank on this camera (union), for zones with foam_max."""
        out = None
        for a in self.analyzers:
            if a.name == "foam_coverage" and getattr(a, "frame_mask", None) is not None:
                m = a.frame_mask(frame.shape)
                if m is not None:
                    out = m if out is None else np.maximum(out, m)
        return out

    def _run_analyzers(self, frame: np.ndarray, t: float, annotated: Optional[np.ndarray] = None,
                       valid: Optional[np.ndarray] = None):
        """Run every enabled analyzer; a failing one reports status=error (never a fake 0%).
        Returns measurements, events and the analyzers that succeeded (to draw later); with
        ``annotated`` they are drawn onto it at once. ``valid`` (bool, frame size) marks the pixels that
        come from the camera image, None = all (no stabilisation border)."""
        measurements: dict = {}
        tanks: dict[str, dict] = {}            # tank_id -> {"tank_id", "name", analyzer name -> measurement}
        events: list[tuple[str, dict]] = []
        ok: list[Analyzer] = []
        foam_masks: dict = {}                  # tank_id (None = no tank) -> this frame's foam mask
        for a in self.analyzers:
            if a.tank_id is None:
                slot = measurements
            else:
                slot = tanks.setdefault(a.tank_id, {"tank_id": a.tank_id, "name": a.tank_name or a.tank_id})
            t0 = time.time()
            try:
                if hasattr(a, "foam_mask"):            # water_colour: leave this tank's foam out of the water
                    a.foam_mask = foam_masks.get(a.tank_id)
                if hasattr(a, "valid_mask"):           # foam / water colour: leave the warp border out
                    a.valid_mask = valid
                res = a.process(frame, t)
            except Exception as e:  # noqa: BLE001 - isolate analyzers from each other
                log.exception("[%s] analyzer %s failed", self.source.source_id, a.key)
                self.analyzer_errors[a.key] += 1
                err = {"status": "error", "error": str(e), "updated_at": iso(t)}
                if a.zone_key is not None:
                    slot.setdefault(a.name, []).append({"zone_id": a.zone_key, **err})
                else:
                    slot[a.name] = err
                continue
            self._analyzer_ms[a.key].append((time.time() - t0) * 1000)
            if a.name == "foam_coverage" and res.measurement and res.measurement.get("status") == "ok":
                foam_masks[a.tank_id] = a.frame_mask(frame.shape)
            if res.measurement is not None:
                if a.zone_key is not None:     # configured as a list: one entry per zone, in config order
                    slot.setdefault(a.name, []).append(res.measurement)
                else:
                    slot[a.name] = res.measurement
            for payload in res.events:
                if a.tank_id is not None:
                    payload = {**payload, "tank_id": a.tank_id}
                events.append((a.event_type or a.name, payload))
            ok.append(a)
            if annotated is not None:
                a.draw(annotated)
        if tanks:
            measurements["tanks"] = list(tanks.values())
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
