"""Per-source worker: stream -> tracker -> rules -> events, plus source-health events."""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter, deque
from typing import Optional

import numpy as np

from .analyzers import Analyzer
from .async_tracker import AsyncTracker
from .checks import number
from .events import EventStore
from .evidence import ClipRecorder, percentile
from .rules import ZoneIntrusionRule
from .stream import State, StreamSource
from .timeutil import clock_step, iso, now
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
            if v is not None and not number(name, v) > 0:
                raise ValueError(f"{name} must be > 0 or None")
        number("analyze_warmup_frames", analyze_warmup_frames, whole=True)
        self.analyze_fps, self.detect_fps = analyze_fps, detect_fps
        self.analyze_warmup_frames = analyze_warmup_frames
        self.frames_analysed = 0
        self.frames_detected = 0
        # optional hook called after every analysed frame with (observation, stabilised frame): evaluation scripts
        self.on_observation = None
        self._last_analysed_at: Optional[float] = None
        self._last_detect_try: Optional[float] = None   # attempts, failed ones included: they set the rate
        self._detect_tries = 0
        self._detect_error: Optional[str] = None
        self._last_tracks: list = []
        self._shape: Optional[tuple] = None
        self._warm_analysed = self._warm_detected = 0     # counts at the last change of resolution
        self._partial: Optional[dict] = None   # what is known about the frame being processed, None = no frame
        self._last_drawn: list[Analyzer] = []
        self._last_measurements: dict = {}
        # optional aiot.stabilize.Stabilizer: frames are warped onto the first frame's grid before the
        # detector, zone rules and analyzers see them, so ROIs drawn once stay on the water
        self.stabilizer = stabilizer
        self.analyzers = list(analyzers or [])
        self._analyzer_ms: dict[str, deque[float]] = {a.key: deque(maxlen=stats_window) for a in self.analyzers}
        self.analyzer_errors: Counter = Counter()
        self.tracker = tracker
        if isinstance(tracker, AsyncTracker) and detect_fps:
            tracker.expire_s = max(tracker.max_age_s, 2.0 / detect_fps)   # keep a result until the next one is due
        self.rules = rules
        self.store = store
        self.clips = clips
        if clips is not None and clips.on_status is None:
            clips.on_status = store.update_clip
        # a source that has never delivered a frame is reported offline after this long
        self.offline_grace_s = number("stream.offline_grace_s", offline_grace_s)
        self.latest_observation: Optional[dict] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.processing_fps = 0.0
        self.frames_processed = 0
        self.inference_errors = 0
        self.frame_errors = 0          # frames lost to an unexpected fault (the pipeline goes on)
        self.event_counts: Counter = Counter()
        self._infer_ms: deque[float] = deque(maxlen=stats_window)
        self._latency_ms: deque[float] = deque(maxlen=stats_window)
        self._last_done: Optional[float] = None
        self._prev_status: Optional[str] = None  # "online" / "offline" / "ended"
        self._started_mono: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "SourcePipeline":
        self._started_mono = time.monotonic()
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
        self._started_mono = time.monotonic()
        self.source.start()
        self._run(guard=False)          # an evaluation must fail loudly, not skip frames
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
            "uptime_s": round(time.monotonic() - self._started_mono, 1) if self._started_mono is not None else 0.0,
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
            "inference_errors": self.inference_errors + (
                self.tracker.errors if isinstance(self.tracker, AsyncTracker) else 0
            ),
            "frame_errors": self.frame_errors,
            "events": dict(self.event_counts),
            "clips_written": self.clips.clips_written if self.clips else 0,
            "clips_failed": self.clips.clips_failed if self.clips else 0,
        }

    def _emit(self, event_type: str, t: float, result: dict,
              frame: Optional[np.ndarray] = None, occurred_at: Optional[float] = None) -> Optional[dict]:
        """``t``: time of ``frame``; ``occurred_at``: time of the frame behind the event when that is an older one."""
        occurred_at = t if occurred_at is None else occurred_at
        step = clock_step()                 # one reading: the id and the times of an event must agree
        event_id = EventStore.new_id(self.source.source_id, occurred_at, step)
        clip, ev = None, None
        if self.clips is not None and frame is not None:
            try:
                clip = self.clips.start_clip(event_id, t)
            except Exception:  # noqa: BLE001 - the alarm matters more than its clip
                log.exception("[%s] could not start clip %s", self.source.source_id, event_id)
        try:
            ev = self.store.emit(self.source.source_id, event_type, occurred_at, result, frame,
                                 event_id=event_id, clip_name=clip, step=step)
        except Exception:  # noqa: BLE001 - a storage fault must not stop monitoring
            log.exception("[%s] event %s not stored: %s %s", self.source.source_id, event_id, event_type, result)
        self.event_counts[event_type] += 1
        return ev

    def _push_clip(self, annotated: Optional[np.ndarray], t: float) -> None:
        if self.clips is None:
            return
        try:
            if annotated is not None:
                self.clips.push(annotated, t)
        except Exception:  # noqa: BLE001 - evidence only
            log.exception("[%s] clip buffer failed", self.source.source_id)
        self.clips.finish_due(t)            # a frame that cannot be stored must not keep a clip open

    def _update_rule(self, rule: ZoneIntrusionRule, tracks: list, t: float, foam_mask) -> list[dict]:
        try:
            return rule.update(tracks, t, foam_mask=foam_mask)
        except Exception:  # noqa: BLE001 - one zone must not stop the others or the analyzers
            log.exception("[%s] zone %s failed", self.source.source_id, rule.zone_id)
            self.analyzer_errors[f"zone.{rule.zone_id}"] += 1
            return []

    def _annotate(self, frame: np.ndarray, tracks: list, drawn: list[Analyzer]) -> Optional[np.ndarray]:
        alert_ids = set().union(*(r.inside_ids for r in self.rules)) if self.rules else set()
        try:
            out = draw(frame, tracks, [(r.zone_id, r.polygon) for r in self.rules], alert_ids)
        except Exception:  # noqa: BLE001 - the alarm and its picture matter more than the overlay
            log.exception("[%s] drawing failed", self.source.source_id)
            try:
                out = frame.copy()
            except Exception:  # noqa: BLE001 - out of memory: the event is stored without a picture
                return None
        self._draw_analyzers(out, drawn)
        return out

    def _draw_analyzers(self, annotated: np.ndarray, drawn: list[Analyzer]) -> None:
        for a in drawn:
            try:
                a.draw(annotated)
            except Exception:  # noqa: BLE001 - an overlay fault must not stop monitoring
                log.exception("[%s] analyzer %s draw failed", self.source.source_id, a.key)

    def _run(self, guard: bool = True) -> None:
        while not self._stop.is_set():
            try:
                if not self._step():
                    break
            except Exception as e:  # noqa: BLE001 - last resort: a silent dead thread would look like a quiet tank
                if not guard:
                    raise
                if self._partial is not None:
                    self.frame_errors += 1
                log.exception("[%s] frame failed, going on with the next one", self.source.source_id)
                self.latest_observation = {"source_id": self.source.source_id, "status": "error",
                                           "error": str(e) or type(e).__name__, "measured_at": iso(now()),
                                           **(self._partial or {})}
                self._stop.wait(0.05)

    def _step(self) -> bool:
        """Wait for one frame and process it; False when the source has ended."""
        sid = self.source.source_id
        self._partial = None
        self._check_health()
        try:
            self.store.retry_unsaved()
        except Exception:  # noqa: BLE001 - housekeeping must not keep the next frame from being read
            log.exception("[%s] saving earlier events failed", sid)
        pkt = self.source.read(timeout=0.5)
        if pkt is None:
            if self.clips is not None:      # no frame waiting: close clips by the clock
                self.clips.finish_due(now())
            if self.source.state == State.ENDED:
                self._check_health()
                return False
            return True
        t0 = time.perf_counter()
        t = pkt.measured_at
        self._partial = {"measured_at": iso(t)}
        if pkt.frame.shape[:2] != self._shape:     # references are learnt again: give them consecutive frames
            self._shape = pkt.frame.shape[:2]
            self._last_tracks, self._last_drawn = [], []      # drawn for the other resolution
            self._warm_analysed, self._warm_detected = self.frames_analysed, self._detect_tries
        analyse = self._due(t, self.analyze_fps, self._last_analysed_at, self.frames_analysed - self._warm_analysed)
        detect = self._due(t, self.detect_fps, self._last_detect_try, self._detect_tries - self._warm_detected)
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
        tracks, infer_ms, fault = self._last_tracks, None, self._detect_error
        result_t, fresh = t, detect            # frame the tracks belong to; is this a new detection?
        background = isinstance(self.tracker, AsyncTracker)
        if background and not detect:          # its answer or failure can arrive between two submitted frames
            tracks, result_t, fresh = self.tracker.poll()
            fault = self.tracker.fault
        if not (analyse or detect or fresh or fault != self._detect_error):
            self._show_only(frame, pkt)
            return True
        if detect:
            self._last_detect_try = t          # a failing detector keeps its rate too
            self._detect_tries += 1
            fault = None
            try:
                if background:
                    tracks, result_t, fresh = self.tracker.submit(frame, t)
                    fault = self.tracker.fault
                else:
                    tracks = self.tracker.update(frame)
            except Exception as e:  # noqa: BLE001 - report, never treat as "nothing detected"
                log.exception("[%s] inference failed", sid)
                self.inference_errors += 1
                # Keep the error observation contract, but still run independent analyzers.
                fault = str(e) or type(e).__name__     # reported until a detection succeeds again
                tracks, fresh = [], False
            else:
                infer_ms = (time.perf_counter() - t0) * 1000
                self.frames_detected += 1
        self._detect_error = fault
        tracks = [tr for tr in tracks if all(map(math.isfinite, tr.bbox))]
        # seen before the resolution changed: the rules still count it, but its boxes do not fit this picture
        outdated = background and result_t is not None and self.tracker.shape != self._shape

        # analyzers first: a zone with foam_max needs this frame's foam mask
        measurements, analyzer_events, drawn = self._last_measurements, [], self._last_drawn
        if analyse:
            measurements, analyzer_events, drawn = self._run_analyzers(frame, t, valid=valid)
            self._last_analysed_at = t
            self.frames_analysed += 1
        self._partial.update(self._analyzer_fields(measurements))
        if self.stabilizer is not None:
            self._partial["camera"] = self.stabilizer.measurement()
        fired = []
        if fresh:                              # a repeated async result is not another sighting
            foam_mask = self._foam_mask(frame) if any(r.foam_max is not None for r in self.rules) else None
            fired = [(rule, ev) for rule in self.rules for ev in self._update_rule(rule, tracks, result_t, foam_mask)]
        elif background and result_t is None:      # async result missing or expired: nobody is in the zone
            for rule in self.rules:
                self._update_rule(rule, [], t, None)
        if outdated:
            tracks = []
        annotated = self._annotate(frame, tracks, drawn)
        self._last_tracks, self._last_drawn, self._last_measurements = tracks, drawn, measurements
        self._push_clip(annotated, t)
        for rule, payload in fired:
            self._emit(rule.event_type, t, payload, None if outdated else annotated, occurred_at=result_t)
        for event_type, payload in analyzer_events:
            self._emit(event_type, t, payload, annotated)

        latency_ms = self._frame_done(annotated, pkt)
        if self._detect_error is not None:
            self.latest_observation = {"source_id": sid, "status": "error", "error": self._detect_error,
                                       **self._partial}
            return True
        if background and (result_t is None or outdated):     # no valid detection: unknown, not "nothing there"
            self.latest_observation = {"source_id": sid, "status": "waiting", **self._partial}
            return True
        if infer_ms is not None:
            self._infer_ms.append(infer_ms)
        self.latest_observation = {
            "source_id": sid,
            "status": "ok",
            "seq": pkt.seq,
            "counts": dict(Counter(tr.cls_name for tr in tracks)),
            "tracks": [
                {"track_id": tr.track_id, "class": tr.cls_name, "confidence": round(tr.conf, 3),
                 "bbox": [round(v, 1) for v in tr.bbox],
                 "zones": [r.zone_id for r in self.rules if tr.track_id in r.inside_ids]}
                for tr in tracks
            ],
            "infer_ms": None if infer_ms is None else round(infer_ms, 1),
            "latency_ms": round(latency_ms, 1),
            **self._partial,
        }
        if analyse and self.on_observation is not None:
            self.on_observation(self.latest_observation, frame)
        return True

    @staticmethod
    def _analyzer_fields(measurements: dict) -> dict:
        out = {"analyzers": measurements}
        # flat copies: foam_coverage is the field the dashboard reads; tanks has one entry per tank, config order
        out.update({k: measurements[k] for k in ("foam_coverage", "tanks") if k in measurements})
        return out

    def _due(self, t: float, fps: Optional[float], last: Optional[float], done: int) -> bool:
        if fps is None or done < self.analyze_warmup_frames:
            return True
        # 1 ms slack: 12 frames at 24 fps are 0.4999.. s apart in float, still one 2 fps step
        return last is None or t < last or t - last >= 1.0 / fps - 1e-3

    def _show_only(self, frame: np.ndarray, pkt) -> None:
        """A frame between two analysed ones: last tracks, zones and analyzer overlays, no detection."""
        annotated = self._annotate(frame, self._last_tracks, self._last_drawn)
        self._push_clip(annotated, pkt.measured_at)
        self._frame_done(annotated, pkt)

    def _frame_done(self, annotated: np.ndarray, pkt) -> float:
        """Bookkeeping for every frame shown (analysed or not); returns its latency in ms."""
        done = now()
        if self._last_done is not None and done > self._last_done:
            # average the time per frame, not its inverse: frames finished in a burst would give far too high a rate
            dt = done - self._last_done
            self.processing_fps = 1.0 / (0.95 / self.processing_fps + 0.05 * dt) if self.processing_fps else 1.0 / dt
        self._last_done = done
        latency_ms = max(0.0, (done - pkt.received_at) * 1000)
        self.frames_processed += 1
        self._latency_ms.append(latency_ms)
        if annotated is not None:
            self.latest_frame = annotated
        return latency_ms

    def _foam_mask(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Foam of every tank on this camera (union), for zones with foam_max."""
        out = None
        for a in self.analyzers:
            if a.name == "foam_coverage" and getattr(a, "frame_mask", None) is not None:
                try:
                    m = a.frame_mask(frame.shape)
                except Exception:  # noqa: BLE001 - no mask: foam_max does not filter, the alarm is kept
                    log.exception("[%s] analyzer %s foam mask failed", self.source.source_id, a.key)
                    m = None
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
            t0 = time.perf_counter()
            try:
                if hasattr(a, "foam_mask"):            # water_colour: leave this tank's foam out of the water
                    a.foam_mask = foam_masks.get(a.tank_id)
                if hasattr(a, "valid_mask"):           # leave the warp border out
                    a.valid_mask = valid
                res = a.process(frame, t)
                if a.name == "foam_coverage" and res.measurement and res.measurement.get("status") == "ok":
                    foam_masks[a.tank_id] = a.frame_mask(frame.shape)
            except Exception as e:  # noqa: BLE001 - isolate analyzers from each other
                log.exception("[%s] analyzer %s failed", self.source.source_id, a.key)
                self.analyzer_errors[a.key] += 1
                err = {"status": "error", "error": str(e), "updated_at": iso(t)}
                if a.zone_key is not None:
                    slot.setdefault(a.name, []).append({"zone_id": a.zone_key, **err})
                else:
                    slot[a.name] = err
                continue
            self._analyzer_ms[a.key].append((time.perf_counter() - t0) * 1000)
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
            if self._started_mono is None or time.monotonic() - self._started_mono < self.offline_grace_s:
                return
            status = "offline"
        else:
            status = "offline"
        prev, self._prev_status = self._prev_status, status
        if status == prev or (prev is None and status == "online"):
            return
        event_type = {"online": "source_recovered", "offline": "source_offline", "ended": "source_ended"}[status]
        detail = {k: h[k] for k in ("state", "last_frame_age_s", "reconnects", "last_error")}
        self._emit(event_type, now(), detail)


def _r(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(v, 1)
