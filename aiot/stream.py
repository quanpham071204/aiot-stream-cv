"""Data streaming block: capture a camera/video stream, timestamp and buffer
frames, reconnect on failure and expose source health.

Works with webcams (uri "0"), RTSP/HTTP streams and video files. A video file
with realtime=True is paced at its native FPS so it behaves like a live camera.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from .checks import number
from .timeutil import now

log = logging.getLogger(__name__)


class State:
    CONNECTING = "connecting"
    RUNNING = "running"
    RECONNECTING = "reconnecting"
    ENDED = "ended"
    STOPPED = "stopped"


@dataclass
class FramePacket:
    source_id: str
    seq: int
    measured_at: float  # capture time (epoch s); cameras give no trusted clock, so this is grab time
    received_at: float  # time the ingest thread pushed it to the buffer
    frame: np.ndarray
    keep: bool = False   # learning frame: never dropped from the buffer
    quality: str = "ok"


def default_open(uri):
    """Open a capture; network streams get open/read timeouts so a dead camera can't hang the thread."""
    if isinstance(uri, str) and "://" in uri:
        return cv2.VideoCapture(uri, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
        ])
    return cv2.VideoCapture(uri)


class StreamSource:
    MAX_LATE_S = 2.0       # a video file further behind than this does not rush to catch up

    def __init__(
        self,
        source_id: str,
        uri,
        *,
        buffer_size: int = 4,
        reconnect_initial_s: float = 1.0,
        reconnect_max_s: float = 30.0,
        stale_after_s: float = 3.0,
        loop: bool = False,
        realtime: bool = True,
        open_fn: Optional[Callable] = None,
        keep_first: int = 0,
    ):
        # keep_first: the first N frames are never dropped, so references learnt at start-up (foam, overflow) come
        # from the first moments of the video even when the computer is too busy to keep up
        self.keep_first = number("analyze_warmup_frames", keep_first, whole=True)
        self.source_id = source_id
        uri = str(uri)
        self.uri = int(uri) if uri.isdigit() else uri
        self.is_file = isinstance(self.uri, str) and "://" not in self.uri
        self.reconnect_initial_s = number("stream.reconnect_initial_s", reconnect_initial_s)
        self.reconnect_max_s = number("stream.reconnect_max_s", reconnect_max_s)
        self.stale_after_s = number("stream.stale_after_s", stale_after_s)
        self.loop = loop
        self.realtime = realtime
        self._open_fn = open_fn or default_open

        # health, pacing and fps use the monotonic clock: the wall clock can be set back or forward at any time
        self._last_frame_mono: Optional[float] = None
        self.buffer_size = max(1, number("stream.buffer_size", buffer_size, whole=True))
        self._buf: deque[FramePacket] = deque()
        self._keep_left = self.keep_first          # learning frames still to come
        self._shape: Optional[tuple] = None
        self._resume_at = 0.0                      # looping file: when the first frame of the next round is due
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.state = State.CONNECTING
        self.frames_received = 0
        self.frames_dropped = 0
        self.reconnects = 0
        self.last_frame_at: Optional[float] = None
        self.last_error: Optional[str] = None
        self._fps_ema: Optional[float] = None
        self._seq = 0

    # ---- public API -------------------------------------------------------
    def start(self) -> "StreamSource":
        self._thread = threading.Thread(target=self._run, name=f"stream-{self.source_id}", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=5)
        self.state = State.STOPPED

    def read(self, timeout: float = 1.0) -> Optional[FramePacket]:
        """Oldest buffered frame, or None if nothing arrived within timeout."""
        with self._cond:
            if not self._buf:
                self._cond.wait(timeout)
            return self._buf.popleft() if self._buf else None

    def health(self) -> dict:
        age = None if self._last_frame_mono is None else time.monotonic() - self._last_frame_mono
        healthy = self.state == State.RUNNING and age is not None and age <= self.stale_after_s
        return {
            "source_id": self.source_id,
            "uri": str(self.uri),
            "state": self.state,
            "healthy": healthy,
            "fps": round(self._fps_ema, 1) if self._fps_ema else 0.0,
            "frames_received": self.frames_received,
            "frames_dropped": self.frames_dropped,
            "buffered": len(self._buf),
            "reconnects": self.reconnects,
            "last_frame_age_s": round(age, 2) if age is not None else None,
            "last_error": self.last_error,
        }

    # ---- ingest thread ----------------------------------------------------
    def _run(self) -> None:
        backoff = self.reconnect_initial_s
        while not self._stop.is_set():
            cap = self._open()
            if self._stop.is_set():        # stopped while the camera was being opened
                if cap is not None:
                    self._release(cap)
                break
            if cap is not None:
                ended, got_frames = self._pump(cap)
                self._release(cap)
                if self._stop.is_set():
                    break
                if got_frames:
                    backoff = self.reconnect_initial_s
                if ended and self.loop and got_frames:
                    continue
                if ended and not self.loop:   # a looping file that gives no frame at all backs off below
                    self.state = State.ENDED
                    with self._cond:
                        self._cond.notify_all()
                    log.info("[%s] end of file", self.source_id)
                    return
            self.state = State.RECONNECTING
            self.reconnects += 1
            log.warning("[%s] %s; reconnect #%d in %.1fs", self.source_id, self.last_error, self.reconnects, backoff)
            self._stop.wait(backoff)
            backoff = min(backoff * 2, self.reconnect_max_s)

    def _open(self):
        cap = None
        try:
            cap = self._open_fn(self.uri)
            if cap is not None and cap.isOpened():
                return cap
            self.last_error = "open failed"
        except Exception as e:  # noqa: BLE001 - any backend error means "not connected"
            self.last_error = f"open error: {e}"
        if cap is not None:
            self._release(cap)
        return None

    def _release(self, cap) -> None:
        try:
            cap.release()
        except Exception:  # noqa: BLE001 - a broken backend must not end the ingest thread
            log.exception("[%s] capture release failed", self.source_id)

    def _declared_frames(self, cap) -> int:
        """Frame count written in a video file's header, 0 when unknown (or not a file)."""
        if not self.is_file:
            return 0
        try:
            return max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        except Exception:  # noqa: BLE001 - only used for a warning
            return 0

    def _pump(self, cap) -> tuple[bool, bool]:
        """Read until failure. Returns (end_of_file, received_any_frame)."""
        t0 = max(time.monotonic(), self._resume_at)
        n = 0
        period = None
        total = self._declared_frames(cap)
        while not self._stop.is_set():
            error = "read failed"
            try:
                if period is None:
                    fps = (cap.get(cv2.CAP_PROP_FPS) or 0) if self.is_file and self.realtime else 0
                    period = 1.0 / fps if fps > 0 else 0.0
                ok, frame = cap.read()
            except Exception as e:  # noqa: BLE001 - a decoder fault is a failed read, not the end of the thread
                ok, frame, error = False, None, f"read error: {e}"
                log.exception("[%s] capture read failed", self.source_id)
                self.last_error = error
            if not ok or frame is None or not np.size(frame):
                if self.is_file:
                    if n < total * 0.98 - 2 and error == "read failed":   # a decoder exception has its own message
                        self.last_error = f"file ended early: {n} of {total} frames"
                        log.warning("[%s] %s", self.source_id, self.last_error)
                    if period:
                        self._resume_at = t0 + n * period
                    return True, n > 0
                self.last_error = error
                return False, n > 0
            if period:
                wait = t0 + n * period - time.monotonic()
                if wait < -self.MAX_LATE_S:     # the computer slept or stalled: go on at the normal pace
                    t0 -= wait
                if wait > 0:
                    self._stop.wait(wait)
            if self._stop.is_set():       # read() may return long after stop(): stay stopped
                break
            n += 1
            self._push(frame, now())
            self.state = State.RUNNING  # recovery requires a frame from this connection
        return False, n > 0

    def _push(self, frame: np.ndarray, t: float) -> None:
        mono = time.monotonic()
        if self._last_frame_mono is not None:
            dt = mono - self._last_frame_mono
            if dt > 0:
                # average the time per frame, not its inverse: a burst would give far too high a rate
                self._fps_ema = 1.0 / dt if self._fps_ema is None else 1.0 / (0.95 / self._fps_ema + 0.05 * dt)
        self.last_frame_at, self._last_frame_mono = t, mono
        self.frames_received += 1
        self._seq += 1
        with self._cond:
            if frame.shape[:2] != self._shape:      # first frame or a new resolution: references are learnt (again)
                self._shape, self._keep_left = frame.shape[:2], self.keep_first
                for old in self._buf:
                    old.keep = False
            self._buf.append(FramePacket(self.source_id, self._seq, t, t, frame, keep=self._keep_left > 0))
            self._keep_left = max(0, self._keep_left - 1)
            while sum(not p.keep for p in self._buf) > self.buffer_size:
                self.frames_dropped += 1  # latest-frame policy: drop oldest when consumer is slow
                del self._buf[next(i for i, p in enumerate(self._buf) if not p.keep)]
            self._cond.notify()
