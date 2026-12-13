"""Run the (slow) YOLO tracker off the main loop so it never stalls the light OpenCV analyzers.

``AsyncTracker`` has the same ``update(frame) -> list[Track]`` method as ``Tracker``,
so it can replace it: each call hands the newest frame to a worker thread (older pending
frames are replaced, never queued) and immediately returns the most recent finished result.
``submit`` also says which frame that result belongs to and whether it is new: the zone
rules must count one detection once, not once per video frame it is shown on.
``NullTracker`` is used when object detection is off.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

from .vision import Track

log = logging.getLogger(__name__)


class NullTracker:
    def update(self, frame: np.ndarray) -> list[Track]:
        return []


class AsyncTracker:
    def __init__(self, tracker, max_age_s: float = 5.0):
        self.tracker = tracker
        self.max_age_s = max_age_s  # a detection that takes longer than this is reported as a fault
        self.expire_s = max_age_s   # results older than this are dropped
        self._cv = threading.Condition()
        self._pending: Optional[tuple] = None       # (frame, capture time)
        self._result_t: Optional[float] = None      # capture time of the frame behind _tracks
        self._shape: Optional[tuple] = None         # height, width of that frame
        self.shape: Optional[tuple] = None          # the same for the result handed out last
        self._fresh = False                         # result not handed out by submit() yet
        self._tracks: list[Track] = []
        self._result_at: Optional[float] = None
        self.infer_ms: Optional[float] = None
        self.runs = 0
        self.errors = 0
        self.last_error: Optional[str] = None
        self._busy_since: Optional[float] = None    # start of the detection that is running now
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="async-tracker", daemon=True)
        self._thread.start()

    def update(self, frame: np.ndarray) -> list[Track]:
        return self.submit(frame, None)[0]

    def submit(self, frame: np.ndarray, t: Optional[float]) -> tuple[list[Track], Optional[float], bool]:
        """Queue ``frame`` (captured at ``t``); returns (latest tracks, capture time of their frame, new).

        ``new`` is True once per finished detection. No result yet, or an expired one: ([], None, False)."""
        with self._cv:
            self._pending = (frame, t)
            self._cv.notify()
            return self._take()

    def poll(self) -> tuple[list[Track], Optional[float], bool]:
        """The same answer as ``submit``, without queueing a frame."""
        with self._cv:
            return self._take()

    def _take(self) -> tuple[list[Track], Optional[float], bool]:
        if self._result_at is None or time.monotonic() - self._result_at > self.expire_s:
            return [], None, False
        fresh, self._fresh = self._fresh, False
        self.shape = self._shape
        return list(self._tracks), self._result_t, fresh

    @property
    def fault(self) -> Optional[str]:
        """Why there is no usable detection (last one failed, or the running one hangs); None when all is well."""
        with self._cv:
            if self._busy_since is not None and time.monotonic() - self._busy_since > self.max_age_s:
                return f"object detector has not answered for {self.max_age_s:g} s"
            return self.last_error

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                (frame, t), self._pending = self._pending, None
                t0 = self._busy_since = time.monotonic()
            try:
                tracks = self.tracker.update(frame)
            except Exception as e:  # noqa: BLE001 - keep the worker alive, surface the error
                log.exception("async tracker failed")
                with self._cv:
                    self.errors += 1
                    self.last_error = str(e) or type(e).__name__
                    self._busy_since = None
                continue
            with self._cv:
                self._tracks, self._result_t, self._fresh = tracks, t, True
                self._shape = np.shape(frame)[:2]
                self._result_at = time.monotonic()
                self.last_error = self._busy_since = None
                self.infer_ms = (self._result_at - t0) * 1000
                self.runs += 1
