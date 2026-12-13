"""Overflow: watch a check zone OUTSIDE the tank wall (e.g. a dark drip tray).

The zone's empty look is learnt from the first ``learn_frames`` frames. A pixel
counts as changed when its grey level differs from that reference by more than
``diff_thresh`` - this catches clear water (wet surface darkens/reflects) as well
as foam. Hysteresis + consecutive-frame confirmation + cooldown make one event per
spill instead of one per frame:

- alarm starts once ``confirm_frames`` frames had a changed ratio >= ``on_ratio``
  (frames between ``off_ratio`` and ``on_ratio`` keep the count, a frame below
  ``off_ratio`` resets it) and no overflow event was raised in the last
  ``cooldown_s`` seconds;
- optional ``confirm_s`` for slow analysis rates (1-2 fps): also starts when every
  frame over ``confirm_s`` seconds, at least 2, was >= ``on_ratio``. Here the band in
  between does not count, and a gap above ``MAX_GAP_S`` starts over;
- alarm clears when the ratio drops below ``off_ratio`` (no event on clear).

Pixels outside the camera image (the black border left by the stabiliser, ``valid_mask``)
are neither learnt nor measured: the ratio is the changed share of the visible part of the
zone, and a zone less than ``MIN_VISIBLE`` visible is an error, never "quiet".

While the alarm is off and the zone is quiet the reference adapts slowly
(``adapt_rate``) to follow lighting drift.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import cv2
import numpy as np

from ..checks import number
from . import Analyzer, AnalyzerResult


class Overflow(Analyzer):
    name = "overflow"
    event_type = "overflow"
    MAX_GAP_S = 2.5   # frames further apart than this (signal lost) do not confirm each other by time
    MAX_COUNT_GAP_S = 10.0   # the same for the confirm_frames count (longer: it must also work below 1 fps)
    MIN_VISIBLE = 0.5        # share of the zone that must be inside the camera image

    def __init__(self, roi: Sequence[Sequence[float]], zone_id: str = "overflow_zone", diff_thresh: int = 30,
                 on_ratio: float = 0.15, off_ratio: float = 0.05, confirm_frames: int = 3,
                 cooldown_s: float = 30.0, learn_frames: int = 10, adapt_rate: float = 0.02, blur_px: int = 5,
                 confirm_s: Optional[float] = None):
        if roi is None or len(roi) < 3:
            raise ValueError("overflow.roi needs a polygon with at least 3 points")
        if not 0 <= off_ratio < on_ratio <= 1:
            raise ValueError("need 0 <= off_ratio < on_ratio <= 1")
        if confirm_s is not None and (isinstance(confirm_s, bool) or not math.isfinite(confirm_s) or confirm_s < 0):
            raise ValueError("overflow.confirm_s must be a finite number >= 0 or null")
        number("overflow.confirm_frames", confirm_frames, 1, whole=True)
        number("overflow.learn_frames", learn_frames, 1, whole=True)
        for name, v in (("diff_thresh", diff_thresh), ("cooldown_s", cooldown_s), ("adapt_rate", adapt_rate)):
            number(f"overflow.{name}", v)
        self.zone_id = zone_id
        self.polygon = np.array(roi, dtype=np.int32)
        self.diff_thresh = diff_thresh
        self.on_ratio, self.off_ratio = on_ratio, off_ratio
        self.confirm_frames = confirm_frames
        self.confirm_s = confirm_s
        self.cooldown_s = cooldown_s
        self.learn_frames = learn_frames
        self.adapt_rate = adapt_rate
        self.blur_px = blur_px | 1
        self._mask: Optional[np.ndarray] = None
        self.valid_mask: Optional[np.ndarray] = None   # set by the pipeline: False on the stabiliser's black border
        self._known: Optional[np.ndarray] = None       # pixels that were camera image in every learning frame
        self._last_t: Optional[float] = None          # last frame on which the zone was visible
        self._clock_t: Optional[float] = None         # last frame of any kind
        self._learn: list[np.ndarray] = []
        self.reference: Optional[np.ndarray] = None
        self.active = False
        self.ratio = 0.0
        self._streak = 0
        self._high_t0: Optional[float] = None     # unbroken run of frames >= on_ratio: first and last time
        self._high_t: Optional[float] = None
        self._last_fired: Optional[float] = None

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (self.blur_px, self.blur_px), 0).astype(np.float32)

    def _high_for(self, t: float) -> bool:
        """True when 2+ analysed frames without a break were >= on_ratio over confirm_s seconds."""
        if self.ratio < self.on_ratio:
            self._high_t0 = self._high_t = None
            return False
        if self._high_t is None or not 0 <= t - self._high_t <= self.MAX_GAP_S:   # new run, signal gap, clock jump
            self._high_t0 = self._high_t = t
            return False
        self._high_t = t
        return self.confirm_s is not None and t > self._high_t0 and t - self._high_t0 >= self.confirm_s

    def _visible(self, known: Optional[np.ndarray]) -> np.ndarray:
        """Zone pixels that are camera image now (and were while learning); too few of them is an error."""
        zone = self._mask.astype(bool)
        seen = zone
        v = self.valid_mask
        if v is not None and v.shape == zone.shape:
            # the blur mixes the border into its neighbours: step back by the blur radius
            seen = seen & (cv2.erode(v.astype(np.uint8), np.ones((self.blur_px, self.blur_px), np.uint8)) > 0)
        if known is not None:
            seen = seen & known
        if np.count_nonzero(seen) < self.MIN_VISIBLE * np.count_nonzero(zone):
            raise ValueError(f"overflow zone {self.zone_id!r}: too little of it is visible (camera moved)")
        return seen

    def process(self, frame: np.ndarray, t: float) -> AnalyzerResult:
        g = self._gray(frame)
        if self._mask is None or self._mask.shape != g.shape:
            self._mask = np.zeros(g.shape, np.uint8)
            cv2.fillPoly(self._mask, [self.polygon], 1)
            # new geometry: forget the old reference AND any half-confirmed / active alarm
            self._learn, self.reference, self._known = [], None, None
            self.active, self._streak, self.ratio = False, 0, 0.0
            self._high_t0 = self._high_t = None
        repeat = t == self._last_t              # frames read in a burst can share a timestamp: one sample
        if self._clock_t is not None and t < self._clock_t and self._last_fired is not None:
            self._last_fired += t - self._clock_t   # clock set back: keep the elapsed part of the cooldown
        self._clock_t = t
        if self._last_t is not None and not 0 <= t - self._last_t <= self.MAX_COUNT_GAP_S:
            self._streak = 0                    # gap (signal, view) or clock jump: frames before it confirm nothing
        if self.reference is None:
            visible = self._visible(None)
            self._last_t = t
            try:
                self._known = self._visible(self._known)
            except ValueError:                  # the border moved across the zone while learning: start over
                self._learn, self._known = [], visible
            self._learn.append(g)
            if len(self._learn) >= self.learn_frames:
                self.reference = np.median(np.stack(self._learn), axis=0).astype(np.float32)
                self._learn = []
            return AnalyzerResult(measurement={"status": "learning", "zone_id": self.zone_id})

        try:
            inside = self._visible(self._known)
        except ValueError:                      # nothing is known about this frame: confirm again from zero
            self._streak, self._high_t0, self._high_t = 0, None, None
            raise
        self._last_t = t
        changed = np.abs(g - self.reference) > self.diff_thresh
        self.ratio = float(np.count_nonzero(changed & inside)) / max(1, int(np.count_nonzero(inside)))

        by_time = self._high_for(t)
        events = []
        if self.active:
            if self.ratio < self.off_ratio:
                self.active, self._streak = False, 0
        else:
            if self.ratio >= self.on_ratio:
                self._streak += not repeat
            elif self.ratio < self.off_ratio:
                self._streak = 0
            # between off_ratio and on_ratio: keep the count (hysteresis band), so a rippling
            # spill that flickers around on_ratio is still confirmed
            if self._streak >= self.confirm_frames or by_time:
                if self._last_fired is None or t - self._last_fired >= self.cooldown_s:
                    self.active = True
                    self._last_fired = t
                    events.append({"zone_id": self.zone_id, "changed_ratio": round(self.ratio, 3),
                                   "on_ratio": self.on_ratio})
                # else: still cooling down -> stay pending and alert as soon as the cooldown ends,
                # instead of going silently "active" and losing this spill for good
            elif self.ratio < self.off_ratio:
                # quiet zone: follow slow lighting drift, but only on unchanged pixels so a spill
                # that creeps in slowly is not absorbed into the reference
                cv2.accumulateWeighted(g, self.reference, self.adapt_rate, mask=(~changed & inside).astype(np.uint8))
        return AnalyzerResult(
            measurement={"status": "ok", "zone_id": self.zone_id, "active": self.active,
                         "changed_ratio": round(self.ratio, 3)},
            events=events,
        )

    def draw(self, frame: np.ndarray) -> None:
        color = (0, 0, 255) if self.active else (0, 200, 255)
        cv2.polylines(frame, [self.polygon], True, color, 2)
        x, y = self.polygon[0]
        cv2.putText(frame, f"{self.zone_id} {self.ratio:.0%}", (int(x), max(12, int(y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
