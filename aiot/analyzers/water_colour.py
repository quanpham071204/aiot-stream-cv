"""Water colour: the colour of the water body, made comparable across lighting.

1. Water pixels: inside ``polygon`` (minus ``exclude`` boxes, the black border a stabilised frame gets when the
   camera moved, and, when the source also runs foam_coverage, minus this frame's foam mask), keep the darkest
   ``keep_darkest`` share by lightness. Glare and sky reflections are brighter than the water under them, so
   they fall out too; the darkest few %
   (``drop_darkest``: deep shadow, sensor noise) are dropped.
2. Lighting: ``white_ref`` is a region that is neutral grey in reality, e.g. an 18 % grey card screwed to the
   tank wall (best; ``ref_L: 50``) or a patch of bare concrete (only roughly neutral: its own tint is removed
   from the water too). Its colour cast is removed from the water (von Kries gains in
   linear RGB) and, with ``normalize_brightness``, the frame is scaled so the reference has the same lightness
   every time. Without ``white_ref`` the raw colour is reported (``balanced: false``).
3. The median Lab colour (L 0-100, a/b in CIELAB units) is smoothed over ``smooth_tau_s`` seconds and named:
   black / grey / brown / yellow / green / blue / red (``classify``).
4. Optional event ``water_colour_change`` when the named colour changes and the new one holds for
   ``confirm_s`` seconds (e.g. brown -> black: septic water).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import cv2
import numpy as np

from ..checks import number
from ..timeutil import iso
from . import Analyzer, AnalyzerResult

NAMES_VI = {"black": "đen", "grey": "xám", "brown": "nâu", "yellow": "vàng", "green": "xanh lá",
            "blue": "xanh dương", "red": "đỏ"}


def _poly_mask(shape, poly, boxes=()) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly, np.float64)).astype(np.int32)], 1)
    for x0, y0, x1, y1 in boxes:
        m[max(0, int(y0)):max(0, int(y1)), max(0, int(x0)):max(0, int(x1))] = 0
    return m.astype(bool)


def _ref_polygon(ref) -> list:
    """white_ref as a box [x0, y0, x1, y1] or a polygon [[x, y], ...]."""
    if len(ref) == 4 and all(isinstance(v, (int, float)) for v in ref):
        x0, y0, x1, y1 = ref
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return ref


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return 255.0 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def lab_of_bgr(bgr: np.ndarray) -> np.ndarray:
    """BGR (0-255, any float/uint8 array of shape (..., 3)) -> CIELAB (L 0-100, a, b)."""
    a = np.asarray(bgr, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_BGR2Lab).reshape(np.shape(bgr))


def classify(L: float, a: float, b: float, black_L: float = 22.0, grey_chroma: float = 7.0,
             yellow_L: float = 60.0) -> str:
    """Name a Lab colour. Dark first (any hue reads as black), then low chroma = grey, then by hue angle."""
    if L < black_L:
        return "black"
    c = math.hypot(a, b)
    if c < grey_chroma:
        return "grey"
    h = math.degrees(math.atan2(b, a)) % 360
    if 45 <= h < 100:                 # brown water on the dev clip: hue 78-81; pure red dye: ~30-40
        return "yellow" if L >= yellow_L else "brown"
    if 100 <= h < 200:
        return "green"
    if 200 <= h < 300:
        return "blue"
    return "red"


class WaterColour(Analyzer):
    name = "water_colour"
    event_type = "water_colour_change"

    def __init__(self, polygon: Sequence[Sequence[float]], exclude: Optional[Sequence] = None,
                 white_ref: Optional[Sequence] = None, normalize_brightness: bool = True, ref_L: float = 50.0,
                 keep_darkest: float = 0.4, drop_darkest: float = 0.03, smooth_tau_s: float = 5.0,
                 reset_after_s: float = 30.0, black_L: float = 22.0, grey_chroma: float = 7.0,
                 yellow_L: float = 60.0, confirm_s: Optional[float] = None, cooldown_s: float = 300.0,
                 min_pixels: int = 200, sample_step: int = 4):
        if polygon is None or len(polygon) < 3:
            raise ValueError("water_colour.polygon needs at least 3 points")
        if not 0 <= drop_darkest < keep_darkest <= 1:
            raise ValueError("water_colour: need 0 <= drop_darkest < keep_darkest <= 1")
        for name, v in (("smooth_tau_s", smooth_tau_s), ("reset_after_s", reset_after_s), ("cooldown_s", cooldown_s),
                        ("black_L", black_L), ("grey_chroma", grey_chroma), ("yellow_L", yellow_L),
                        ("confirm_s", 0 if confirm_s is None else confirm_s), ("min_pixels", min_pixels)):
            number(f"water_colour.{name}", v)
        if not 0 < ref_L <= 100:
            raise ValueError("water_colour.ref_L must be in (0, 100]")
        self.polygon, self.exclude = polygon, list(exclude or [])
        self.white_ref = _ref_polygon(white_ref) if white_ref is not None else None
        self.normalize_brightness, self.ref_L = normalize_brightness, float(ref_L)
        self.keep_darkest, self.drop_darkest = float(keep_darkest), float(drop_darkest)
        self.smooth_tau_s, self.reset_after_s = float(smooth_tau_s), float(reset_after_s)
        self.thresholds = dict(black_L=black_L, grey_chroma=grey_chroma, yellow_L=yellow_L)
        self.confirm_s, self.cooldown_s, self.min_pixels = confirm_s, float(cooldown_s), int(min_pixels)
        if int(sample_step) < 1:
            raise ValueError("water_colour.sample_step must be >= 1")
        self.sample_step = int(sample_step)  # use every n-th pixel in x and y (n=4: 1/16 of them, ~10x faster)
        self._masks: Optional[tuple] = None
        self.foam_mask: Optional[np.ndarray] = None    # set by the pipeline from foam_coverage (frame size)
        self.valid_mask: Optional[np.ndarray] = None   # set by the pipeline: False on the stabiliser's black border
        self.lab: Optional[np.ndarray] = None          # smoothed Lab
        self.colour: Optional[str] = None              # named smoothed colour
        self.gains: Optional[np.ndarray] = None
        self.last_water: Optional[np.ndarray] = None   # bool mask of the pixels used (frame size, sampled)
        self._last_t: Optional[float] = None       # last frame that had water
        self._clock_t: Optional[float] = None      # last frame of any kind
        self._stable: Optional[str] = None             # colour reported as the current state (for events)
        self._candidate: Optional[tuple[str, float]] = None
        self._last_event_t: Optional[float] = None

    # ---- pieces, also used by the tests and the lighting experiment ------------------------------------
    def masks(self, shape) -> tuple[np.ndarray, Optional[np.ndarray]]:
        if self._masks is None or self._masks[0] != shape[:2]:
            ref = _poly_mask(shape, self.white_ref) if self.white_ref is not None else None
            self._masks = (shape[:2], _poly_mask(shape, self.polygon, self.exclude), ref)
        return self._masks[1], self._masks[2]

    def balance_gains(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Per-channel gains (B, G, R in linear light) that make white_ref neutral at lightness ref_L."""
        _, ref = self.masks(frame.shape)
        if ref is None:
            return None
        k = self.sample_step
        px = frame[::k, ::k][ref[::k, ::k]].astype(np.float32)
        px = px[(px.max(axis=1) < 250) & (px.min(axis=1) > 5)]          # clipped pixels carry no colour
        if len(px) < 20:
            return None
        lin = srgb_to_linear(np.median(px, axis=0))
        grey = float(lin.mean())
        gains = grey / np.maximum(lin, 1e-4)
        if self.normalize_brightness:
            target_Y = ((self.ref_L + 16) / 116) ** 3                 # CIE Y of a neutral grey at L = ref_L
            gains *= target_Y / max(grey, 1e-4)
        return gains

    def measure(self, frame: np.ndarray) -> Optional[dict]:
        """Instant (unsmoothed) water colour of one frame, or None when too few water pixels."""
        water, _ = self.masks(frame.shape)
        if self.foam_mask is not None and self.foam_mask.shape == water.shape:
            water = water & ~self.foam_mask
        if self.valid_mask is not None and self.valid_mask.shape == water.shape:
            water = water & self.valid_mask
        gains = self.balance_gains(frame)
        k = self.sample_step
        if k > 1:
            sampled = np.zeros_like(water)
            sampled[::k, ::k] = True
            water = water & sampled
        px = frame[water].astype(np.float32)
        if not len(px) or len(px) < self.min_pixels:
            return None
        if gains is not None:
            px = linear_to_srgb(srgb_to_linear(px) * gains)
        lab = lab_of_bgr(px)
        L = lab[:, 0]
        lo, hi = np.quantile(L, [self.drop_darkest, self.keep_darkest])
        keep = (L >= lo) & (L <= hi)
        if int(keep.sum()) < self.min_pixels:
            return None
        sel = np.zeros(frame.shape[:2], bool)
        idx = np.flatnonzero(water.ravel())[keep]
        sel.ravel()[idx] = True
        self.last_water, self.gains = sel, gains
        return {"lab": np.median(lab[keep], axis=0), "pixels": int(keep.sum())}

    # ---- Analyzer interface ------------------------------------------------------------------------------
    def process(self, frame: np.ndarray, t: float) -> AnalyzerResult:
        if self._clock_t is not None and t < self._clock_t and self._last_event_t is not None:
            self._last_event_t += t - self._clock_t      # clock set back: keep the elapsed part of the cooldown
        self._clock_t = t
        m = self.measure(frame)
        if m is None:
            self._candidate = None
            return AnalyzerResult({"status": "no_water", "updated_at": iso(t)})
        stale = self.lab is None or self._last_t is None or not 0 <= t - self._last_t <= self.reset_after_s
        if stale:
            self._candidate = None
        if stale or self.smooth_tau_s == 0:
            self.lab = m["lab"]
        else:
            a = 1.0 - math.exp(-max(0.0, t - self._last_t) / self.smooth_tau_s)
            self.lab = a * m["lab"] + (1 - a) * self.lab
        self._last_t = t
        L, a_, b_ = (float(v) for v in self.lab)
        self.colour = classify(L, a_, b_, **self.thresholds)
        bgr = cv2.cvtColor(np.float32([[[L, a_, b_]]]), cv2.COLOR_Lab2BGR)[0, 0] * 255
        meas = {"status": "ok", "colour": self.colour, "colour_vi": NAMES_VI[self.colour],
                "lab": [round(L, 1), round(a_, 1), round(b_, 1)], "chroma": round(math.hypot(a_, b_), 1),
                "hue_deg": round(math.degrees(math.atan2(b_, a_)) % 360, 1),
                "hex": "#{:02x}{:02x}{:02x}".format(*(int(round(min(255, max(0, v)))) for v in bgr[::-1])),
                "balanced": self.gains is not None, "pixels": m["pixels"], "updated_at": iso(t)}
        return AnalyzerResult(meas, self._events(t, meas))

    def _events(self, t: float, meas: dict) -> list[dict]:
        if self.confirm_s is None:
            return []
        c = self.colour
        if self._stable is None:                      # first colour seen: the starting state, no event
            self._stable = c
            return []
        if c == self._stable:
            self._candidate = None
            return []
        if self._candidate is None or self._candidate[0] != c:
            self._candidate = (c, t)
        if t - self._candidate[1] < self.confirm_s:
            return []
        if self._last_event_t is not None and t - self._last_event_t < self.cooldown_s:
            return []
        prev, self._stable, self._candidate, self._last_event_t = self._stable, c, None, t
        return [{"from": prev, "to": c, "from_vi": NAMES_VI[prev], "to_vi": NAMES_VI[c],
                 "lab": meas["lab"], "hex": meas["hex"], "balanced": meas["balanced"]}]

    def draw(self, frame: np.ndarray) -> None:
        cv2.polylines(frame, [np.round(np.asarray(self.polygon)).astype(np.int32)], True, (255, 200, 0), 1)
        if self.white_ref is not None:
            cv2.polylines(frame, [np.round(np.asarray(self.white_ref)).astype(np.int32)], True, (255, 255, 255), 1)
        if self.lab is None:
            return
        bgr = cv2.cvtColor(np.float32([[self.lab]]), cv2.COLOR_Lab2BGR)[0, 0] * 255
        h = frame.shape[0]
        cv2.rectangle(frame, (8, h - 44), (44, h - 8), tuple(int(min(255, max(0, v))) for v in bgr), -1)
        cv2.rectangle(frame, (8, h - 44), (44, h - 8), (255, 255, 255), 1)
        cv2.putText(frame, f"water: {self.colour}", (52, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
