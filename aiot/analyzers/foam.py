"""Foam coverage (% of the tank surface covered by foam), plain OpenCV.

1. Warp the tank surface (4-point ROI) to a fixed top-down rectangle, so every
   pixel stands for about the same area and railings/sky are cut away.
2. A pixel is foam if its HSV colour falls inside one of the configured ranges
   (presets ``white``, ``brown``, ``grey``, ``shadow``), or - after calibration on
   the water - if it is clearly brighter than the water. Calibration is strongly
   recommended (it stops bright brown water from counting as brown foam):
   ``calibrate: first_frames`` learns the water brightness from the first
   ``calibrate_frames`` frames after start (start the camera on a calm, foam-free
   tank); ``calibrate: <path to image>`` uses a photo of the clean tank taken by the
   same camera at the same resolution.
   Optionally (``darker_than_local``) a colour match is dropped when it is clearly darker
   than its neighbourhood: foam is always the bright part of the surface, so brown
   water cells between brown foam, or grey water between white foam, are not foam.
   Water patches wider than the comparison window (``local_window_frac`` of the
   surface width) are not caught, and a scene that is all water stays as measured.
   Optionally (``brighter_than_local``) a fairly colourless pixel that is brighter than
   its neighbourhood counts as foam even without a colour match: dull grey-brown foam
   veins on dark water (advisor photo SH-bot-den-xam-05, traced by hand).
   ``surface_refine`` adds thin light veins with multiscale white top-hat, then
   separates bright foam from similarly coloured water only when two lightness
   modes are well separated. Set it to False to retain colour-only behaviour.
3. Morphological open/close removes speckle and fills foam patches.
4. Coverage = foam pixels / ROI pixels, smoothed with an exponential moving average.

``method: reference`` replaces step 2 with a per-pixel comparison against the clean tank:
the reference is the per-pixel maximum of brightness (V) and saturation (S) over the first
``calibrate_frames`` frames (``calibrate: first_frames``, the default for this method) or one
clean-tank photo. A pixel is foam if it is at least ``ref_brighter`` levels brighter than its
reference, or at least ``ref_saturated`` levels more saturated AND ``ref_saturated_brighter``
levels brighter. Sky reflections on clean water are already in the reference, so they no longer
count (the colour presets matched them: 36 % on a clean tank in a test clip); churned, turbid
water is more saturated but barely brighter, so it does not count either. It needs a foam-free
tank at start-up (or the photo); on a tank already covered in foam use the default ``colour``.

``polygon`` (optional, frame pixels) is the exact water outline: coverage is measured only on the
part of the warped ROI inside it, and ``exclude`` boxes ``[x0, y0, x1, y1]`` (watermarks, a jet of
water) are left out. The 4-point ``roi`` then only sets the top-down perspective.

No alert is raised: phase 1 only reports the measurement.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from ..checks import number
from ..timeutil import iso
from . import Analyzer, AnalyzerResult

# OpenCV HSV: H 0-179, S 0-255, V 0-255. Tuned on the advisor's 29 reference photos with a
# tank ROI each (scripts/foam_eval.py --rois scripts/foam_rois.json).
# "grey" and "shadow" catch foam under overcast sky / in shade; they also match grey concrete
# and bright grey water, so use them only with a tight tank-surface ROI.
PRESETS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "white": ((0, 0, 165), (179, 60, 255)),     # bright, nearly colourless
    "brown": ((5, 40, 135), (30, 200, 255)),    # tan / beige / golden foam, lighter than brown water
    "grey": ((0, 0, 115), (179, 30, 255)),      # dull grey-white foam (overcast light)
    "shadow": ((95, 0, 150), (125, 110, 255)),  # white foam tinted blue by shade / sky
}


class FoamCoverage(Analyzer):
    name = "foam_coverage"

    def __init__(self, roi: Optional[Sequence[Sequence[float]]] = None, warp_size: Sequence[int] = (320, 240),
                 colors: Sequence = ("white",), brighter_than_water: float = 40.0, kernel_px: int = 5,
                 smooth_alpha: float = 0.3, reset_after_s: float = 10.0, calibrate: Optional[str] = None,
                 calibrate_frames: int = 10, darker_than_local: Optional[float] = None,
                 local_window_frac: float = 0.25, brighter_than_local: Optional[float] = None,
                 local_max_saturation: int = 80, method: str = "colour",
                 polygon: Optional[Sequence[Sequence[float]]] = None, exclude: Optional[Sequence] = None,
                 ref_brighter: float = 30.0, ref_saturated: float = 30.0, ref_saturated_brighter: float = 20.0,
                 smooth_tau_s: Optional[float] = None, surface_refine: bool = True):
        for name, v in (("brighter_than_water", brighter_than_water), ("reset_after_s", reset_after_s),
                        ("ref_brighter", ref_brighter), ("ref_saturated", ref_saturated),
                        ("ref_saturated_brighter", ref_saturated_brighter), ("smooth_tau_s", smooth_tau_s),
                        ("darker_than_local", darker_than_local), ("brighter_than_local", brighter_than_local)):
            if v is not None:
                number(f"foam_coverage.{name}", v)
        if method not in ("colour", "reference"):
            raise ValueError("foam_coverage.method must be 'colour' or 'reference'")
        self.method = method
        self.surface_refine = surface_refine
        if method == "reference" and calibrate is None:
            calibrate = "first_frames"   # the reference method cannot run without a clean-tank reference
        if polygon is not None and len(polygon) < 3:
            raise ValueError("foam_coverage.polygon needs at least 3 points")
        self.polygon = None if polygon is None else np.array(polygon, dtype=np.int32)
        self.exclude = [tuple(int(v) for v in b) for b in (exclude or [])]
        if any(len(b) != 4 or b[2] <= b[0] or b[3] <= b[1] for b in self.exclude):
            raise ValueError("foam_coverage.exclude boxes are [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
        if min(ref_brighter, ref_saturated, ref_saturated_brighter) < 0:
            raise ValueError("foam_coverage.ref_* thresholds must be >= 0")
        self.ref_brighter, self.ref_saturated = float(ref_brighter), float(ref_saturated)
        self.ref_saturated_brighter = float(ref_saturated_brighter)
        self.ref_v: Optional[np.ndarray] = None   # per-pixel clean-tank brightness (method: reference)
        self.ref_s: Optional[np.ndarray] = None
        self._region_cache: Optional[tuple] = None
        if roi is not None and len(roi) != 4:
            raise ValueError("foam_coverage.roi needs exactly 4 corner points")
        if not 0 < smooth_alpha <= 1:
            raise ValueError("foam_coverage.smooth_alpha must be in (0, 1]")
        self.roi = _order_corners(roi) if roi is not None else None
        self.reset_after_s = float(reset_after_s)  # gap longer than this: restart smoothing from the new value
        self._last_t: Optional[float] = None
        self.warp_size = (int(warp_size[0]), int(warp_size[1]))
        if min(self.warp_size) < 8:
            raise ValueError("foam_coverage.warp_size must be at least 8x8 pixels")
        self.ranges = [_hsv_range(c) for c in colors]
        self.brighter_than_water = float(brighter_than_water)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px)) if kernel_px > 1 else None
        self.smooth_alpha = float(smooth_alpha)
        # smooth_tau_s: time constant of the moving average in seconds, the same at any analysis rate
        # (smooth_alpha is per analysed frame, so at 2 fps it lags ~12x longer than at 24 fps). Wins when set.
        if smooth_tau_s is not None and not smooth_tau_s >= 0:
            raise ValueError("foam_coverage.smooth_tau_s must be >= 0 (0 = no smoothing)")
        self.smooth_tau_s = None if smooth_tau_s is None else float(smooth_tau_s)
        if darker_than_local is not None and darker_than_local < 0:
            raise ValueError("foam_coverage.darker_than_local must be >= 0 (or omitted to turn it off)")
        if not 0 < local_window_frac <= 1:
            raise ValueError("foam_coverage.local_window_frac must be in (0, 1]")
        if brighter_than_local is not None and brighter_than_local <= 0:
            raise ValueError("foam_coverage.brighter_than_local must be > 0 (or omitted to turn it off)")
        self.darker_than_local = darker_than_local
        self.brighter_than_local = brighter_than_local
        self.local_max_saturation = int(local_max_saturation)
        # odd box, ~1/4 of the surface width; at least 3 speckle kernels wide (or the open step erases what the
        # local filters keep) and no larger than the surface itself
        w = max(3, int(round(self.warp_size[0] * local_window_frac)), 3 * max(1, kernel_px))
        w = min(w, min(self.warp_size))
        w = w if w % 2 else w - 1
        if (darker_than_local is not None or brighter_than_local is not None) and w < 3 * max(1, kernel_px):
            raise ValueError(f"foam_coverage.warp_size {self.warp_size} is too small for kernel_px={kernel_px} with "
                             f"the local filters: the shorter side must be >= {3 * kernel_px} px")
        self.local_window = (w, w)
        self.water_v: Optional[float] = None
        self.value: Optional[float] = None
        self.last_mask: Optional[np.ndarray] = None
        # calibration source: None (off), "first_frames", or a clean-tank image (applied at once)
        self._cal_samples: list[float] = []
        self._cal_valid: list[Optional[np.ndarray]] = []   # stabiliser border of each calibration frame
        self._ref_known: Optional[np.ndarray] = None       # reference method: pixels seen during calibration
        # set by the pipeline for each frame: False on the black border a stabilised frame gets (None = no border)
        self.valid_mask: Optional[np.ndarray] = None
        self._cal_mode: Optional[str] = None
        self._cal_shape: Optional[tuple] = None
        if calibrate is not None:
            if calibrate_frames < 1:
                raise ValueError("foam_coverage.calibrate_frames must be >= 1")
            self.calibrate_frames = int(calibrate_frames)
            if calibrate == "first_frames":
                self._cal_mode = "first_frames"
            else:
                img = None
                if Path(calibrate).is_file():  # imdecode(fromfile): unicode-safe paths on Windows
                    img = cv2.imdecode(np.fromfile(str(calibrate), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"foam_coverage.calibrate: cannot read clean-tank image {calibrate!r} "
                                     "(use 'first_frames' or an image path)")
                self.calibrate(img)  # applied now, so coverage()/mask() use it too

    # --- helpers -------------------------------------------------------------------------------------------------
    def surface(self, frame: np.ndarray) -> np.ndarray:
        """Top-down view of the tank surface (whole frame resized when no ROI is set)."""
        w, h = self.warp_size
        if self.roi is None:
            return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        m = cv2.getPerspectiveTransform(self.roi, dst)
        return cv2.warpPerspective(frame, m, (w, h), flags=cv2.INTER_AREA)

    BRIGHT_FOAM_V = 200    # uncalibrated: this bright is foam whatever its neighbourhood (darker_than_local)
    def _water_level(self, frame: np.ndarray) -> float:
        """Median brightness of the surface, leaving out pixels that look like white foam (bright, colourless).

        Median, not a low percentile: a low percentile follows the shaded part of clean water and then the sunlit
        part counts as foam. Leaving out white-foam pixels keeps the water level right when the tank already has
        white foam at start-up. Dull/brown foam at start-up is not recognised: start on a calm tank.
        """
        hsv = cv2.cvtColor(self.surface(frame), cv2.COLOR_BGR2HSV)
        lo, hi = PRESETS["white"]
        water = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)) == 0
        v = hsv[:, :, 2]
        seen = self._valid_surface(frame.shape)
        region = self.region(frame.shape)
        if region is not None:
            seen = region if seen is None else region & seen
        if seen is not None:
            if not seen.any():
                raise ValueError("foam_coverage: no measurable pixel for calibration")
            water, v = water[seen], v[seen]
        # almost all white: no water to measure, the darkest part is the best guess
        return float(np.median(v[water])) if water.mean() >= 0.1 else float(np.percentile(v, 5))

    def _check_shape(self, frame: np.ndarray) -> None:
        if self._cal_shape is not None and self._cal_shape[:2] != frame.shape[:2]:
            raise ValueError(f"foam_coverage was calibrated on a {self._cal_shape[1::-1]} frame but this frame is "
                             f"{frame.shape[1::-1]}; calibrate again with the same camera setting")

    def calibrate(self, clean_frame: np.ndarray) -> float:
        """Remember the brightness of the clean water surface (and, for ``method: reference``, the
        per-pixel reference); later frames must have the same size. Cancels a pending ``first_frames``."""
        self.water_v = self._water_level(clean_frame)
        hsv = cv2.cvtColor(self.surface(clean_frame), cv2.COLOR_BGR2HSV).astype(np.int16)
        self.ref_v, self.ref_s = hsv[:, :, 2], hsv[:, :, 1]
        self._cal_shape = clean_frame.shape
        self._ref_known = None
        if self._cal_mode == "first_frames":
            self._cal_mode, self._cal_samples, self._cal_valid = None, [], []
        return self.water_v

    def region(self, shape: tuple) -> Optional[np.ndarray]:
        """Warped mask of the measured area (``polygon`` minus ``exclude``), or None when neither is set."""
        if self.polygon is None and not self.exclude:
            return None
        h, w = shape[:2]
        if self._region_cache is None or self._region_cache[0] != (h, w):
            pm = np.zeros((h, w), np.uint8)
            if self.polygon is None:
                pm[:] = 255
            else:
                cv2.fillPoly(pm, [self.polygon], 255)
            for x0, y0, x1, y1 in self.exclude:
                pm[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0
            ww, wh = self.warp_size
            if self.roi is None:
                r = cv2.resize(pm, (ww, wh), interpolation=cv2.INTER_NEAREST)
            else:
                dst = np.array([[0, 0], [ww - 1, 0], [ww - 1, wh - 1], [0, wh - 1]], dtype=np.float32)
                r = cv2.warpPerspective(pm, cv2.getPerspectiveTransform(self.roi, dst), (ww, wh),
                                        flags=cv2.INTER_NEAREST)
            if not r.any():
                raise ValueError("foam_coverage.polygon / exclude leave no pixel of the ROI to measure")
            self._region_cache = ((h, w), r > 0)
        return self._region_cache[1]

    def _valid_surface(self, shape: tuple) -> Optional[np.ndarray]:
        """``valid_mask`` warped like the surface (bool), or None when the whole frame is camera image."""
        v = self.valid_mask
        if v is None or v.shape != tuple(shape[:2]):
            h, w = shape[:2]
            if self.roi is None or (self.roi.min() >= 0 and (self.roi <= (w, h)).all()):
                return None
            v = np.ones((h, w), np.uint8)      # the part of the ROI outside the picture is not measured
        return self.surface(v.astype(np.uint8) * 255) >= 250   # edge cells blended with the border: left out

    def _area(self, shape: tuple) -> Optional[np.ndarray]:
        """Measured pixels of the warped surface: ``region`` minus the stabiliser border minus, for the reference
        method, pixels that were border in every calibration frame (no reference). None = all pixels."""
        r = self.region(shape)
        for extra in (self._valid_surface(shape), self._ref_known):
            if extra is not None:
                r = extra if r is None else (r & extra)
        return r

    REF_OPEN = np.ones((3, 3), np.uint8)    # tuned together with the ref_* thresholds on the test clips
    REF_CLOSE = np.ones((5, 5), np.uint8)

    def _reference_mask(self, hsv: np.ndarray) -> np.ndarray:
        if self.ref_v is None:
            raise ValueError("foam_coverage method 'reference' has no clean-tank reference yet "
                             "(still calibrating, or call calibrate())")
        hsv = hsv.astype(np.int16)
        dv, ds = hsv[:, :, 2] - self.ref_v, hsv[:, :, 1] - self.ref_s
        m = (dv >= self.ref_brighter) | ((ds >= self.ref_saturated) & (dv >= self.ref_saturated_brighter))
        m = m.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.REF_OPEN)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.REF_CLOSE)

    def mask(self, frame: np.ndarray) -> np.ndarray:
        self._check_shape(frame)
        surface = self.surface(frame)
        hsv = cv2.cvtColor(surface, cv2.COLOR_BGR2HSV)
        if self.method == "reference":
            m = self._reference_mask(hsv)
            return self._refine_surface(m, surface, hsv, frame.shape) if self.surface_refine else m
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.ranges:
            m |= cv2.inRange(hsv, lo, hi)
        if self.water_v is not None:
            above = hsv[:, :, 2].astype(np.float32) - self.water_v
            # calibrated: a colour match must also be somewhat brighter than the clean water
            # (bright sky reflections on clean water are not foam) ...
            m &= (above >= self.brighter_than_water / 2).astype(np.uint8) * 255
            # ... and anything clearly brighter than the water counts, whatever its colour (grey foam)
            m |= (above >= self.brighter_than_water).astype(np.uint8) * 255
        if self.kernel is not None:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel)
        if self.darker_than_local is None and self.brighter_than_local is None:
            return self._refine_surface(m, surface, hsv, frame.shape) if self.surface_refine else m
        v = hsv[:, :, 2].astype(np.float32)
        rel = v - cv2.blur(v, self.local_window)   # brightness relative to the neighbourhood
        above = None if self.water_v is None else v - self.water_v
        if self.darker_than_local is not None:
            # after the clean-up, so the open step does not erase what this leaves of thin foam lines.
            # Pixels that are foam by absolute brightness are kept: a shaded band of white foam next to
            # sunlit foam is darker than its neighbourhood but still foam.
            keep = rel >= -self.darker_than_local
            keep |= (above >= self.brighter_than_water) if above is not None else (v >= self.BRIGHT_FOAM_V)
            m &= keep.astype(np.uint8) * 255
        if self.brighter_than_local is not None:
            # dull grey-brown foam veins on dark water: no colour preset fits, but they are the
            # locally bright, fairly colourless part of the surface
            dull = hsv[:, :, 1] <= self.local_max_saturation
            add = (rel >= self.brighter_than_local) & dull
            if above is not None:  # calibrated: must also be brighter than the water itself (not a shadow edge)
                add &= above >= self.brighter_than_local
            add = add.astype(np.uint8) * 255
            if self.kernel is not None:
                add = cv2.morphologyEx(add, cv2.MORPH_OPEN, self.kernel)
            m |= add
        if self.kernel is not None:  # re-join foam split by small dark bubble gaps
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel)
        return self._refine_surface(m, surface, hsv, frame.shape) if self.surface_refine else m

    # Fixed on the development split; never adjusted from holdout/video-test results.
    MODE_GAP = 50.0
    MODE_SEPARATION = 0.6
    DENSE_COVERAGE = 0.85
    VEIN_CONTRAST = 24.0
    VEIN_SCALES = (7, 15, 31)
    MODE_BLEND = 0.5
    AMBER_HUE_LO = 5
    AMBER_HUE_HI = 30
    AMBER_SAT_MIN = 75
    AMBER_BRIGHT_SAT_MIN = 60
    AMBER_HUE_TOL = 8
    AMBER_SPONGE_ROUGH_MIN = 2.2
    AMBER_BRIGHT_FRAC_MIN = 0.40
    AMBER_MIN_AREA = 4
    AMBER_SPONGE_MASK_MIN = 0.35

    def _recover_dense_amber(self, mask: np.ndarray, shaded: np.ndarray, light: np.ndarray,
                             hue: np.ndarray, sat: np.ndarray, valid: np.ndarray,
                             cand_valid: np.ndarray, hi_cand: np.ndarray, lo_cand: np.ndarray,
                             cand_frac: float) -> tuple[bool, np.ndarray]:
        """Detect a dense yellow/amber foam sheet and recover shaded amber components."""
        if not (self.method == "colour" and self.water_v is None
                and cand_frac >= self.DENSE_COVERAGE and hi_cand.any() and lo_cand.any()):
            return False, shaded
        ksz = max(1, min(7, int(round(min(light.shape) * 0.06)) // 2 * 2 + 1))
        sheet = (cv2.morphologyEx(hi_cand.astype(np.uint8), cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))) > 0
                 if ksz > 1 else hi_cand)
        sheet_frac = float(sheet[valid].mean())
        h_hi, h_lo = float(np.median(hue[hi_cand])), float(np.median(hue[lo_cand]))
        s_hi = float(np.median(sat[hi_cand]))
        dense_amber = (sheet_frac >= 0.05
                       and self.AMBER_HUE_LO <= h_hi <= self.AMBER_HUE_HI
                       and self.AMBER_HUE_LO <= h_lo <= self.AMBER_HUE_HI
                       and _hue_gap(h_hi, h_lo) <= self.AMBER_HUE_TOL
                       and s_hi >= self.AMBER_BRIGHT_SAT_MIN)
        if not dense_amber:
            return False, shaded
        dropped = (cand_valid & (mask == 0) & (sat >= self.AMBER_SAT_MIN)
                   & (hue >= self.AMBER_HUE_LO) & (hue <= self.AMBER_HUE_HI))
        if not dropped.any():
            return True, shaded
        d_cnt, d_lbl, d_stats, _ = cv2.connectedComponentsWithStats(dropped.astype(np.uint8))
        d_rough = _component_roughness(light, dropped, d_lbl, d_cnt)
        k5 = np.ones((5, 5), np.uint8)
        dark_core = cv2.morphologyEx(((mask > 0) & lo_cand).astype(np.uint8), cv2.MORPH_OPEN, k5) > 0
        dil_dark = cv2.dilate(dark_core.astype(np.uint8), k5) > 0
        has_dark_core = float(dark_core[valid].mean()) >= 0.05
        keep_d = np.zeros(d_cnt, bool)
        for cid in range(1, d_cnt):
            x, y, bw, bh, _ = d_stats[cid]
            sl = (slice(y, y + bh), slice(x, x + bw))
            cm = d_lbl[sl] == cid
            keep_d[cid] = ((has_dark_core and bool((cm & dil_dark[sl]).any()))
                           or d_rough[cid] >= 1.2
                           or float(np.median(sat[sl][cm])) <= s_hi + 8)
        return True, shaded | ((keep_d[d_lbl] & valid).astype(np.uint8) * 255)

    def _recover_amber_pockets(self, mask: np.ndarray, result: np.ndarray, light: np.ndarray,
                               hue: np.ndarray, sat: np.ndarray, valid: np.ndarray,
                               cand_valid: np.ndarray) -> np.ndarray:
        """Recover enclosed shaded pockets and rough spongy bands of amber foam in multi-mode tanks."""
        bright = (result > 0) & valid
        if not (bright.any() and float(bright[valid].mean()) >= 0.15):
            return result
        amber_bright_frac = float(
            ((hue[bright] >= self.AMBER_HUE_LO) & (hue[bright] <= self.AMBER_HUE_HI)
             & (sat[bright] >= self.AMBER_BRIGHT_SAT_MIN)).mean()
        )
        if amber_bright_frac < self.AMBER_BRIGHT_FRAC_MIN:
            return result
        amber_miss = (cand_valid & (result == 0)
                      & (hue >= self.AMBER_HUE_LO) & (hue <= self.AMBER_HUE_HI)
                      & (sat >= self.AMBER_SAT_MIN))
        if not amber_miss.any():
            return result
        m_cnt, m_lbl, m_stats, _ = cv2.connectedComponentsWithStats(amber_miss.astype(np.uint8))
        m_rough = _component_roughness(light, amber_miss, m_lbl, m_cnt)
        k3 = np.ones((3, 3), np.uint8)
        k5 = np.ones((5, 5), np.uint8)
        miss_inner = cv2.erode(amber_miss.astype(np.uint8), k3) > 0
        non_cand = valid & (~cand_valid)
        h, w = result.shape
        keep_m = np.zeros(m_cnt, bool)
        for cid in range(1, m_cnt):
            x, y, bw, bh, area = m_stats[cid]
            if area < self.AMBER_MIN_AREA:
                continue
            y0, y1 = max(0, y - 2), min(h, y + bh + 2)
            x0, x1 = max(0, x - 2), min(w, x + bw + 2)
            sl = (slice(y0, y1), slice(x0, x1))
            cm = m_lbl[sl] == cid
            cm_u8 = cm.astype(np.uint8)
            perim = (cv2.dilate(cm_u8, k3) > 0) & (~cm) & valid[sl]
            nb_bright = (cv2.dilate(cm_u8, k5) > 0) & bright[sl]
            if not nb_bright.any():
                continue
            tb = int((perim & bright[sl]).sum())
            tw = int((perim & non_cand[sl]).sum())
            if tb == 0:
                continue
            h_c = float(np.median(hue[sl][cm]))
            h_b = float(np.median(hue[sl][nb_bright]))
            s_b = float(np.median(sat[sl][nb_bright]))
            if _hue_gap(h_c, h_b) > self.AMBER_HUE_TOL or s_b < self.AMBER_BRIGHT_SAT_MIN:
                continue
            enclosure = tb / max(tb + tw, 1)
            cm_in = cm & miss_inner[sl]
            l_std = float(light[sl][cm_in if cm_in.any() else cm].std())
            enclosed_ok = enclosure >= 0.75 and (m_rough[cid] >= 1.2 or l_std >= 3.0)
            sponge_ok = (enclosure >= 0.25 and tb >= 12
                         and m_rough[cid] >= self.AMBER_SPONGE_ROUGH_MIN
                         and l_std >= 5.0
                         and float((mask[sl][cm] > 0).mean()) >= self.AMBER_SPONGE_MASK_MIN)
            if enclosed_ok or sponge_ok:
                keep_m[cid] = True
        if keep_m.any():
            rec = keep_m[m_lbl].astype(np.uint8) * 255
            result = (result | rec) & (valid.astype(np.uint8) * 255)
        return result

    def _refine_surface(self, mask: np.ndarray, surface: np.ndarray,
                        hsv: np.ndarray, shape: tuple) -> np.ndarray:
        region = self._area(shape)
        valid = np.ones(mask.shape, bool) if region is None else region
        lab = cv2.cvtColor(surface, cv2.COLOR_BGR2LAB)
        light = lab[:, :, 0]
        if region is not None:
            # Extend measured pixels across masked boundaries, so excluded image
            # content cannot influence the new local contrast calculation.
            _, nearest = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5,
                                                         labelType=cv2.DIST_LABEL_PIXEL)
            light = light[valid][nearest - 1]
        detail = cv2.GaussianBlur(light, (3, 3), 0)
        value = hsv[:, :, 2].astype(np.float32)
        response = np.zeros_like(light)
        for size in self.VEIN_SCALES:
            size = min(size, min(light.shape) // 2 * 2 - 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            opened = cv2.morphologyEx(detail, cv2.MORPH_OPEN, kernel)
            # Smoothing suppresses water noise; the original pixel must also be
            # bright, otherwise a nearby foam/excluded patch creates a dark halo.
            contrast = cv2.min(cv2.subtract(detail, opened), cv2.subtract(light, opened))
            response = np.maximum(response, contrast)
        veins = (response >= np.maximum(self.VEIN_CONTRAST, light.astype(float) * 0.08))
        veins &= hsv[:, :, 1] <= self.local_max_saturation
        if self.method == "reference":
            veins &= value - self.ref_v >= self.ref_brighter
        elif self.water_v is not None:
            veins &= value - self.water_v >= self.brighter_than_water
        # Small almost-white, colourless glints are not new foam candidates.
        glint = (hsv[:, :, 1] <= 20) & (value >= 248) & valid
        count, labels, components, _ = cv2.connectedComponentsWithStats(glint.astype(np.uint8))
        small = np.zeros(count, bool)
        small[1:] = components[1:, cv2.CC_STAT_AREA] <= 20
        veins &= ~small[labels] & valid
        samples = light[valid]
        threshold, _ = cv2.threshold(samples, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        high = samples > threshold
        weight = high.mean()
        chroma = np.hypot(lab[:, :, 1].astype(float) - 128, lab[:, :, 2].astype(float) - 128)[valid]
        colour_gap = chroma[~high].mean() - chroma[high].mean() if 0 < weight < 1 else 0
        candidates = mask
        if self.method == "colour" and self.water_v is None:
            # Measure both colour modes before local contrast removes a shaded
            # band. Keep calibration authoritative when a clean-water level exists.
            candidates = np.zeros_like(mask)
            for lo, hi in self.ranges:
                candidates |= cv2.inRange(hsv, lo, hi)
            if self.kernel is not None:
                candidates = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, self.kernel)
                candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, self.kernel)
        hue, sat = hsv[:, :, 0], hsv[:, :, 1]
        cand_valid = (candidates > 0) & valid
        cand_frac = (float(cand_valid.sum()) / max(int(valid.sum()), 1)
                     if region is not None else float(np.mean(cand_valid)))
        dense_achromatic = cand_frac >= self.DENSE_COVERAGE and colour_gap < 5
        hi_cand = cand_valid & (light > threshold)
        lo_cand = cand_valid & (light <= threshold)
        # Restore low-saturation shade, but retain the local rejection of more
        # saturated brown-water cells even inside an otherwise dense layer.
        shaded = candidates & ((sat <= self.local_max_saturation).astype(np.uint8) * 255)
        dense_amber, shaded = self._recover_dense_amber(
            mask, shaded, light, hue, sat, valid, cand_valid, hi_cand, lo_cand, cand_frac
        )
        dense = dense_achromatic or dense_amber
        result = mask | shaded if dense else mask | (veins.astype(np.uint8) * 255)
        if self.method == "reference" or dense:
            return result
        # Compute statistics inside the measured water region only. A nearly
        # closed foam layer and a single mode must not be split by force.
        if 0.02 < weight < 0.98:
            low_center, high_center = samples[~high].mean(), samples[high].mean()
            gap = high_center - low_center
            separation = weight * (1 - weight) * gap * gap / max(float(samples.var()), 1e-6)
            lower = valid & (light <= threshold)
            if gap >= self.MODE_GAP and separation >= self.MODE_SEPARATION:
                matched = light[valid & (mask > 0)]
                if matched.size and np.mean(mask[lower] > 0) >= 0.12:
                    cut, _ = cv2.threshold(matched, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    hi = matched > cut
                    if hi.any() and (~hi).any() and matched[hi].mean() - matched[~hi].mean() >= 40:
                        threshold = (1 - self.MODE_BLEND) * threshold + self.MODE_BLEND * cut
                result &= ((light > threshold) & valid).astype(np.uint8) * 255
        if self.method == "colour" and self.water_v is None and not dense:
            result = self._recover_amber_pockets(mask, result, light, hue, sat, valid, cand_valid)
        return result

    def frame_mask(self, shape: tuple) -> Optional[np.ndarray]:
        """Last foam mask mapped back to frame pixels (boolean, ``shape[:2]``), or None before the first mask."""
        if self.last_mask is None:
            return None
        h, w = shape[:2]
        if self.roi is None:
            return cv2.resize(self.last_mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        ww, wh = self.warp_size
        dst = np.array([[0, 0], [ww - 1, 0], [ww - 1, wh - 1], [0, wh - 1]], dtype=np.float32)
        inv = cv2.getPerspectiveTransform(dst, self.roi)
        return cv2.warpPerspective(self.last_mask, inv, (w, h), flags=cv2.INTER_NEAREST) > 0

    def coverage(self, frame: np.ndarray) -> float:
        """Instant (unsmoothed) coverage in percent (of ``polygon`` minus ``exclude`` when set)."""
        r = self._area(frame.shape)
        if r is not None and not r.any():
            raise ValueError("foam_coverage: no measurable pixel left (camera moved off the tank surface?)")
        m = self.mask(frame)
        if r is None:
            self.last_mask = m
            return float(np.count_nonzero(m)) * 100.0 / m.size
        m[~r] = 0
        self.last_mask = m
        return float(np.count_nonzero(m)) * 100.0 / int(np.count_nonzero(r))

    # --- Analyzer API ----------------------------------------------------------------------------------------------
    def process(self, frame: np.ndarray, t: float) -> AnalyzerResult:
        self._check_shape(frame)
        if self._cal_mode == "first_frames":
            if self.method == "reference":
                self._cal_samples.append(cv2.cvtColor(self.surface(frame), cv2.COLOR_BGR2HSV))
                self._cal_valid.append(self._valid_surface(frame.shape))
            else:
                self._cal_samples.append(self._water_level(frame))
            self._cal_shape = frame.shape
            if len(self._cal_samples) < self.calibrate_frames:
                return AnalyzerResult(measurement={"status": "calibrating", "calibrated": False,
                                                   "frames_left": self.calibrate_frames - len(self._cal_samples),
                                                   "updated_at": iso(t)})
            if self.method == "reference":   # brightest each pixel got while clean: ripples, glints, sky
                stack = np.stack(self._cal_samples).astype(np.int16)
                self.ref_v, self.ref_s = stack[..., 2].max(axis=0), stack[..., 1].max(axis=0)
                # the border is black, so the max already ignores it; a pixel that was border in every
                # calibration frame has no reference and is left out of the measurement
                if all(v is not None for v in self._cal_valid):
                    self._ref_known = np.logical_or.reduce(self._cal_valid)
            else:
                self.water_v = float(np.median(self._cal_samples))
            self._cal_mode, self._cal_samples, self._cal_valid = None, [], []
        raw = self.coverage(frame)
        a = self.smooth_alpha
        if self.smooth_tau_s is not None and self._last_t is not None:
            dt = max(0.0, t - self._last_t)
            a = 1.0 if self.smooth_tau_s == 0 else 1.0 - math.exp(-dt / self.smooth_tau_s)
        stale = self._last_t is None or t - self._last_t > self.reset_after_s
        self.value = raw if self.value is None or stale else a * raw + (1 - a) * self.value
        self._last_t = t
        return AnalyzerResult(measurement={
            "status": "ok",
            "foam_coverage_pct": round(self.value, 1),
            "raw_pct": round(raw, 1),
            "calibrated": self.water_v is not None or self.ref_v is not None,
            "method": self.method,
            "updated_at": iso(t),
        })

    def draw(self, frame: np.ndarray) -> None:
        if self.polygon is not None:
            cv2.polylines(frame, [self.polygon], True, (255, 200, 0), 2)
        elif self.roi is not None:
            cv2.polylines(frame, [self.roi.astype(np.int32)], True, (255, 200, 0), 2)
        if self.value is not None:
            cv2.putText(frame, f"foam {self.value:.1f}%", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)


def _hue_gap(h1: float, h2: float) -> float:
    """Circular OpenCV hue distance in [0, 90] (OpenCV hue wraps at 180)."""
    diff = abs(float(h1) - float(h2)) % 180.0
    return min(diff, 180.0 - diff)


def _component_roughness(light: np.ndarray, binary: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """Mean adjacent |dL| per connected component 1..count-1 (eroded interior first, full fallback)."""
    if count <= 1:
        return np.zeros(max(count, 1), dtype=np.float64)
    lf = light.astype(np.float32)
    dh = np.abs(lf[:, 1:] - lf[:, :-1])
    dv = np.abs(lf[1:, :] - lf[:-1, :])
    lh, lv = labels[:, :-1], labels[:-1, :]
    same_h = (lh > 0) & (labels[:, 1:] == lh)
    same_v = (lv > 0) & (labels[1:, :] == lv)

    def _edge_stats(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eh = same_h & mask[:, :-1] & mask[:, 1:]
        ev = same_v & mask[:-1, :] & mask[1:, :]
        sums = np.bincount(lh[eh], weights=dh[eh], minlength=count) + np.bincount(
            lv[ev], weights=dv[ev], minlength=count
        )
        cnts = np.bincount(lh[eh], minlength=count) + np.bincount(lv[ev], minlength=count)
        return sums, cnts

    inner = cv2.erode(binary.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sums_in, cnts_in = _edge_stats(inner)
    sums_all, cnts_all = _edge_stats(binary > 0)
    use_in = cnts_in > 0
    cnts = np.where(use_in, cnts_in, cnts_all)
    sums = np.where(use_in, sums_in, sums_all)
    return np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0)


def _hsv_range(c) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(c, str):
        if c not in PRESETS:
            raise ValueError(f"unknown foam colour preset {c!r}; known: {sorted(PRESETS)}")
        lo, hi = PRESETS[c]
    else:
        lo, hi = c["lo"], c["hi"]
    limits = (179, 255, 255)
    if len(lo) != 3 or len(hi) != 3 or any(not 0 <= x <= m for v in (lo, hi) for x, m in zip(v, limits, strict=True)) \
            or any(a > b for a, b in zip(lo, hi, strict=True)):
        raise ValueError(f"bad HSV range {c!r}: need lo <= hi, H 0-179, S/V 0-255 (no hue wrap-around)")
    return np.array(lo, np.uint8), np.array(hi, np.uint8)


def _order_corners(pts) -> np.ndarray:
    """Return the 4 points as top-left, top-right, bottom-right, bottom-left, whatever order they came in.

    Sorted by angle around the centroid (clockwise on screen), then rotated so the top edge (the side
    whose two corners are highest in the image) comes first, left to right. Works for skewed /
    perspective quads where a plain x+y / y-x rule picks the same point twice, and for quads with a
    corner outside the frame (e.g. x < 0), where "corner nearest the origin" picks a bottom corner and
    turns the warped surface by 90 degrees.
    """
    p = np.array(pts, dtype=np.float32)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    edge_y = p[:, 1] + np.roll(p[:, 1], -1)       # edge i joins corner i and corner i+1
    top = np.flatnonzero(np.isclose(edge_y, edge_y.min()))
    start = int(top[np.argmin(p[top].sum(axis=1))])  # tie (diamond): the one nearer the origin
    p = np.roll(p, -start, axis=0)
    if len({tuple(q) for q in p.tolist()}) != 4 or cv2.contourArea(p) < 1 or not cv2.isContourConvex(p):
        raise ValueError("foam_coverage.roi corners must form a convex quadrilateral")
    return p
