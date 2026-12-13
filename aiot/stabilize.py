"""Camera stabilisation: map every frame back onto the first frame's pixel grid.

A camera on a railing drifts and shakes (a test clip drifted ~50 px and turned 1.8 deg in 10 s).
ROIs are drawn once on a still frame, so without this the foam ROI slides off the water and the
overflow zone "changes" just because the camera moved (two false overflow events in that clip).

How: ORB features on the still parts of the scene (tank wall, railing, pipes; the water and any
watermark are masked out with ``ignore`` / ``ignore_boxes``) are matched against the first frame,
and a similarity transform (shift + rotation + scale) is fitted with RANSAC. Every frame is
warped back by its inverse, so zones, ROIs and the detector all work in the first frame's
coordinates. Matching is always against the first frame, never frame-to-frame, so errors do not
add up. When too few features match (motion blur, someone in front of the lens) the last good
transform is kept and ``lost`` is counted.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import cv2
import numpy as np

log = logging.getLogger(__name__)


class Stabilizer:
    def __init__(self, ignore: Optional[Sequence[Sequence[Sequence[float]]]] = None,
                 ignore_boxes: Optional[Sequence[Sequence[int]]] = None, max_features: int = 4000,
                 min_matches: int = 12, min_inliers: int = 15, ransac_px: float = 4.0):
        self.ignore = [np.array(p, dtype=np.int32) for p in (ignore or [])]
        if any(len(p) < 3 for p in self.ignore):
            raise ValueError("stabilize.ignore polygons need at least 3 points")
        self.ignore_boxes = [tuple(int(v) for v in b) for b in (ignore_boxes or [])]
        if any(len(b) != 4 for b in self.ignore_boxes):
            raise ValueError("stabilize.ignore_boxes are [x0, y0, x1, y1]")
        if min_inliers < 3 or min_matches < 3:
            raise ValueError("stabilize.min_matches / min_inliers must be >= 3")
        self.min_matches, self.min_inliers, self.ransac_px = int(min_matches), int(min_inliers), float(ransac_px)
        self._orb = cv2.ORB_create(int(max_features))
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._shape: Optional[tuple] = None
        self._mask: Optional[np.ndarray] = None
        self._k0 = self._d0 = None
        self.h = np.eye(3)            # first-frame coords -> current frame coords
        self.inliers = 0
        self.lost = 0                 # frames where the transform could not be estimated

    def reset(self) -> None:
        self._shape, self._k0, self._d0, self.h, self.inliers = None, None, None, np.eye(3), 0

    def _has_anchor(self) -> bool:
        return self._d0 is not None and len(self._k0) >= self.min_matches

    def _still_mask(self, shape: tuple) -> np.ndarray:
        m = np.full(shape[:2], 255, np.uint8)
        if self.ignore:
            cv2.fillPoly(m, self.ignore, 0)
        for x0, y0, x1, y1 in self.ignore_boxes:
            m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0
        return m

    def update(self, frame: np.ndarray) -> np.ndarray:
        """Estimate the transform of this frame; returns it (3x3, first frame -> this frame)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self._shape != gray.shape:          # first frame, or the resolution changed: new anchor
            self.reset()
            self._shape = gray.shape
            self._mask = self._still_mask(gray.shape)
            self._k0, self._d0 = self._orb.detectAndCompute(gray, self._mask)
            return self.h
        # A blank start has no usable anchor. Never replace an established anchor on a bad match.
        if not self._has_anchor():
            self._k0, self._d0 = self._orb.detectAndCompute(gray, self._mask)
            self.lost += 1                     # also when the anchor is found: it was not the first frame
            if self._has_anchor():
                log.warning("reference frame chosen late: the camera may have moved since the first frame, "
                            "check that the polygons still match the picture")
            return self.h
        h = None
        # look for features where the still parts are now (mask moved with the last transform)
        m1 = cv2.warpPerspective(self._mask, self.h, gray.shape[::-1], flags=cv2.INTER_NEAREST)
        k1, d1 = self._orb.detectAndCompute(gray, m1)
        ms = self._bf.match(self._d0, d1) if d1 is not None else []
        if len(ms) >= self.min_matches:
            a, ok = cv2.estimateAffinePartial2D(np.float32([self._k0[m.queryIdx].pt for m in ms]),
                                                np.float32([k1[m.trainIdx].pt for m in ms]),
                                                method=cv2.RANSAC, ransacReprojThreshold=self.ransac_px)
            if a is not None and int(ok.sum()) >= self.min_inliers:
                h, self.inliers = np.vstack([a, [0, 0, 1]]), int(ok.sum())
        if h is None:
            self.lost += 1
            self.inliers = 0
        else:
            self.h = h
        return self.h

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Update with this frame and return it warped onto the first frame's grid."""
        h = self.update(frame)
        if np.allclose(h, np.eye(3)):
            return frame
        return cv2.warpPerspective(frame, np.linalg.inv(h), frame.shape[1::-1])

    def warp(self, frame: np.ndarray) -> np.ndarray:
        """Warp with the last estimated transform, without estimating a new one (cheap: for frames that are
        only displayed between two analysed frames)."""
        shape = frame.shape[:2]
        if self._shape != shape or np.allclose(self.h, np.eye(3)):
            return frame
        return cv2.warpPerspective(frame, np.linalg.inv(self.h), frame.shape[1::-1])

    VALID_ERODE = np.ones((5, 5), np.uint8)   # edge pixels are blended with the black border by the warp

    def valid_mask(self, shape: tuple) -> Optional[np.ndarray]:
        """Pixels of the warped frame that come from inside the camera image (bool, ``shape[:2]``).

        Warping shifts the picture, so a black border appears where the camera saw nothing; analyzers must leave
        it out (it is not water). None when the last apply()/warp() returned the frame unchanged (no border).
        """
        if self._shape != tuple(shape[:2]) or np.allclose(self.h, np.eye(3)):
            return None
        h, w = shape[:2]
        m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), np.linalg.inv(self.h), (w, h),
                                flags=cv2.INTER_NEAREST)
        return cv2.erode(m, self.VALID_ERODE) > 0

    @property
    def shift_px(self) -> float:
        return float(np.hypot(self.h[0, 2], self.h[1, 2]))

    def measurement(self) -> dict:
        return {"shift_px": round(self.shift_px, 1),
                "rotation_deg": round(float(np.degrees(np.arctan2(self.h[1, 0], self.h[0, 0]))), 2),
                "inliers": self.inliers, "lost_frames": self.lost}


def build_stabilizer(cfg: Optional[dict]) -> Optional[Stabilizer]:
    """``stabilize: {enabled: true, ignore: [[[x, y], ...]], ignore_boxes: [[x0, y0, x1, y1]]}`` -> Stabilizer."""
    if not cfg:
        return None
    opts = dict(cfg)
    if not opts.pop("enabled", True):
        return None
    return Stabilizer(**opts)
