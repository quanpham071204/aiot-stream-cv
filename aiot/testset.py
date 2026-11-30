"""Fixed test set helpers: split by source, labels, metrics.

Two rules the industry reviewer asked for (30/11/2026):
- the test set is split by SOURCE (original photo or video), so frames cut from one video, or augmented copies
  of one photo, never sit on both sides of the split;
- augmented images never enter the test set.
Every model and analyzer reports on the same frozen set (``testset/manifest.yaml``), so numbers compare.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

# Roboflow export: "IMG_12_jpg.rf.<hash>.jpg" (every exported copy of one upload shares the part before .rf.)
_RF = re.compile(r"^(?P<base>.+?)(?:_(?:jpe?g|png|webp|bmp))?\.rf\.[0-9a-f]+$", re.I)
# augmented copy marked in the name: "_aug3", "-flip", "_rot90", "_bright2"...
_AUG = re.compile(r"[_-](?:aug(?:mented)?|flip(?:ped)?|h?flip|vflip|rot\d*|blur|noise|bright\w*|dark\w*|"
                  r"crop\d*|mosaic|jitter)\d*$", re.I)
# frame cut from a video: "<video>_f0123", "<video>_frame12", "<video>_t4.5s". A bare number is NOT stripped:
# "IMG_2041" and "IMG_2042" are different photos. Other naming schemes: pass groups= (a CSV file -> source).
_FRAME = re.compile(r"[_-](?:f|frame)\d+$|[_-]t\d+(?:\.\d+)?s?$", re.I)


def source_key(name: str) -> tuple[str, bool]:
    """File name -> (source group, looks augmented). The group is the original photo or video it came from."""
    stem = Path(name).stem
    m = _RF.match(stem)
    if m:
        stem = m.group("base")
    augmented = False
    while True:
        new = _AUG.sub("", stem)
        if new == stem:
            break
        stem, augmented = new, True
    stem = _FRAME.sub("", stem)
    return stem.lower(), augmented


def split_of(group: str, test_ratio: float, val_ratio: float = 0.0, seed: str = "hk261") -> str:
    """Stable split from a hash of the group name: adding new sources never moves an existing one."""
    if not (0 <= test_ratio < 1 and 0 <= val_ratio < 1 and test_ratio + val_ratio < 1):
        raise ValueError("ratios must be in [0, 1) and sum below 1")
    u = int(hashlib.sha1(f"{seed}:{group}".encode()).hexdigest()[:12], 16) / float(1 << 48)
    if u < test_ratio:
        return "test"
    if u < test_ratio + val_ratio:
        return "val"
    return "train"


def split_files(names: Iterable[str], test_ratio: float, val_ratio: float = 0.0, seed: str = "hk261",
                groups: Optional[dict[str, str]] = None) -> dict:
    """Assign every file to train / val / test by source group.

    Inside a test (or val) group only one un-augmented file per photo is kept; augmented copies are dropped
    (not moved to train, which would leak the test source into training). ``groups`` overrides the group of a
    file name when names do not tell the source (e.g. a CSV from the labelling tool)."""
    out: dict = {"train": [], "val": [], "test": [], "dropped": [], "groups": {}}
    seen: set[tuple[str, str]] = set()
    for name in sorted(names):
        key, aug = source_key(name)
        group = (groups or {}).get(Path(name).name, key)
        split = split_of(group, test_ratio, val_ratio, seed)
        out["groups"][name] = group
        if split != "train":
            photo = _RF.sub(r"\g<base>", Path(name).stem).lower()     # one copy per uploaded photo
            if aug or (group, photo) in seen:
                out["dropped"].append(name)
                continue
            seen.add((group, photo))
        out[split].append(name)
    return out


def leaks(train: Iterable[str], test: Iterable[str]) -> list[str]:
    """Source groups present on both sides (should be empty)."""
    return sorted({source_key(n)[0] for n in train} & {source_key(n)[0] for n in test})


# ---- labels and metrics for measurement tasks (foam %, overflow) ----------------------------------------------
def region_mask(shape: Sequence[int], polygon: Sequence[Sequence[float]],
                exclude: Sequence[Sequence[float]] = ()) -> np.ndarray:
    """Water polygon minus exclude boxes, in frame pixels (the same region FoamCoverage measures)."""
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(polygon, np.float64)).astype(np.int32)], 1)
    for x0, y0, x1, y1 in exclude:
        m[int(y0):int(y1), int(x0):int(x1)] = 0
    return m.astype(bool)


def labelme_mask(path: Path, shape: Sequence[int], label: str = "foam") -> np.ndarray:
    """Polygons named ``label`` in a labelme JSON -> boolean mask of the frame."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    m = np.zeros(shape[:2], np.uint8)
    for s in data.get("shapes", []):
        if s.get("label") == label and s.get("shape_type", "polygon") == "polygon" and len(s["points"]) >= 3:
            cv2.fillPoly(m, [np.round(np.asarray(s["points"], np.float64)).astype(np.int32)], 1)
    return m.astype(bool)


def coverage_pct(mask: np.ndarray, region: np.ndarray) -> float:
    n = int(region.sum())
    return 100.0 * int((mask & region).sum()) / n if n else 0.0


def iou(pred: np.ndarray, truth: np.ndarray, region: np.ndarray) -> Optional[float]:
    """Foam IoU inside the region; None when both are empty (nothing to compare)."""
    p, t = pred & region, truth & region
    union = int((p | t).sum())
    return None if union == 0 else int((p & t).sum()) / union


def match_events(pred: Sequence[float], truth: Sequence[float], tol_s: float) -> dict:
    """Greedy one-to-one match of event times; a prediction within tol_s of a true event is a hit."""
    left = sorted(truth)
    tp, delays = 0, []
    for t in sorted(pred):
        best = min(left, key=lambda x: abs(x - t), default=None)
        if best is not None and abs(best - t) <= tol_s:
            left.remove(best)
            tp += 1
            delays.append(t - best)
    return {"tp": tp, "fp": len(pred) - tp, "fn": len(left), "delay_s": delays}
