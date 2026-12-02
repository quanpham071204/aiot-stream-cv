"""Figure: foam mask on six of the advisor's tank photos, without and with surface refinement.

From the aiot-stream-cv directory, with the folder of the 29 photos:
    python docs/report/make_photo_figure.py PHOTO_DIR
Writes docs/report/figures/photo_refine.jpg. Settings are those of scripts/foam_eval.py in the report
(colours white brown grey shadow, darker_than_local 10, brighter_than_local 8, ROI from foam_rois.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aiot.analyzers.foam import FoamCoverage  # noqa: E402

TILE = (320, 240)
PHOTOS = ["sh-bot-nau-vang-06.jpg", "sh-bot-trang-07.jpg", "SH-bot-den-xam-05.jpg", "SH-bot-nau-ben.jpg",
          "sh-bot-nau-vang-03.jpg", "SH-bot-den-xam.webp"]


def label(img, text):
    t = cv2.resize(img, TILE, interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (0, 0), (TILE[0], 22), (0, 0, 0), -1)
    cv2.putText(t, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo_dir")
    args = ap.parse_args()
    rois = json.loads((ROOT / "scripts/foam_rois.json").read_text(encoding="utf-8"))
    files = {p.name: p for p in Path(args.photo_dir).rglob("*") if p.is_file()}
    rows = []
    for name in PHOTOS:
        img = cv2.imdecode(np.fromfile(str(files[name]), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        spec = rois[name]
        roi = [[fx * (w - 1), fy * (h - 1)] for fx, fy in spec["roi"]]
        cells = []
        for refine in (False, True):
            fc = FoamCoverage(roi=roi, colors=["white", "brown", "grey", "shadow"], warp_size=TILE,
                              darker_than_local=10, brighter_than_local=8, surface_refine=refine)
            pct = fc.coverage(img)
            surf = fc.surface(img)
            if not cells:
                cells.append(label(surf, f"{Path(name).stem[:30]}  label {spec['ref_claude']}%"))
            over = surf.copy()
            m = fc.last_mask > 0
            over[m] = (0.4 * over[m] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
            cells.append(label(over, f"{'refined' if refine else 'before'} {pct:.1f}%"))
        rows.append(np.hstack(cells))
    out = ROOT / "docs/report/figures/photo_refine.jpg"
    cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(out))
    print(out)


if __name__ == "__main__":
    main()
