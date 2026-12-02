"""Figure: hand-painted foam masks against the system masks at 6.5 s (one row per test clip).

Needs the system masks first, from the aiot-stream-cv directory:
    python scripts/eval_testset.py --warmup 10 --save-masks
then:
    python docs/report/make_handmask_figure.py
Writes docs/report/figures/handmask_compare.jpg.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
T = 6.5
W, H = 480, 270
NAMES = {"g05_bot_lan": "5 foam spreads", "g06_nang_choi": "6 sun glare", "g07_bot_xam": "7 grey foam",
         "g08_bot_vang_day": "8 thick yellow foam", "g09_suc_khi_bot_kem": "9 cream foam",
         "g10_camera_lia": "10 camera pans", "g11_u_am": "11 overcast"}


def read(p: Path, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flag)


def tint(img, mask, colour, a=0.6):
    out = img.copy()
    out[mask] = ((1 - a) * out[mask] + a * np.array(colour)).astype(np.uint8)
    return out


def label(img, text):
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (W, 28), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    clips = {c["id"]: c for c in yaml.safe_load((ROOT / "testset/manifest.yaml").read_text(encoding="utf-8"))["test"]}
    res = json.loads((ROOT / "output/eval/ket_qua.json").read_text(encoding="utf-8"))
    res = {c["id"]: c for c in (res["clips"] if isinstance(res, dict) else res)}
    rows = []
    for cid, name in NAMES.items():
        frame = read(ROOT / "testset/frames" / cid / f"{T:g}.jpg")
        hand = read(ROOT / "testset/labels" / cid / f"{T:g}.png", cv2.IMREAD_GRAYSCALE) > 0
        sysm = read(ROOT / "output/eval/masks" / cid / f"{T:g}.png", cv2.IMREAD_GRAYSCALE) > 0
        fc = clips[cid]["analyzers"]["foam_coverage"]
        poly = np.array(fc["polygon"], np.int32)
        region = np.zeros(hand.shape, np.uint8)
        cv2.fillPoly(region, [poly], 1)
        region = region > 0
        for x0, y0, x1, y1 in fc.get("exclude", []):
            region[y0:y1, x0:x1] = False
        hand &= region
        sysm &= region
        row = next(r for r in res[cid]["rows"] if r["t"] == T)
        a = tint(frame, hand, (0, 0, 255))
        b = tint(frame, sysm, (255, 120, 0))
        c = tint(tint(tint(frame, hand & sysm, (0, 200, 0)), hand & ~sysm, (0, 0, 255)), ~hand & sysm, (255, 120, 0))
        for im in (a, b, c):
            cv2.polylines(im, [poly], True, (0, 255, 255), 3)
        rows.append(np.hstack([label(a, f"{name}: hand {row['truth']:.1f}%"),
                               label(b, f"system {row['pred']:.1f}%"),
                               label(c, f"IoU {row['iou']:.2f}")]))
    out = ROOT / "docs/report/figures/handmask_compare.jpg"
    cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(out))
    print(out)


if __name__ == "__main__":
    main()
