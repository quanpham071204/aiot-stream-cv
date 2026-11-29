"""Split the colour-method foam on clip 11 (overcast) into the sky-reflection part and the rest.

  python docs/demo/11-12_vung/tach_phan_chieu.py data/gemini/11_u_am.mp4 docs/demo/11-12_vung/clip11.json
Run from aiot-stream-cv/. The sky polygon covers the bright reflection in the top right corner.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from aiot.analyzers.foam import FoamCoverage  # noqa: E402

clip, cfg = sys.argv[1], json.load(open(sys.argv[2]))
W, H = 1280, 720
fc = FoamCoverage(roi=[[0, 0], [W, 0], [W, H], [0, H]], polygon=cfg["poly"], exclude=cfg["exclude"], smooth_alpha=0.3,
                  colors=["white", "brown", "grey", "shadow"], darker_than_local=10, brighter_than_local=8)
reg = np.zeros((H, W), np.uint8)
cv2.fillPoly(reg, [np.array(cfg["poly"], np.int32)], 1)
for x0, y0, x1, y1 in cfg["exclude"]:
    reg[y0:y1, x0:x1] = 0
sky = np.zeros_like(reg)
cv2.fillPoly(sky, [np.array([[820, 120], [1100, 60], [1280, 45], [1280, 330], [1000, 300], [850, 250]], np.int32)], 1)
cap, i, n = cv2.VideoCapture(clip), 0, reg.sum()
while True:
    ok, f = cap.read()
    if not ok:
        break
    fc.coverage(f)
    if i in (12, 108, 204):
        m = fc.frame_mask(f.shape) & (reg > 0)
        print(f"t={i / 24:.1f}s  total {100 * m.sum() / n:.1f}%  sky reflection {100 * (m & (sky > 0)).sum() / n:.1f}%"
              f"  rest {100 * (m & (sky == 0)).sum() / n:.1f}%")
    i += 1
