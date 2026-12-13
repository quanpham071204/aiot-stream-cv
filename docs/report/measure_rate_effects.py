"""Why a low rate changes the foam mask and the object tracks, for the report.

    python docs/report/measure_rate_effects.py      (from aiot-stream-cv/; writes docs/report/logs/rate_effects.json)

Mask: IoU with the hand mask at 6.5 s of three system masks: the one of frame 6.5 s at full rate, the one of the older
frame that is the last analysed one at 2 fps, taken from the full-rate run, and the one of the 2 fps run itself.
Tracks: every detection of clip 4 with the detector at full rate and at 2 fps, with its track number.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from make_step_figures import CFG, DEV, LOG, ROOT, frames, replay  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from eval_testset import iou, region_mask  # noqa: E402

from aiot.pipeline import SourcePipeline  # noqa: E402
from aiot.vision import Tracker  # noqa: E402

T = 6.5
out = {"mask": {}, "tracks": {}}
for c in yaml.safe_load((ROOT / "testset/manifest.yaml").read_text(encoding="utf-8"))["test"]:
    if not c["labels"].get("foam_masks"):
        continue
    path = ROOT / c["labels"]["foam_masks"] / f"{T:g}.png"
    if not path.exists():
        continue
    fc = c["analyzers"]["foam_coverage"]
    src = {**c, "analyzers": {"foam_coverage": fc}}
    gt = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
    masks = {}
    for fps in (2, None):
        for t, g, an, _, _ in replay(src, fps):
            if t > T + 1e-6:
                break
            masks[fps, round(t, 4)] = an["foam_coverage"].frame_mask(g.shape)
    shape = g.shape
    if gt.shape != shape[:2]:
        gt = cv2.resize(gt.astype(np.uint8), shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    region = region_mask(shape, fc["polygon"], fc.get("exclude", ()))
    old = max(t for f, t in masks if f == 2)
    now = max(t for f, t in masks if f is None)
    out["mask"][c["id"]] = {
        "age_s": round(T - old, 3), "iou_full": round(iou(masks[None, now], gt, region), 3),
        "iou_full_older_frame": round(iou(masks[None, old], gt, region), 3),
        "iou_2fps": round(iou(masks[2, old], gt, region), 3)}
    print(c["id"], out["mask"][c["id"]], flush=True)
keys = ("iou_full", "iou_full_older_frame", "iou_2fps")
out["mask_mean"] = {k: round(float(np.mean([m[k] for m in out["mask"].values()])), 3) for k in keys}
print(out["mask_mean"])

mod = CFG["model"]
for fps in (None, 2):
    trk, p = Tracker(str(ROOT / mod["weights"]), None, mod["conf"], mod["imgsz"], None), SourcePipeline(
        None, None, [], None)
    last, n, seen, analysed = None, 0, {}, 0
    for i, f in frames(DEV[3]["uri"]):
        if not p._due(i / 24, fps, last, n):
            continue
        n, last, analysed = n + 1, i / 24, analysed + 1
        for tr in trk.update(f):
            seen.setdefault(tr.track_id, []).append([round(i / 24, 2), *[round(v) for v in tr.bbox]])
    out["tracks"][str(fps or "all")] = {
        "frames": analysed, "detections": sum(map(len, seen.values())), "identities": len(seen),
        "longest_s": round(max(v[-1][0] - v[0][0] for v in seen.values()), 2),
        "boxes": seen if fps else None}
    print(fps, {k: v for k, v in out["tracks"][str(fps or "all")].items()})
(LOG / "rate_effects.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
