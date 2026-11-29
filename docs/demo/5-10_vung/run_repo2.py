"""Run the repo classes (Stabilizer, FoamCoverage, Tracker + ZoneIntrusionRule) frame by frame on one clip,
like aiot.pipeline does, and write an annotated video, a CSV and a summary sheet.

  python run_repo.py <repo> <clip> <out dir> <cfg.json> <name>
cfg: poly, exclude, method (reference|colour), snaps
"""
import csv, json, sys
from pathlib import Path

import cv2
import numpy as np

REPO, SRC, OUT, CFG, NAME = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), json.load(open(sys.argv[4])), sys.argv[5]
sys.path.insert(0, str(REPO))
from aiot.analyzers.foam import FoamCoverage  # noqa: E402
from aiot.rules import ZoneIntrusionRule  # noqa: E402
from aiot.stabilize import Stabilizer  # noqa: E402
from aiot.vision import Tracker  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
W, H = 1280, 720
FULL = [[0, 0], [W, 0], [W, H], [0, H]]
poly, ex = CFG["poly"], CFG.get("exclude", [])
common = dict(roi=CFG.get("quad", FULL), polygon=poly, exclude=ex, smooth_alpha=0.3)
foams = {
    "reference": FoamCoverage(method="reference", calibrate_frames=10, **common),
    "colour": FoamCoverage(colors=["white", "brown", "grey", "shadow"], darker_than_local=10, brighter_than_local=8,
                           **common),
}
main = CFG["method"]
st = Stabilizer(ignore=[poly], ignore_boxes=ex)
trk = Tracker(str(REPO / "models/rac-noi/rac-noi_n640.pt"), None, 0.20, 640, None)
zone = CFG.get("zone", poly)
rule = ZoneIntrusionRule("tank_surface", zone, 1.0, 2.0, None, "foreign_object", foam_max=0.4, foam_below_conf=0.5)
rule0 = ZoneIntrusionRule("tank_surface", zone, 1.0, 2.0, None, "foreign_object")   # no foam filter, for comparison
obj_ev0 = []

cap = cv2.VideoCapture(SRC)
fps = cap.get(cv2.CAP_PROP_FPS)
vw = cv2.VideoWriter(str(OUT / "tmp.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
rows, snaps, obj_ev, i = [], {}, [], 0
inv = None
while True:
    ok, raw = cap.read()
    if not ok:
        break
    t = i / fps
    f = st.apply(raw)
    res = {k: a.process(f, t).measurement for k, a in foams.items()}
    tracks = trk.update(f)
    for ev in rule.update(tracks, t, foam_mask=foams[main].frame_mask(f.shape)):
        obj_ev.append((round(t, 2), ev["confidence"], [int(v) for v in ev["bbox"]]))
        x0, y0, x1, y1 = map(int, ev["bbox"])
        cv2.imencode(".jpg", f[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40])[1].tofile(str(OUT / f"vat_la_{len(obj_ev)}.jpg"))
    for ev in rule0.update(tracks, t):
        obj_ev0.append((round(t, 2), ev["confidence"], [int(v) for v in ev["bbox"]]))
    out = f.copy()
    a = foams[main]
    if a.last_mask is not None and res[main]["status"] == "ok":
        if inv is None:
            dst = np.array([[0, 0], [319, 0], [319, 239], [0, 239]], np.float32)
            inv = cv2.getPerspectiveTransform(dst, a.roi)
        m = cv2.warpPerspective(a.last_mask, inv, (W, H), flags=cv2.INTER_NEAREST) > 0
        out[m] = (0.5 * out[m] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    cv2.polylines(out, [np.array(poly, np.int32)], True, (255, 200, 0), 2)
    if zone is not poly:
        cv2.polylines(out, [np.array(zone, np.int32)], True, (0, 0, 200), 1)
    for x0, y0, x1, y1 in ex:
        cv2.rectangle(out, (x0, y0), (x1, y1), (128, 128, 128), 1)
    for tr in tracks:
        x0, y0, x1, y1 = map(int, tr.bbox)
        if tr.track_id in rule.foam_rejected_ids:
            col, lab = (170, 170, 170), f"#{tr.track_id} {tr.conf:.2f} rejected: foam"
        else:
            col, lab = ((0, 0, 255) if tr.track_id in rule.inside_ids else (0, 200, 0)), f"#{tr.track_id} {tr.conf:.2f}"
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
        cv2.putText(out, lab, (x0, max(14, y0 - 4)), 0, 0.5, col, 1)
    cv2.rectangle(out, (0, 0), (W, 44), (0, 0, 0), -1)
    def pct(k):
        return "calib." if res[k]["status"] != "ok" else f"{res[k]['foam_coverage_pct']:.1f}%"
    cv2.putText(out, f"{NAME} t={t:4.1f}s  foam ({main}): {pct(main)}   other: {pct('colour' if main == 'reference' else 'reference')}"
                f"   cam {st.shift_px:.0f}px   objects: {len(obj_ev)}", (10, 30), 0, 0.65, (255, 255, 255), 2)
    vw.write(out)
    rows.append(dict(t=round(t, 3), **{f"foam_{k}": res[k].get("foam_coverage_pct") for k in foams},
                     cam_shift=round(st.shift_px, 1), cam_rot=st.measurement()["rotation_deg"], inliers=st.inliers,
                     boxes=len(tracks)))
    for s in CFG["snaps"]:
        if abs(t - s) < 0.5 / fps:
            snaps[s] = out.copy()
    i += 1
vw.release()
with open(OUT / "ket_qua.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
tiles = [cv2.resize(snaps[s], (640, 360)) for s in sorted(snaps)]
cv2.imencode(".jpg", np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)]),
             [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(str(OUT / "khung_tom_tat.jpg"))
print(f"{NAME}: frames {i}  cam max shift {max(r['cam_shift'] for r in rows):.0f}px  lost {st.lost}  "
      f"min inliers {min(r['inliers'] for r in rows[1:])}")
print(f"  object events WITH foam filter: {obj_ev}")
print(f"  object events WITHOUT filter:   {obj_ev0}")
for s in CFG["snaps"]:
    r = min(rows, key=lambda r: abs(r["t"] - s))
    print(f"  t={s:4.1f}  reference={r['foam_reference']}  colour={r['foam_colour']}  boxes={r['boxes']}")
