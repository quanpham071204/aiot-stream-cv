"""Numbers for the report that the test-set scripts do not give: overflow timing and per-stage cost.

    python docs/report/measure_dev.py      (from aiot-stream-cv/; writes docs/report/measure_dev.json)

1. Overflow on the dev clips with a spill (1 and 3), every frame vs analyze_fps 2 / 1: event time.
2. Cost per frame of each stage on one source (no other load): stabiliser estimate, stabiliser warp only,
   foam_coverage, water_colour, overflow, YOLO (rac-noi_n640, CPU or GPU as available), and the same
   YOLO forced onto the CPU (the container default, device: cpu).
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_testset import ClipSource, EvalPipeline  # noqa: E402

from aiot.analyzers import build_analyzers  # noqa: E402
from aiot.async_tracker import NullTracker  # noqa: E402
from aiot.events import EventStore  # noqa: E402
from aiot.stabilize import build_stabilizer  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.demo.gemini.yaml").read_text(encoding="utf-8"))
src = {s["id"]: s for s in cfg["sources"]}
out = {"overflow": {}, "cost_ms": {}}
tmp = ROOT / "output" / "report_measure"

for sid in ("gemini1_bot_nau", "gemini3_tran_be"):
    s = src[sid]
    for fps in (None, 2, 1):
        p = EvalPipeline(ClipSource(sid, ROOT / s["uri"]), NullTracker(), [], EventStore(str(tmp / f"{sid}_{fps}")),
                         analyzers=build_analyzers(s["analyzers"]), stabilizer=build_stabilizer(s["stabilize"]),
                         analyze_fps=fps)
        p.emitted = []
        p.run_until_end()
        out["overflow"][f"{sid}@{fps or 'all'}"] = [t for e, t in p.emitted if e == "overflow"]
        print(sid, fps, out["overflow"][f"{sid}@{fps or 'all'}"], flush=True)

s = src["gemini4_vat_la"]
an = {a.name: a for a in build_analyzers(s["analyzers"])}
st = build_stabilizer(s["stabilize"])
from aiot.vision import Tracker  # noqa: E402

trk = Tracker(str(ROOT / "models/rac-noi/rac-noi_n640.pt"), None, 0.2, 640, None)
cap = cv2.VideoCapture(str(ROOT / s["uri"]))
cost = {k: [] for k in ("stabilise_estimate", "stabilise_warp_only", *an, "yolo_bytetrack")}
for i in range(120):
    ok, f = cap.read()
    if not ok:
        break
    t = time.perf_counter()
    g = st.apply(f)
    cost["stabilise_estimate"].append(time.perf_counter() - t)
    t = time.perf_counter()
    st.warp(f)
    cost["stabilise_warp_only"].append(time.perf_counter() - t)
    foam = None
    for name, a in an.items():
        if name == "water_colour":
            a.foam_mask = foam
        t = time.perf_counter()
        a.process(g, i / 24)
        cost[name].append(time.perf_counter() - t)
        if name == "foam_coverage" and a.last_mask is not None:
            foam = a.frame_mask(g.shape)
    t = time.perf_counter()
    trk.update(g)
    cost["yolo_bytetrack"].append(time.perf_counter() - t)
cap.release()
trk_cpu = Tracker(str(ROOT / "models/rac-noi/rac-noi_n640.pt"), None, 0.2, 640, "cpu")
cap = cv2.VideoCapture(str(ROOT / s["uri"]))
cost["yolo_bytetrack_cpu"] = []
for _ in range(50):
    ok, f = cap.read()
    if not ok:
        break
    g = st.warp(f)
    t = time.perf_counter()
    trk_cpu.update(g)
    cost["yolo_bytetrack_cpu"].append(time.perf_counter() - t)
cap.release()
out["cost_ms"] = {k: round(1000 * float(np.median(v[10:])), 1) for k, v in cost.items()}
import torch  # noqa: E402

out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(out["cost_ms"], out["device"])
(Path(__file__).parent / "measure_dev.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
