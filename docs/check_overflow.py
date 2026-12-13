"""Offline check. Run with the project interpreter from the project root."""
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path.cwd()))
from aiot.analyzers.overflow import Overflow
from aiot.pipeline import SourcePipeline
from aiot.stabilize import build_stabilizer

cfg = yaml.safe_load(Path("config.demo.gemini.yaml").read_text(encoding="utf8"))
expect = {1: [3.96, 4.38], 3: [4.71, 5.38]}
assert len(cfg["sources"]) == 4
for j, s in enumerate(cfg["sources"], 1):
    assert Path(s["uri"]).is_file() and s["uri"].endswith(".mp4")
    for index, fps in enumerate((24, 2)):
        detector = Overflow(**s["analyzers"]["overflow"])
        camera = build_stabilizer(s.get("stabilize"))
        p = SourcePipeline(None, None, [], None, analyze_fps=fps,
                           analyze_warmup_frames=cfg["stream"].get("analyze_warmup_frames", 10))
        cap = cv2.VideoCapture(s["uri"])
        assert cap.get(cv2.CAP_PROP_FPS) == 24
        events, last, count = [], None, 0
        for i in range(240):
            ok, frame = cap.read()
            assert ok
            t = i / 24
            if not p._due(t, fps, last, count):
                continue
            count += 1
            last = t
            if camera is not None:
                frame = camera.apply(frame)
                detector.valid_mask = camera.valid_mask(frame.shape)
            if detector.process(frame, t).events:
                events.append(round(t, 2))
        cap.release()
        print(j, fps, count, events, flush=True)
        assert events == ([expect[j][index]] if j in expect else [])
