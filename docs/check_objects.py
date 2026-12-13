"""Replay development clip 4 locally, using one tracker per detector rate."""
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path.cwd()))
from aiot.analyzers import build_analyzers
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.stabilize import build_stabilizer
from aiot.vision import Tracker

cfg = yaml.safe_load(Path("config.demo.gemini.yaml").read_text(encoding="utf8"))
source = cfg["sources"][3]
zone = source["zones"][0]
model = cfg["model"]
assert Path(source["uri"]).is_file() and Path(model["weights"]).is_file()
for rate in (None, 2):
    rules = [ZoneIntrusionRule(zone["id"], zone["polygon"], zone["min_dwell_s"],
                               zone.get("lost_timeout_s", 2), zone.get("classes"), zone["event_type"],
                               fraction, zone.get("foam_below_conf", 0.5))
             for fraction in (None, zone["foam_max"])]
    tracker = Tracker(model["weights"], None, model["conf"], model["imgsz"], None)
    pipeline = SourcePipeline(None, tracker, rules, None, analyzers=build_analyzers(source["analyzers"]),
                              analyze_warmup_frames=cfg["stream"].get("analyze_warmup_frames", 10))
    cam = build_stabilizer(source.get("stabilize"))
    video = cv2.VideoCapture(source["uri"])
    fps = video.get(cv2.CAP_PROP_FPS)
    assert fps > 0
    done, last, counts = 0, None, [0, 0]
    for i in range(int(video.get(cv2.CAP_PROP_FRAME_COUNT))):
        ok, image = video.read()
        assert ok
        t = i / fps
        if cam is not None:
            image = cam.apply(image)
        if not pipeline._due(t, rate, last, done):
            continue
        done, last = done + 1, t
        tracks = tracker.update(image)
        valid = cam.valid_mask(image.shape) if cam is not None else None
        pipeline._run_analyzers(image, t, valid=valid)
        for j, rule in enumerate(rules):
            for event in rule.update(tracks, t, pipeline._foam_mask(image)):
                counts[j] += 1
                print(rate, rule.foam_max, round(t, 3), event["track_id"])
    video.release()
    print("Detector rate, frames, events before and after filtering", rate, done, counts)
