"""analyze_fps: detector, analyzers and zone rules run on ~N frames per second; every frame is still shown."""
import queue
import time

import numpy as np
import pytest

from aiot.analyzers import Analyzer, AnalyzerResult
from aiot.events import EventStore
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.stabilize import Stabilizer
from aiot.stream import FramePacket, State
from aiot.vision import Track

FPS = 24.0


class ClipSource:
    """A recorded clip: n frames whose capture times are i / FPS (no wall clock involved)."""

    def __init__(self, n, shape=(48, 64, 3)):
        self.source_id = "tank01"
        self.state = State.RUNNING
        self.q = queue.Queue()
        for i in range(n):
            self.q.put(FramePacket("tank01", i, i / FPS, time.time(), np.full(shape, i % 250, np.uint8)))

    def start(self):
        pass

    def stop(self):
        pass

    def read(self, timeout=0.5):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            self.state = State.ENDED
            return None

    def health(self):
        return {"source_id": self.source_id, "state": self.state, "healthy": True, "fps": FPS,
                "frames_received": 0, "frames_dropped": 0, "reconnects": 0, "last_frame_age_s": 0.0,
                "last_error": None}


class CountingTracker:
    def __init__(self):
        self.times = []

    def update(self, frame):
        self.times.append(int(frame[0, 0, 0]))
        return [Track(1, "bottle", 0.9, (10, 10, 20, 20))]


class Recorder(Analyzer):
    name = "recorder"

    def __init__(self):
        self.t = []
        self.draws = 0

    def process(self, frame, t):
        self.t.append(t)
        return AnalyzerResult({"status": "ok", "n": len(self.t)})

    def draw(self, frame):
        self.draws += 1


def run(n, **kw):
    trk, rec = CountingTracker(), Recorder()
    rule = ZoneIntrusionRule("tank", [[0, 0], [64, 0], [64, 48], [0, 48]], min_dwell_s=1.0,
                             event_type="foreign_object")
    p = SourcePipeline(ClipSource(n, kw.pop("shape", (48, 64, 3))), trk, [rule], EventStore(kw.pop("dir")),
                       analyzers=[rec], **kw)
    p.run_until_end()             # the fake source ends after n frames
    return p, trk, rec


def test_two_fps_analyses_every_12th_frame_after_warmup_and_shows_all(tmp_path):
    p, trk, rec = run(240, dir=tmp_path, analyze_fps=2, detect_fps=2, analyze_warmup_frames=10)
    # frames 0-9 (warm-up), then 21, 33, ... (every 0.5 s from frame 9)
    assert trk.times[:10] == list(range(10))
    steps = np.diff(trk.times[10:])
    assert len(trk.times) == 10 + 19 and set(steps) == {12}
    assert rec.t == pytest.approx([i / FPS for i in trk.times])
    m = p.metrics()
    assert m["frames_processed"] == 240 and m["frames_analysed"] == 29 and m["analyze_fps"] == 2
    assert m["frames_detected"] == 29 and m["detect_fps"] == 2
    assert rec.draws == 240                      # overlay drawn on analysed and in-between frames
    assert p.latest_observation["analyzers"]["recorder"]["n"] == 29


def test_zone_dwell_still_works_at_two_fps(tmp_path):
    p, *_ = run(72, dir=tmp_path, detect_fps=2, analyze_warmup_frames=0)
    assert p.event_counts["foreign_object"] == 1   # 1 s dwell over 3 s of video, detected 6 times


def test_analyzers_slow_detector_every_frame(tmp_path):
    """The MVP setting: foam at 2 fps, the object detector keeps the camera rate."""
    p, trk, rec = run(48, dir=tmp_path, analyze_fps=2, analyze_warmup_frames=0)
    assert trk.times == list(range(48)) and len(rec.t) == 4
    assert p.metrics()["frames_detected"] == 48
    obs = p.latest_observation                     # a detection-only frame still carries the last foam value
    assert obs["seq"] == 47 and obs["analyzers"]["recorder"]["n"] == 4 and obs["tracks"]


def test_default_analyses_every_frame(tmp_path):
    p, trk, _ = run(30, dir=tmp_path)
    assert trk.times == list(range(30)) and p.metrics()["frames_analysed"] == 30


def test_bad_rate_rejected(tmp_path):
    for kw in ({"analyze_fps": 0}, {"analyze_fps": -1}, {"detect_fps": 0}, {"analyze_warmup_frames": -1}):
        with pytest.raises(ValueError):
            SourcePipeline(ClipSource(1), CountingTracker(), [], EventStore(str(tmp_path)), **kw)


def test_stabilizer_warp_reuses_the_last_transform_without_estimating():
    st = Stabilizer()
    f = np.zeros((120, 160, 3), np.uint8)
    assert st.warp(f) is f                          # nothing estimated yet: unchanged
    st.update(f)                                    # anchor
    st.h = np.array([[1, 0, 5], [0, 1, 0], [0, 0, 1]], float)
    f[:, 50:60] = 255
    out = st.warp(f)
    assert out[:, 45:55].all() and not out[:, 56:60].any()   # shifted back by 5 px
    assert st.lost == 0 and st.inliers == 0          # no estimation happened
    assert st.warp(np.zeros((60, 80, 3), np.uint8)).shape == (60, 80, 3)   # other size: passed through
