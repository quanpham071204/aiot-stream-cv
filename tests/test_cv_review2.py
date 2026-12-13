"""Regression cases for the second independent CV review."""
import time

import cv2
import numpy as np
import pytest

from aiot.analyzers import build_analyzers
from aiot.analyzers.foam import FoamCoverage
from aiot.analyzers.overflow import Overflow
from aiot.analyzers.water_colour import WaterColour
from aiot.async_tracker import AsyncTracker
from aiot.events import EventStore
from aiot.evidence import ClipRecorder
from aiot.pipeline import SourcePipeline
from aiot.stabilize import Stabilizer
from aiot.stream import State, StreamSource

FULL = [[0, 0], [99, 0], [99, 99], [0, 99]]


def frame(v=40):
    return np.full((100, 100, 3), v, np.uint8)


def test_no_pixels_is_no_water():
    meter = WaterColour(FULL)
    meter.foam_mask = np.ones((100, 100), bool)
    assert meter.process(frame(), 1).measurement["status"] == "no_water"


def test_inference_failure_keeps_overflow(tmp_path):
    class Broken:
        def update(self, image):
            raise RuntimeError("test tracker")

    source = StreamSource("test", "mock", buffer_size=5)
    for t, v in enumerate([40, 200, 200, 200]):
        source._push(frame(v), float(t))
    source.state = State.ENDED
    pipeline = SourcePipeline(source, Broken(), [], EventStore(tmp_path),
                              analyzers=[Overflow(FULL, learn_frames=1)])
    pipeline._run()
    assert pipeline.latest_observation["status"] == "error"
    assert pipeline.event_counts["overflow"] == 1
    assert pipeline.frames_analysed == 4 and pipeline.inference_errors == 4


def test_reconnect_requires_a_new_frame():
    states = []

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            states.append(source.health()["healthy"])
            if len(states) == 1:
                return True, frame()
            source._stop.set()
            return False, None

        def release(self):
            pass

    source = StreamSource("test", "rtsp://mock", open_fn=lambda _: Capture())
    source._push(frame(), time.time())
    source.state = State.RECONNECTING
    source._run()
    assert states == [False, True]


def test_due_after_clock_rewind():
    assert SourcePipeline(None, None, [], None)._due(1, 2, 10, 20)


def test_repeated_timestamp_cannot_confirm():
    detector = Overflow(FULL, learn_frames=1, confirm_s=0.25)
    detector.process(frame(), 0)
    for _ in range(3):
        assert not detector.process(frame(200), 1).events


def test_missing_water_breaks_confirmation():
    meter = WaterColour(FULL, confirm_s=60, smooth_tau_s=0)
    meter.process(frame(120), 0)
    meter.process(frame(20), 1)
    meter.foam_mask = np.ones((100, 100), bool)
    meter.foam_mask[:4] = False
    assert meter.process(frame(), 30).measurement["status"] == "no_water"
    meter.foam_mask = None
    assert not meter.process(frame(20), 31).events
    assert not meter.process(frame(20), 61).events


def test_stale_colour_restarts_confirmation():
    meter = WaterColour(FULL, confirm_s=60, smooth_tau_s=0)
    meter.process(frame(120), 0)
    meter.process(frame(20), 1)
    assert not meter.process(frame(20), 61).events
    assert not meter.process(frame(20), 91).events
    assert meter.process(frame(20), 121).events


def test_water_mask_independent_of_yaml_order():
    analyzers = build_analyzers({"water_colour": {"polygon": FULL}, "foam_coverage": {}})
    pipeline = SourcePipeline(None, None, [], None, analyzers=analyzers)
    image = frame()
    image[:70] = 220
    measurements, _, _ = pipeline._run_analyzers(image, 1)
    assert measurements["water_colour"]["status"] == "no_water"


def test_calibration_uses_only_measured_water():
    meter = FoamCoverage(polygon=[[0, 0], [99, 0], [99, 28], [0, 28]])
    image = frame()
    image[30:] = 130
    assert meter.calibrate(image) == 40


def test_auto_calibration_checks_geometry():
    meter = FoamCoverage(method="reference", calibrate_frames=2)
    meter.process(frame(), 0)
    meter.process(frame(), 1)
    with pytest.raises(ValueError, match="calibrated"):
        meter.process(frame()[:80], 2)


def test_evidence_preserves_smaller_frames(tmp_path):
    recorder = ClipRecorder(tmp_path)
    recorder.push(frame(), 0)
    name = recorder.start_clip("mixed", 0)
    for i in range(1, 5):
        recorder.push(frame(200)[:60, :60], i / 10)
    recorder.flush()
    cap = cv2.VideoCapture(str(tmp_path / name))
    try:
        assert sum(cap.read()[0] for _ in range(5)) == 5
    finally:
        cap.release()


def test_blank_start_retries_anchor():
    stabilizer = Stabilizer()
    image = np.random.default_rng(1).integers(0, 256, (320, 480, 3), dtype=np.uint8)
    stabilizer.apply(np.zeros_like(image))
    stabilizer.apply(image)
    stabilizer.apply(cv2.warpAffine(image, np.float32([[1, 0, 26], [0, 1, 6]]), (480, 320)))
    assert stabilizer.h[0, 2] == pytest.approx(26, abs=2)


def test_worker_errors_in_existing_counter(tmp_path):
    class Broken:
        def update(self, image):
            raise RuntimeError("synthetic worker fault")

    tracker = AsyncTracker(Broken())
    try:
        pipeline = SourcePipeline(StreamSource("test", "mock"), tracker, [], EventStore(tmp_path))
        tracker.submit(frame(), 0)
        limit = time.monotonic() + 3
        while not tracker.errors and time.monotonic() < limit:
            time.sleep(0.01)
        assert tracker.errors == 1
        assert pipeline.metrics()["inference_errors"] == 1
    finally:
        tracker.stop()


def test_one_undecodable_frame_does_not_cost_the_clip(tmp_path):
    recorder = ClipRecorder(tmp_path)
    recorder.push(frame(), 0)
    name = recorder.start_clip("bad", 0)
    for i in range(1, 5):
        recorder.push(frame(200), i / 10)
    clip = recorder._pending[0]
    clip.frames[2] = (clip.frames[2][0], b"not a jpeg")
    recorder.flush()
    cap = cv2.VideoCapture(str(tmp_path / name))
    try:
        assert sum(cap.read()[0] for _ in range(5)) == 4
    finally:
        cap.release()
