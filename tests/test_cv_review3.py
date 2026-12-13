"""Regression cases for the third independent CV review (13/12/2026)."""
import errno
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from aiot.analyzers import build_analyzers
from aiot.analyzers.foam import FoamCoverage
from aiot.analyzers.overflow import Overflow
from aiot.analyzers.water_colour import WaterColour
from aiot.events import EventStore
from aiot.evidence import ClipRecorder
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.stabilize import Stabilizer
from aiot.stream import State, StreamSource
from aiot.vision import Track

FULL = [[0, 0], [99, 0], [99, 99], [0, 99]]
OBJECT = Track(1, "object", 0.9, (10, 10, 20, 20))
START = 10000


def image(value=40):
    return np.full((100, 100, 3), value, np.uint8)


@pytest.mark.parametrize("jump", [5, 60, 3600])
def test_r1_overflow_cooldown_after_rewind(jump):
    meter = Overflow(FULL, learn_frames=1, confirm_frames=1, cooldown_s=3)
    meter.process(image(), START - 1)
    assert meter.process(image(200), START).events
    meter.process(image(), START + 1 - jump)
    assert meter.process(image(200), START + 4 - jump).events


@pytest.mark.parametrize("jump", [5, 60, 3600])
def test_r2_water_cooldown_after_rewind(jump):
    meter = WaterColour(FULL, confirm_s=0, cooldown_s=3, smooth_tau_s=0)
    meter.process(image(120), START - 1)
    assert meter.process(image(20), START).events
    meter.process(image(120), START + 1 - jump)
    assert meter.process(image(120), START + 4 - jump).events


@pytest.mark.parametrize("jump", [5, 60, 3600])
def test_r3_zone_dwell_after_rewind(jump):
    zone = ZoneIntrusionRule("zone", FULL, min_dwell_s=1, lost_timeout_s=2)
    assert not zone.update([OBJECT], START)
    zone.update([OBJECT], START + 1 - jump)
    assert zone.update([OBJECT], START + 2 - jump)


@pytest.mark.parametrize("jump", [5, 60, 3600])
def test_r4_clip_due_after_rewind(tmp_path, monkeypatch, jump):
    import time
    real_mono = time.monotonic
    elapsed = [0]
    monkeypatch.setattr(time, "monotonic", lambda: START + elapsed[0])
    try:
        recorder = ClipRecorder(tmp_path, pre_s=1, post_s=3)
        complete = []
        monkeypatch.setattr(recorder, "_write_async", complete.append)
        recorder.push(image(), START)
        recorder.start_clip("spill", START)
        for second in range(1, 5):
            elapsed[0] = second
            recorder.push(image(), START + second - jump)
        assert len(complete) == 1
    finally:
        monkeypatch.setattr(time, "monotonic", real_mono)


def test_r5_duplicate_timestamp_preserves_distinct_samples():
    meter = Overflow(FULL, learn_frames=1, confirm_frames=3)
    meter.process(image(), 0)
    reports = [meter.process(image(200), t).events for t in (1, 1, 2, 2, 3, 3)]
    assert sum(map(len, reports)) == 1


def test_r6_bad_first_jpeg_keeps_following_frames(tmp_path):
    recorder = ClipRecorder(tmp_path)
    recorder.push(image(), START)
    name = recorder.start_clip("sample", START)
    for second in (1, 2, 3):
        recorder.push(image(200), START + second)
    recorder._pending[0].frames[0] = (START, b"invalid jpeg")
    recorder.flush()
    assert recorder.clips_written == 1
    cap = cv2.VideoCapture(str(tmp_path / name))
    try:
        assert sum(cap.read()[0] for _ in range(4)) == 3
    finally:
        cap.release()


def test_r7_shutdown_recovers_writable_event_log(tmp_path, monkeypatch):
    import run
    store = EventStore(tmp_path)
    append = store._append

    def disk_full(ev):
        raise OSError(errno.ENOSPC, "test disk full")

    monkeypatch.setattr(store, "_append", disk_full)
    event = store.emit("camera", "overflow", START, {})
    assert store.unsaved == 1
    monkeypatch.setattr(store, "_append", append)
    config = tmp_path / "config.yaml"
    config.write_text("{}", encoding="utf-8")
    p = SourcePipeline(StreamSource("camera", "unused"), None, [], store)
    monkeypatch.setattr(p, "start", lambda: None)
    monkeypatch.setattr(type(p), "finished", property(lambda self: True))
    monkeypatch.setattr(run, "build", lambda _: ({"camera": p}, store))
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(config), "--no-api"])
    run.main()
    assert EventStore(tmp_path).get(event["event_id"]) is not None


def test_r8_late_anchor_exposes_misaligned_roi():
    s = Stabilizer()
    scene = np.random.default_rng(7).integers(0, 256, (320, 480, 3), dtype=np.uint8)
    scene[100:105, 100:105] = 255
    first = np.full_like(scene, 100)
    first[100:105, 100:105] = 255  # visible target, too few landmarks for registration
    s.apply(first)
    moved = cv2.warpAffine(scene, np.float32([[1, 0, 40], [0, 1, 0]]), (480, 320))
    s.apply(moved)
    warped = s.apply(moved)
    m = s.measurement()
    valid = s.valid_mask(warped.shape)
    roi_correct = warped[100:105, 100:105].mean() > 250
    visibly_invalid = valid is not None and not valid[100:105, 100:105].any()
    assert roi_correct or visibly_invalid or m.get("roi_valid") is False or m["lost_frames"] > 0, m


def run_packets(tmp_path, seconds, values, tracker, rules=(), analyzers=(), **kwargs):
    source = StreamSource("camera", "unused", buffer_size=len(seconds))
    for second, value in zip(seconds, values, strict=True):
        source._push(image(value), START + second)
    source.state = State.ENDED
    pipe = SourcePipeline(source, tracker, list(rules), EventStore(tmp_path),
                          analyzers=list(analyzers), **kwargs)
    pipe._run()
    return pipe


def test_r9_failed_detector_honours_rate_limit(tmp_path, caplog):
    calls = []
    def broken(frame):
        calls.append(1)
        raise RuntimeError("test")
    caplog.set_level(logging.CRITICAL)
    pipe = run_packets(tmp_path, [i / 4 for i in range(721)], [40]*721,
                       SimpleNamespace(update=broken), detect_fps=1, analyze_fps=1, analyze_warmup_frames=0)
    assert pipe.inference_errors == len(calls)
    assert len(calls) <= 181


def test_short_detector_failure_preserves_zone_and_overflow_schedule(tmp_path):
    calls = []
    def tracker(frame):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("one error between analysis frames")
        return [OBJECT]
    pipe = run_packets(tmp_path, [0, .25, .5, .75, 1], [40, 40, 40, 40, 200],
                       SimpleNamespace(update=tracker), [ZoneIntrusionRule("zone", FULL, min_dwell_s=0)],
                       [Overflow(FULL, learn_frames=1, confirm_frames=1)],
                       detect_fps=4, analyze_fps=1, analyze_warmup_frames=0)
    assert pipe.event_counts["zone_intrusion"] == pipe.event_counts["overflow"] == 1
    assert pipe.frames_analysed == 2 and pipe.inference_errors == 1


def test_foam_edge_polygons_and_exclude():
    boxes = [([[50, 50], [52, 50], [52, 52], [50, 52]], []),
             ([[-20, 0], [70, 0], [70, 99], [-20, 99]], []),
             (FULL, [[0, 0, 98, 100]])]
    for polygon, exclude in boxes:
        meter = FoamCoverage(polygon=polygon, exclude=exclude, kernel_px=1)
        for value, expected in [(40, 0), (240, 100)]:
            assert meter.coverage(image(value)) == pytest.approx(expected, abs=1)


def test_water_with_and_without_foam_per_tank():
    left = [[0, 0], [49, 0], [49, 99], [0, 99]]
    right = [[50, 0], [99, 0], [99, 99], [50, 99]]
    tanks = [{"id": "a", "analyzers": {"water_colour": {"polygon": left},
              "foam_coverage": {"polygon": left, "kernel_px": 1}}},
             {"id": "b", "analyzers": {"water_colour": {"polygon": right}}}]
    frame = image()
    frame[:, :50] = 240
    pipe = SourcePipeline(None, None, [], None, analyzers=build_analyzers(None, tanks))
    m, _, _ = pipe._run_analyzers(frame, START)
    assert [(x["tank_id"], x["water_colour"]["status"]) for x in m["tanks"]] == [
        ("a", "no_water"), ("b", "ok")]


def test_concurrent_emit_and_recovery(tmp_path, monkeypatch):
    store = EventStore(tmp_path)
    append = store._append
    def blocked(ev):
        raise OSError(errno.ENOSPC, "test disk full")
    monkeypatch.setattr(store, "_append", blocked)
    with ThreadPoolExecutor(2) as executor:
        events = list(executor.map(lambda n: store.emit("camera", "overflow", START+n, {}), range(20)))
    assert store.unsaved == 20
    monkeypatch.setattr(store, "_append", append)
    store.retry_unsaved(force=True)
    records = EventStore(tmp_path).history(limit=None)
    assert records["total"] == 20
    assert {r["event_id"] for r in records["items"]} == {r["event_id"] for r in events}



def test_r10_truncated_local_video_reports_short_read(tmp_path):
    # MJPEG AVI stores the declared frame count in the header before the payload.
    good = tmp_path / "complete.avi"
    writer = cv2.VideoWriter(str(good), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert writer.isOpened()
    rng = np.random.default_rng(17)
    for _ in range(40):
        writer.write(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8))
    writer.release()
    payload = good.read_bytes()
    broken = tmp_path / "short.avi"
    broken.write_bytes(payload[:len(payload)//2])
    cap = cv2.VideoCapture(str(broken))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40
    finally:
        cap.release()
    source = StreamSource("camera", str(broken), realtime=False)
    source._run()
    assert 0 < source.frames_received < 40
    assert source.last_error, (source.state, source.frames_received, source.last_error)


def test_zero_byte_file_and_camera_without_frames(tmp_path):
    import time
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    source = StreamSource("file", str(empty), reconnect_initial_s=0.01).start()
    try:
        deadline = time.monotonic() + 2
        while source.reconnects < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert source.reconnects >= 2 and source.frames_received == 0
        assert source.last_error and not source.health()["healthy"]
    finally:
        source.stop()
    blocked = threading.Event()
    release = threading.Event()
    def stalled():
        blocked.set()
        release.wait(2)
        return False, None
    cap = SimpleNamespace(isOpened=lambda: True, read=stalled, release=lambda: None)
    camera = StreamSource("camera", "rtsp://unused", open_fn=lambda _: cap).start()
    try:
        assert blocked.wait(1)
        assert camera.read(.05) is None and not camera.health()["healthy"]
        pipe = SourcePipeline(camera, None, [], EventStore(tmp_path), offline_grace_s=0)
        pipe._started_mono = time.monotonic()
        pipe._check_health()
        assert pipe.event_counts["source_offline"] == 1
    finally:
        release.set()
        camera.stop()


def test_stop_during_clip_write(tmp_path, monkeypatch):
    started = threading.Event()
    allowed = threading.Event()
    recorder = ClipRecorder(tmp_path, post_s=1)
    write = recorder._write
    def delayed(clip):
        started.set()
        assert allowed.wait(3)
        write(clip)
    monkeypatch.setattr(recorder, "_write", delayed)
    recorder.push(image(), START)
    name = recorder.start_clip("resized", START)
    recorder.push(image(200)[:60, :60], START+1)
    assert started.wait(1)
    pipeline = SourcePipeline(StreamSource("camera", "unused"), None, [], EventStore(tmp_path), clips=recorder)
    with ThreadPoolExecutor(1) as pool:
        stopping = pool.submit(pipeline.stop)
        allowed.set()
        stopping.result(timeout=10)
    cap = cv2.VideoCapture(str(tmp_path / name))
    try:
        assert sum(cap.read()[0] for _ in range(3)) == 2
        assert recorder.clips_written == 1
    finally:
        cap.release()

def test_r11_blocked_capture_cannot_revive_stopped_service():
    entered, resume = threading.Event(), threading.Event()
    def read():
        entered.set()
        resume.wait(12)
        return True, image()
    cap = SimpleNamespace(isOpened=lambda: True, read=read, release=lambda: None)
    source = StreamSource("camera", "0", open_fn=lambda _: cap).start()
    try:
        assert entered.wait(1)
        source.stop()
    finally:
        resume.set()
        source._thread.join(timeout=2)
    assert not source._thread.is_alive()
    assert source.state == State.STOPPED and source.frames_received == 0


def test_r12_events_beyond_the_memory_limit_are_reported(tmp_path, monkeypatch, caplog):
    store = EventStore(tmp_path)
    monkeypatch.setattr(store, "MAX_UNSAVED", 5)
    store._unsaved = type(store._unsaved)(maxlen=5)
    append = store._append

    def blocked(ev):
        raise OSError(errno.ENOSPC, "test disk full")
    monkeypatch.setattr(store, "_append", blocked)
    events = [store.emit("camera", "overflow", START + n, {"n": n}) for n in range(6)]
    assert store.lost == 1 and store.unsaved == 5
    assert any(events[0]["event_id"] in r.getMessage() and "is lost" in r.getMessage() for r in caplog.records)
    monkeypatch.setattr(store, "_append", append)
    store.retry_unsaved(force=True)
    assert EventStore(tmp_path).history(limit=1)["total"] == 5


def test_detector_error_stays_visible_between_attempts(tmp_path, caplog):
    caplog.set_level(logging.CRITICAL)
    calls = []

    def tracker(frame):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("test")
        return []
    pipe = run_packets(tmp_path, [0, .25, .5], [40] * 3, SimpleNamespace(update=tracker),
                       detect_fps=1, analyze_fps=4, analyze_warmup_frames=0)
    assert len(calls) == 1 and pipe.latest_observation["status"] == "error"
    calls.clear()
    pipe = run_packets(tmp_path, [0, .25, 1, 1.25], [40] * 4, SimpleNamespace(update=tracker),
                       detect_fps=1, analyze_fps=4, analyze_warmup_frames=0)
    assert len(calls) == 2 and pipe.latest_observation["status"] == "ok"


def test_late_async_result_does_not_shorten_the_dwell():
    zone = ZoneIntrusionRule("zone", FULL, min_dwell_s=1, lost_timeout_s=2)
    zone.update([OBJECT], START)
    zone.update([], START + 0.9)                     # no result yet, time of the current frame
    assert not zone.update([OBJECT], START + 0.5)    # the result carries the time of its own frame
    assert not zone.update([OBJECT], START + 0.95)
    assert zone.update([OBJECT], START + 1.0)


def test_complete_video_reports_no_short_read(tmp_path):
    path = tmp_path / "complete.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (100, 100))
    for _ in range(40):
        writer.write(image())
    writer.release()
    source = StreamSource("camera", str(path), realtime=False)
    source._run()
    assert source.frames_received == 40 and source.last_error is None
