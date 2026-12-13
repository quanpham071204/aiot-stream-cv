"""Faults found by the whole-CV review: none of them may stop monitoring or raise an alarm by itself
(no camera or model)."""
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_analyze_fps import ClipSource, CountingTracker

from aiot.analyzers import Analyzer, AnalyzerResult
from aiot.analyzers.foam import FoamCoverage
from aiot.analyzers.overflow import Overflow
from aiot.async_tracker import AsyncTracker
from aiot.events import EventStore
from aiot.evidence import ClipRecorder
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.stream import State, StreamSource
from aiot.vision import Track

H, W = 48, 64
FULL = [[0, 0], [W, 0], [W, H], [0, H]]


def wait_until(check, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.005)
    return False


# ---- N1: a capture that raises -----------------------------------------------------------------------------

class RaisingCap:
    def __init__(self, good=1, release_fails=False):
        self.good, self.release_fails, self.released = good, release_fails, False

    def isOpened(self):
        return True

    def get(self, prop):
        return 0

    def read(self):
        if self.good <= 0:
            raise cv2.error("synthetic decoder fault")
        self.good -= 1
        return True, np.zeros((H, W, 3), np.uint8)

    def release(self):
        self.released = True
        if self.release_fails:
            raise RuntimeError("synthetic release fault")


@pytest.mark.parametrize("release_fails", [False, True])
def test_camera_read_exception_reconnects_and_releases(release_fails):
    caps = []

    def open_fn(uri):
        caps.append(RaisingCap(release_fails=release_fails))
        return caps[-1]

    src = StreamSource("cam", "rtsp://x", open_fn=open_fn, reconnect_initial_s=0.01, reconnect_max_s=0.01).start()
    try:
        assert wait_until(lambda: src.reconnects >= 2 and len(caps) >= 3)
        assert src._thread.is_alive() and caps[0].released
        assert "synthetic" in src.last_error
    finally:
        src.stop()


def test_file_read_exception_ends_the_file_and_keeps_the_error():
    cap = RaisingCap(good=2)
    src = StreamSource("clip", "x.mp4", open_fn=lambda uri: cap, realtime=False).start()
    try:
        assert wait_until(lambda: src.state == State.ENDED)
        assert cap.released and "synthetic decoder fault" in src.last_error and src.frames_received == 2
    finally:
        src.stop()


def test_looping_file_without_a_single_frame_backs_off():
    opened = []

    def open_fn(uri):
        opened.append(1)
        return RaisingCap(good=0)

    src = StreamSource("clip", "x.mp4", open_fn=open_fn, loop=True, reconnect_initial_s=0.05).start()
    try:
        assert wait_until(lambda: src.reconnects >= 2)
        assert len(opened) <= src.reconnects + 1      # no busy loop
    finally:
        src.stop()


# ---- N2: overlay / foam-mask faults ------------------------------------------------------------------------

class BadDraw(Analyzer):
    name = "bad_draw"

    def process(self, frame, t):
        return AnalyzerResult({"status": "ok"})

    def draw(self, frame):
        raise RuntimeError("synthetic draw fault")


def test_draw_fault_does_not_stop_the_pipeline(tmp_path):
    p = SourcePipeline(ClipSource(5), CountingTracker(), [], EventStore(tmp_path), analyzers=[BadDraw()])
    p.run_until_end()
    assert p.frames_processed == 5
    assert p.latest_observation["analyzers"]["bad_draw"]["status"] == "ok"


def test_foam_mask_fault_does_not_stop_the_pipeline_or_the_zone_rule(tmp_path, monkeypatch):
    def fail(self, shape):
        raise RuntimeError("synthetic mask fault")

    monkeypatch.setattr(FoamCoverage, "frame_mask", fail)
    rule = ZoneIntrusionRule("tank", FULL, min_dwell_s=0.0, event_type="foreign_object", foam_max=0.5)
    p = SourcePipeline(ClipSource(5), CountingTracker(), [rule], EventStore(tmp_path),
                       analyzers=[FoamCoverage(colors=["white"], surface_refine=False)])
    p.run_until_end()
    assert p.frames_processed == 5
    assert p.event_counts["foreign_object"] == 1      # no mask: the filter is skipped, the alarm is kept


# ---- N3: one slow detection must not count as many ---------------------------------------------------------

class OneResult:
    """First detection succeeds, the second never finishes until released."""

    def __init__(self):
        self.calls, self.release = 0, threading.Event()

    def update(self, frame):
        self.calls += 1
        if self.calls > 1:
            self.release.wait(10)
        return [Track(1, "bottle", 0.9, (10, 10, 20, 20))]


def foreign_rule(dwell=1.0):
    return ZoneIntrusionRule("tank", FULL, min_dwell_s=dwell, event_type="foreign_object")


class SlowClip(ClipSource):
    """ClipSource that lets the async worker finish its first result before the rest is read."""

    def __init__(self, n, ready):
        super().__init__(n)
        self.ready, self.reads = ready, 0

    def read(self, timeout=0.5):
        self.reads += 1
        if self.reads > 1:
            assert wait_until(self.ready)
        return super().read(timeout)


def test_one_async_detection_does_not_fill_the_dwell_time(tmp_path):
    slow = OneResult()
    tracker = AsyncTracker(slow)
    p = SourcePipeline(SlowClip(48, lambda: tracker.runs >= 1), tracker, [foreign_rule()], EventStore(tmp_path))
    try:
        p.run_until_end()                             # 2 s of video, one finished detection
        assert tracker.runs == 1
        assert p.event_counts["foreign_object"] == 0
        assert p.latest_observation["tracks"]         # still shown on the dashboard
    finally:
        slow.release.set()
        tracker.stop()


def test_async_dwell_is_measured_between_the_detected_frames(tmp_path):
    tracker = AsyncTracker(CountingTracker())
    n = {"reads": 0}

    def ready():
        return tracker.runs >= n["reads"]

    class Paced(ClipSource):
        def read(self, timeout=0.5):
            assert wait_until(ready)                  # every frame gets its own result
            n["reads"] += 1
            return super().read(timeout)

    p = SourcePipeline(Paced(48), tracker, [foreign_rule()], EventStore(tmp_path))
    try:
        p.run_until_end()
        ev = [e for e in p.store.recent() if e["event_type"] == "foreign_object"]
        assert p.event_counts["foreign_object"] == 1
        assert ev[0]["result"]["dwell_s"] == pytest.approx(1.0, abs=0.05)
    finally:
        tracker.stop()


# ---- N4: the stabiliser's black border is not a spill ------------------------------------------------------

def scene():
    return np.full((H, W, 3), 120, np.uint8)


def learnt(**kw):
    ov = Overflow(FULL, learn_frames=3, confirm_frames=3, confirm_s=0.25, **kw)
    for i in range(3):
        ov.process(scene(), i * 0.04)
    return ov


def border(cols):
    frame, valid = scene(), np.ones((H, W), bool)
    frame[:, :cols] = 0
    valid[:, :cols] = False
    return frame, valid


def test_border_alone_raises_no_overflow():
    ov = learnt()
    frame, ov.valid_mask = border(14)                 # 22 % of the zone, above on_ratio
    events = [e for i in range(20) for e in ov.process(frame, 1 + i * 0.04).events]
    assert events == [] and ov.ratio == 0.0


def test_spill_next_to_the_border_is_still_found():
    ov = learnt()
    frame, ov.valid_mask = border(14)
    frame[:, 40:] = 220
    events = [e for i in range(5) for e in ov.process(frame, 1 + i * 0.04).events]
    assert len(events) == 1
    assert events[0]["changed_ratio"] == pytest.approx(24 / 50, abs=0.05)   # share of the visible part


def test_border_is_never_learnt_as_the_empty_zone():
    ov = Overflow(FULL, learn_frames=3)
    frame, ov.valid_mask = border(14)
    for i in range(3):
        ov.process(frame, i * 0.04)
    ov.valid_mask = None                              # camera back: the band shows the normal scene
    for i in range(10):
        assert ov.process(scene(), 1 + i * 0.04).events == []
    assert ov.ratio == 0.0


def test_zone_mostly_out_of_view_is_an_error_not_quiet():
    ov = learnt()
    frame, ov.valid_mask = border(40)
    with pytest.raises(ValueError, match="visible"):
        ov.process(frame, 1.0)


def test_zone_out_of_view_while_learning_is_not_learnt():
    ov = Overflow(FULL, learn_frames=3)
    frame, ov.valid_mask = border(40)
    for i in range(5):
        with pytest.raises(ValueError, match="visible"):
            ov.process(frame, i * 0.04)
    assert ov.reference is None


def test_border_that_changes_side_while_learning_restarts_it():
    ov = Overflow(FULL, learn_frames=3)
    left, left_ok = border(25)
    ov.valid_mask = left_ok
    ov.process(left, 0.0)
    ov.valid_mask = left_ok[:, ::-1]
    for i in range(3):
        ov.process(left[:, ::-1], 0.1 + i * 0.04)
    assert ov.reference is not None


def test_pipeline_gives_overflow_the_valid_mask(tmp_path):
    ov = learnt()
    p = SourcePipeline(ClipSource(1), None, [], EventStore(tmp_path), analyzers=[ov])
    frame, valid = border(14)
    for i in range(5):
        meas, events, _ = p._run_analyzers(frame, 1 + i * 0.04, valid=valid)
        assert events == [] and meas["overflow"]["changed_ratio"] == 0.0


def test_three_frames_minutes_apart_do_not_confirm_a_spill():
    ov = learnt()
    wet = scene()
    wet[:, 40:] = 220
    assert [e for t in (1, 61, 121) for e in ov.process(wet, t).events] == []


# ---- N5: storage faults ------------------------------------------------------------------------------------

def test_metadata_fault_keeps_the_event(tmp_path, monkeypatch):
    store = EventStore(tmp_path)

    def fail(*a):
        raise OSError("synthetic disk full")

    monkeypatch.setattr(store, "_save_meta", fail)
    ev = store.emit("s", "overflow", time.time(), {})
    assert [e["event_id"] for e in EventStore(tmp_path).recent()] == [ev["event_id"]]


def test_event_log_fault_is_kept_in_memory_and_written_later(tmp_path, monkeypatch):
    store = EventStore(tmp_path)
    clock = [1000.0]
    monkeypatch.setattr(store, "_now", lambda: clock[0])
    real_open, broken = Path.open, [True]

    def flaky(self, *a, **k):
        if broken[0] and self.name == "events.jsonl":
            raise OSError("synthetic disk full")
        return real_open(self, *a, **k)

    monkeypatch.setattr(Path, "open", flaky)
    first = store.emit("s", "overflow", 1.0, {"n": 1})["event_id"]
    second = store.emit("s", "overflow", 2.0, {"n": 2})["event_id"]
    assert [e["event_id"] for e in store.recent()] == [second, first] and store.unsaved == 2
    broken[0] = False
    assert store.get(first)["event_id"] == first                  # visible although not on disk yet
    store.retry_unsaved()
    assert store.unsaved == 2                                     # throttled
    clock[0] += 60
    store.retry_unsaved()
    assert store.unsaved == 0
    assert [e["event_id"] for e in EventStore(tmp_path)._records()] == [first, second]   # order, no duplicate


def test_storage_fault_does_not_stop_the_pipeline(tmp_path, monkeypatch):
    store = EventStore(tmp_path)
    clips = ClipRecorder(tmp_path / "evidence", 0.1, 0.1)
    p = SourcePipeline(ClipSource(5), CountingTracker(), [foreign_rule(0.0)], store, clips=clips)

    def fail(*a, **k):
        raise OSError("synthetic disk full")

    for name in ("_save_meta", "_append"):
        monkeypatch.setattr(store, name, fail)
    monkeypatch.setattr(clips, "start_clip", fail)
    monkeypatch.setattr(clips, "push", fail)
    p.run_until_end()
    assert p.frames_processed == 5 and p.event_counts["foreign_object"] == 1
    assert store.unsaved >= 1


def test_clip_status_fault_does_not_leave_the_clip_active(tmp_path, monkeypatch):
    store = EventStore(tmp_path)
    ev = store.emit("s", "overflow", 1.0, {}, event_id="e1", clip_name="e1.mp4")
    monkeypatch.setattr(store, "_save_meta", lambda *a: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        store.update_clip("e1.mp4", "ready")
    assert ev["event_id"] not in store._active_clips
