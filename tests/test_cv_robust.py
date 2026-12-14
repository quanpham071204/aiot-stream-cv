"""Faults of the same kinds as the CV reviews found (clock, silent failure, lost alarm), from a sweep of aiot/."""
import json
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from aiot.analyzers.overflow import Overflow
from aiot.api import make_server, serve_in_background
from aiot.async_tracker import AsyncTracker, NullTracker
from aiot.events import EventStore
from aiot.evidence import ClipRecorder
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.stream import State, StreamSource
from aiot.vision import Track

FULL = [[0, 0], [99, 0], [99, 99], [0, 99]]
START = 10000
REAL_TIME = time.time


def image(value=40):
    return np.full((100, 100, 3), value, np.uint8)


def wait_for(condition, timeout=3.0):
    limit = time.monotonic() + timeout
    while not condition() and time.monotonic() < limit:
        time.sleep(0.01)
    return condition()


def pipeline(tmp_path, values, tracker=None, rules=(), analyzers=(), **kwargs):
    source = StreamSource("camera", "unused", buffer_size=len(values) + 1)
    for i, value in enumerate(values):
        source._push(image(value), START + i)
    source.state = State.ENDED
    return SourcePipeline(source, tracker or NullTracker(), list(rules), EventStore(tmp_path),
                          analyzers=list(analyzers), **kwargs)


# --- wall clock set back -------------------------------------------------------------------------------------
def test_hung_camera_is_not_healthy_after_the_clock_goes_back(monkeypatch):
    source = StreamSource("camera", "rtsp://unused", stale_after_s=0.05)
    source._push(image(), time.time())
    source.state = State.RUNNING
    monkeypatch.setattr(time, "time", lambda: REAL_TIME() - 3600)
    time.sleep(0.1)
    health = source.health()
    assert not health["healthy"] and health["last_frame_age_s"] >= 0


def test_video_keeps_its_pace_after_the_clock_goes_back(tmp_path, monkeypatch):
    """Every frame leaves at its own time, 50 ms apart at 20 fps. The clocks are simulated: no real waiting."""
    path = tmp_path / "v.avi"
    path.write_bytes(b"")
    source = StreamSource("camera", str(path), buffer_size=20)
    mono, left, sent = [500.0], [10], []

    class Capture:
        def get(self, prop):
            return {cv2.CAP_PROP_FPS: 20, cv2.CAP_PROP_FRAME_COUNT: 10}.get(prop, 0)

        def read(self):
            mono[0] += 0.01 + 0.004 * (left[0] % 3)       # decoding takes time, and not always the same
            left[0] -= 1
            return (True, image()) if left[0] >= 0 else (False, None)

    class Stop:
        def is_set(self):
            return False

        def wait(self, seconds):
            mono[0] += seconds

    push = source._push
    source._push = lambda frame, t: (sent.append(mono[0]), push(frame, t))
    source._stop = Stop()
    with monkeypatch.context() as m:
        m.setattr(time, "monotonic", lambda: mono[0])
        m.setattr(time, "time", lambda: 1e9 - (3600 if len(sent) > 3 else 0))
        assert source._pump(Capture()) == (True, True)
    assert len(sent) == 10
    assert sent[1:] == pytest.approx([500.0 + 0.05 * k for k in range(1, 10)])


def test_frame_rates_are_not_inflated_by_bursts(tmp_path, monkeypatch):
    """24 frames per second that arrive, and are finished, in pairs: 5 ms apart, then a longer pause."""
    p = pipeline(tmp_path, [])
    mono = [500.0]
    with monkeypatch.context() as m:
        m.setattr(time, "monotonic", lambda: mono[0])
        for k in range(400):
            mono[0] += 0.005 if k % 2 else 2 / 24 - 0.005
            p.source._push(image(), mono[0])
            p._frame_done(None, p.source._buf[-1])
        health = p.health()
    assert health["processing_fps"] == pytest.approx(24, abs=1.5)
    assert health["fps"] == pytest.approx(24, abs=1.5)


def test_never_connected_camera_is_reported_after_the_clock_goes_back(tmp_path, monkeypatch):
    source = StreamSource("camera", "rtsp://unused", open_fn=lambda _: None, reconnect_initial_s=0.05)
    p = SourcePipeline(source, NullTracker(), [], EventStore(tmp_path), offline_grace_s=0.2)
    p.start()
    monkeypatch.setattr(time, "time", lambda: REAL_TIME() - 3600)
    try:
        assert wait_for(lambda: p.event_counts["source_offline"] == 1)
    finally:
        p.stop()


def test_old_async_result_expires_after_the_clock_goes_back(monkeypatch):
    release = threading.Event()
    calls = []

    class Slow:
        def update(self, frame):
            calls.append(1)
            if len(calls) > 1:
                release.wait(5)
            return [Track(1, "bottle", 0.9, (10, 10, 20, 20))]
    tracker = AsyncTracker(Slow(), max_age_s=0.1)
    try:
        tracker.submit(image(), START)
        assert wait_for(lambda: tracker.runs == 1)
        monkeypatch.setattr(time, "time", lambda: REAL_TIME() - 3600)
        time.sleep(0.2)
        assert tracker.submit(image(), START + 1) == ([], None, False)
    finally:
        release.set()
        tracker.stop()


def test_clip_closes_when_the_camera_stops_and_the_clock_goes_back(tmp_path, monkeypatch):
    p = SourcePipeline(StreamSource("camera", "rtsp://unused", open_fn=lambda _: None), NullTracker(), [],
                       EventStore(tmp_path), clips=ClipRecorder(tmp_path / "evidence", post_s=0.2))
    p.clips.push(image(), time.time())
    p.clips.start_clip("spill", time.time())
    monkeypatch.setattr(time, "time", lambda: REAL_TIME() - 3600)
    p.start()
    try:
        assert wait_for(lambda: p.clips.clips_written == 1, 5)
    finally:
        p.stop()


# --- failures that looked like "nothing detected" ------------------------------------------------------------
def test_failing_async_detector_is_reported_and_keeps_the_analyzers(tmp_path):
    class Broken:
        def update(self, frame):
            raise RuntimeError("no weights")
    tracker = AsyncTracker(Broken())
    try:
        tracker.submit(image(), START)
        assert wait_for(lambda: tracker.errors == 1)
        p = pipeline(tmp_path, [40, 40], tracker, analyzers=[Overflow(FULL, learn_frames=1)])
        p._run()
        assert p.latest_observation["status"] == "error" and "no weights" in p.latest_observation["error"]
        assert p.latest_observation["analyzers"]["overflow"]["status"] == "ok"
    finally:
        tracker.stop()


def test_hung_async_detector_is_reported(tmp_path):
    release = threading.Event()

    class Hung:
        def update(self, frame):
            release.wait(5)
            return []
    tracker = AsyncTracker(Hung(), max_age_s=0.1)
    try:
        tracker.submit(image(), START)
        time.sleep(0.3)
        p = pipeline(tmp_path, [40], tracker)
        p._run()
        assert p.latest_observation["status"] == "error"
        release.set()
        assert wait_for(lambda: tracker.runs >= 1)
        assert tracker.fault is None
    finally:
        release.set()
        tracker.stop()


# --- one bad step must not end the monitoring ----------------------------------------------------------------
def test_rule_failure_does_not_stop_monitoring(tmp_path):
    class BadRule(ZoneIntrusionRule):
        def update(self, *args, **kwargs):
            raise ValueError("bad box")
    p = pipeline(tmp_path, [40, 200, 200, 200], rules=[BadRule("zone", FULL)],
                 analyzers=[Overflow(FULL, learn_frames=1)])
    p._run()
    assert p.event_counts["overflow"] == 1 and p.frames_processed == 4


def test_unusable_box_does_not_lose_the_overflow_alarm(tmp_path):
    class NanBox:
        def update(self, frame):
            return [Track(1, "bottle", 0.9, (float("nan"), 0, 10, 10))]
    p = pipeline(tmp_path, [40, 200, 200, 200], NanBox(), analyzers=[Overflow(FULL, learn_frames=1)])
    p._run()
    assert p.event_counts["overflow"] == 1 and p.frames_processed == 4


def test_unexpected_fault_costs_one_frame_not_the_pipeline(tmp_path, monkeypatch):
    p = pipeline(tmp_path, [40, 40, 40])
    done, seen = p._frame_done, []

    def faulty(annotated, pkt):
        seen.append(1)
        if len(seen) == 1:
            raise RuntimeError("unexpected")
        return done(annotated, pkt)
    monkeypatch.setattr(p, "_frame_done", faulty)
    p._run()
    assert len(seen) == 3 and p.frame_errors == 1 and p.latest_observation["status"] == "ok"


# --- start-up on a busy computer -----------------------------------------------------------------------------
def test_first_frames_are_kept_for_learning_when_the_computer_is_slow():
    source = StreamSource("camera", "unused", buffer_size=2, keep_first=4)
    for i in range(20):
        source._push(image(i), START + i)
    got = [int(source.read(0).frame[0, 0, 0]) for _ in range(6)]
    assert got == [0, 1, 2, 3, 18, 19] and source.frames_dropped == 14
    for i in range(5):
        source._push(image(100 + i), START + 50 + i)
    assert [int(source.read(0).frame[0, 0, 0]) for _ in range(2)] == [103, 104]


def test_service_keeps_the_warmup_frames(tmp_path):
    import run
    pipes, _ = run.build({"model": {"enabled": False}, "events": {"dir": str(tmp_path)},
                          "stream": {"analyze_warmup_frames": 7}, "sources": [{"id": "a", "uri": "x.mp4"}]})
    assert pipes["a"].source.keep_first == 7


# --- configuration and API -----------------------------------------------------------------------------------
def test_two_sources_with_one_id_are_refused(tmp_path):
    import run
    with pytest.raises(ValueError, match="duplicate"):
        run.build({"model": {"enabled": False}, "events": {"dir": str(tmp_path)},
                   "sources": [{"id": "a", "uri": "x.mp4"}, {"id": "a", "uri": "y.mp4"}]})


def test_api_answers_with_an_error_code_when_the_log_cannot_be_read(tmp_path, monkeypatch):
    store = EventStore(tmp_path)
    server = make_server("127.0.0.1", 0, {}, store)
    serve_in_background(server)
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def status(path):
        try:
            with urllib.request.urlopen(base + path, timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            assert "error" in json.loads(e.read())
            return e.code
    try:
        assert status("/evidence/a%00.jpg") == 404

        def denied():
            raise PermissionError("locked by another program")
        monkeypatch.setattr(store, "_records", denied)
        assert status("/events/history") == 500 and status("/events/x") == 500
        assert status("/health") == 200
    finally:
        server.shutdown()


# --- everything at once --------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_random_faults_never_lose_a_spill_or_stop_the_pipeline(tmp_path, monkeypatch, caplog, seed):
    """Clock jumps, detector faults, unusable boxes, a full disk and burst timestamps, in random order.
    Every spill must give exactly one event, on disk, and the observation must stay valid JSON."""
    caplog.set_level("CRITICAL")
    rng = np.random.default_rng(seed)
    values, times, t, spills = [40] * 12, [], 1.8e9, 0
    for _ in range(12):
        values += [200] * 12 + [40] * 8
        spills += 1
    jump_at = {12 + 20 * i + int(rng.integers(0, 20)): float(rng.choice([-3600, -60, -5, 5, 3600]))
               for i in range(12) if rng.random() < 0.6}
    for i in range(len(values)):
        t += jump_at.get(i, 0.0) + (0.0 if rng.random() < 0.1 and i not in jump_at else 0.5)
        times.append(t)

    class Faulty:
        def update(self, frame):
            r = rng.random()
            if r < 0.15:
                raise RuntimeError("detector fault")
            if r < 0.25:
                return [Track(1, "bottle", 0.9, (float("nan"), float("inf"), 1, 1))]
            return [Track(int(rng.integers(1, 4)), "bottle", 0.9, (10, 10, 20, 20))]

    source = StreamSource("camera", "unused", buffer_size=len(values))
    for value, when in zip(values, times, strict=True):
        source._push(image(value), when)
    source.state = State.ENDED
    store = EventStore(tmp_path)
    append = store._append

    def flaky(ev):
        if rng.random() < 0.4:
            raise OSError(28, "test disk full")
        append(ev)
    monkeypatch.setattr(store, "_append", flaky)
    p = SourcePipeline(source, Faulty(), [ZoneIntrusionRule("zone", FULL, min_dwell_s=1)], store,
                       analyzers=[Overflow(FULL, learn_frames=10, confirm_s=0.25, cooldown_s=0)])
    emitted = []
    emit = store.emit

    def record(source_id, kind, when, *args, **kw):
        if kind == "overflow":
            emitted.append((p.frames_processed - 12) // 20)     # number of the spill being shown
        return emit(source_id, kind, when, *args, **kw)
    monkeypatch.setattr(store, "emit", record)
    p._run()
    assert p.frame_errors == 0 and p.frames_processed == len(values)
    assert emitted == list(range(spills))
    json.dumps(p.latest_observation, allow_nan=False)
    json.dumps(p.metrics(), allow_nan=False)
    monkeypatch.setattr(store, "_append", append)
    store.retry_unsaved(force=True)
    saved = EventStore(tmp_path).history(limit=None, event_type="overflow")
    assert saved["total"] == spills and store.lost == 0
