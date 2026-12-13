"""Regression tests for the fourth CV review (2026-12-13). Simulated cameras, clocks and disk faults only."""
import errno
import json
import logging
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import run
from aiot import stream, timeutil
from aiot.analyzers import build_analyzers
from aiot.analyzers.foam import FoamCoverage
from aiot.analyzers.overflow import Overflow
from aiot.analyzers.water_colour import WaterColour
from aiot.api import make_server
from aiot.async_tracker import AsyncTracker, NullTracker
from aiot.events import EventStore, timestamp
from aiot.evidence import ClipRecorder
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.stabilize import Stabilizer
from aiot.stream import State, StreamSource
from aiot.vision import Track

FULL = [[0, 0], [63, 0], [63, 63], [0, 63]]
T0 = 1.8e9
NAN = float("nan")


def image(value=0, side=64):
    return np.full((side, side, 3), value, np.uint8)


def wait_for(condition, timeout=4.0):
    limit = time.monotonic() + timeout
    while not condition() and time.monotonic() < limit:
        time.sleep(0.005)
    return condition()


def disk_full(*args, **kwargs):
    raise OSError(errno.ENOSPC, "simulated full disk")


class Cap:
    """Camera or file that returns the given images; ``on_read(i)`` runs before image i."""

    def __init__(self, images, fps=2, on_read=lambda i: None):
        self.images, self.fps, self.on_read, self.i = images, fps, on_read, 0

    def isOpened(self):
        return True

    def get(self, key):
        return self.fps if key == cv2.CAP_PROP_FPS else len(self.images)

    def read(self):
        self.on_read(self.i)
        if self.i >= len(self.images):
            return False, None
        self.i += 1
        return True, self.images[self.i - 1]

    def release(self):
        pass


@pytest.fixture
def clock(monkeypatch):
    """Simulated time: waiting in the reader advances it; ``step`` is how far the wall clock was moved."""
    c = SimpleNamespace(t=0.0, step=0.0)
    fake = SimpleNamespace(monotonic=lambda: c.t, time=lambda: T0 + c.t + c.step)
    monkeypatch.setattr(timeutil, "time", fake)
    monkeypatch.setattr(timeutil, "_WALL0", T0)
    monkeypatch.setattr(timeutil, "_MONO0", 0.0)
    monkeypatch.setattr(stream, "time", fake)
    return c


def simulated_source(clock, monkeypatch, caps, **kwargs):
    source = StreamSource("camera", "x.mp4", open_fn=lambda _: caps.pop(0), buffer_size=500, **kwargs)
    monkeypatch.setattr(source._stop, "wait", lambda dt: setattr(clock, "t", clock.t + dt))
    return source


def pipeline(tmp_path, values, tracker=None, rules=(), step=1.0, **kwargs):
    source = StreamSource("camera", "unused", buffer_size=len(values) + 1)
    for i, value in enumerate(values):
        source._push(image(value), T0 + i * step)
    source.state = State.ENDED
    return SourcePipeline(source, tracker or NullTracker(), list(rules), EventStore(tmp_path), **kwargs)


class Gate:
    """Detector that waits for ``go`` and then returns ``tracks`` or fails."""

    def __init__(self, tracks=(), error=None):
        self.entered, self.go, self.tracks, self.error = threading.Event(), threading.Event(), tracks, error

    def update(self, frame):
        self.entered.set()
        self.go.wait(20)
        if self.error:
            raise RuntimeError(self.error)
        return list(self.tracks)


# --- the clock is set while something is being timed ----------------------------------------------------------
def test_clock_jump_changes_no_alarm(tmp_path, clock, monkeypatch):
    """Spill confirmation and cooldown, dwell time, clip window and latency, with the jump at every frame."""
    values = [0] * 4 + [255] * 4 + [0] * 3 + [255] * 14

    def alarms(jump, at, folder):
        clock.t = clock.step = 0.0

        def on_read(i):
            if i == at:
                clock.step = jump
        source = simulated_source(clock, monkeypatch, [Cap([image(v) for v in values], on_read=on_read)])
        source._run()
        source.state = State.ENDED
        store = EventStore(folder)
        track = Track(1, "person", 0.9, (10, 10, 20, 20))
        p = SourcePipeline(source, SimpleNamespace(update=lambda f: [track]),
                           [ZoneIntrusionRule("z", FULL, min_dwell_s=1.5)], store,
                           clips=ClipRecorder(folder / "evidence", pre_s=1, post_s=2),
                           analyzers=[Overflow(FULL, learn_frames=2, confirm_frames=9, confirm_s=1, cooldown_s=8)])
        seen, sizes = [], []
        emit = store.emit
        store.emit = lambda s, kind, t, *a, **k: (seen.append((kind, round(t - T0, 3))), emit(s, kind, t, *a, **k))
        p.clips._write_async = lambda clip: sizes.append([round(t - T0, 3) for t, _ in clip.frames])
        p._run()
        return [e for e in seen if e[0] != "source_ended"], sizes

    expected = alarms(0, 0, tmp_path / "none")
    assert expected[0] == [("zone_intrusion", 1.5), ("overflow", 3.0), ("overflow", 11.0)]
    for n, (jump, at) in enumerate((j, i) for j in (-3600, -60, -1, 1, 5, 60, 3600, 31536000) for i in (3, 5, 7, 12)):
        assert alarms(jump, at, tmp_path / str(n)) == expected, (jump, at)


def test_times_are_reported_on_the_corrected_clock(clock):
    assert timestamp(timeutil.iso(timeutil.now())) == T0
    clock.t, clock.step = 10.0, 3600.0
    assert timestamp(timeutil.iso(timeutil.now())) == T0 + 3610
    assert timeutil.now() == T0 + 10


def test_moved_clock_does_not_expire_new_evidence(tmp_path, monkeypatch):
    store = EventStore(tmp_path, retention_days=1)
    ev = store.emit("a", "overflow", timeutil.now(), {}, frame=image())
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 366 * 86400)
    assert store.cleanup() == 0 and (tmp_path / ev["evidence_path"]).is_file()
    monkeypatch.undo()
    assert store.cleanup(now=time.time() + 2 * 86400) == 1


# --- reading the camera ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["isOpened", "release"])
def test_backend_fault_while_opening_is_retried(method):
    def fail():
        raise cv2.error("backend fault")
    bad = Cap([])
    bad.isOpened = lambda: False
    setattr(bad, method, fail)
    caps = [bad, Cap([image(), image()])]
    source = StreamSource("camera", "x.mp4", open_fn=lambda _: caps.pop(0), reconnect_initial_s=0, realtime=False)
    source._run()
    assert source.frames_received == 2 and source.state == State.ENDED


def test_looping_video_keeps_its_pace(clock, monkeypatch):
    caps = [Cap([image(), image()]) for _ in range(3)]
    source = simulated_source(clock, monkeypatch, caps, loop=True)
    open_fn = source._open_fn
    source._open_fn = lambda uri: open_fn(uri) if caps else source._stop.set()
    source._run()
    times = [source.read(0).measured_at - T0 for _ in range(6)]
    assert times == [0, 0.5, 1, 1.5, 2, 2.5]


def test_new_resolution_is_learnt_from_its_first_frames():
    source = StreamSource("camera", "x.mp4", keep_first=10, buffer_size=4)
    overflow = Overflow([[2, 2], [18, 2], [18, 18], [2, 18]])
    frames = [image(0, 24)] * 8 + [image(0, 32)] * 10 + [image(255, 32)] * 18
    for i, frame in enumerate(frames):
        source._push(frame, T0 + i / 24)
        assert source.health()["buffered"] <= 14
    fired = 0
    while (pkt := source.read(0)) is not None:
        fired += len(overflow.process(pkt.frame, pkt.measured_at).events)
    assert fired == 1 and overflow.reference[10, 10] == 0


def test_stopped_while_the_camera_is_being_opened():
    source = StreamSource("camera", "x.mp4", open_fn=lambda _: source._stop.set())
    source.state = State.STOPPED
    source._run()
    assert source.state == State.STOPPED and source.reconnects == 0


def test_empty_picture_is_not_a_frame():
    source = StreamSource("camera", "rtsp://x", open_fn=lambda _: None)
    assert source._pump(Cap([np.empty((0, 0, 3), np.uint8)])) == (False, False)
    assert source.frames_received == 0 and not source.health()["healthy"]


# --- object detector in its own thread ------------------------------------------------------------------------
def test_observation_before_and_after_a_slow_detector(tmp_path):
    """Nothing known yet is 'waiting'; a failure or a result is used at once, not at the next submitted frame."""
    for error, status in ((None, "ok"), ("no weights", "error")):
        gate = Gate([Track(1, "bottle", 0.9, (10, 10, 20, 20))], error)
        tracker = AsyncTracker(gate)
        try:
            p = pipeline(tmp_path / status, [0, 0, 0], tracker, [ZoneIntrusionRule("z", FULL, min_dwell_s=0)],
                         detect_fps=0.1, analyze_warmup_frames=0, analyzers=[Overflow(FULL)])
            p._step()
            assert gate.entered.wait(4)
            p._step()
            seen = p.latest_observation
            assert seen["status"] == "waiting" and "tracks" not in seen and "overflow" in seen["analyzers"]
            gate.go.set()
            assert wait_for(lambda t=tracker: t.runs or t.last_error)
            p._step()
            assert p.latest_observation["status"] == status
            found = p.store.history(event_type="zone_intrusion")["items"]
            assert len(found) == (0 if error else 1)
            if found:      # the time of the frame the object was seen on, not of the frame it was reported on
                assert timestamp(found[0]["occurred_at"]) == T0
        finally:
            gate.go.set()
            tracker.stop()


def test_hung_detector_is_reported_between_submitted_frames(tmp_path):
    gate = Gate()
    tracker = AsyncTracker(gate, max_age_s=0.05)
    try:
        p = pipeline(tmp_path, [0, 0], tracker, detect_fps=0.1, analyze_fps=0.1, analyze_warmup_frames=0)
        p._step()
        assert wait_for(lambda: tracker.fault)
        p._step()
        assert p.latest_observation["status"] == "error"
    finally:
        gate.go.set()
        tracker.stop()


# --- one fault must not cost an alarm -------------------------------------------------------------------------
class NoCopy(np.ndarray):
    def copy(self, *args, **kwargs):
        raise MemoryError("no memory for a picture")


def test_alarm_is_stored_without_a_picture_when_memory_runs_out(tmp_path):
    p = pipeline(tmp_path, [0, 255, 255, 255], analyzers=[Overflow(FULL, learn_frames=1, confirm_frames=2)])
    for pkt in p.source._buf:
        pkt.frame = pkt.frame.view(NoCopy)
    p._run()
    stored = p.store.history(event_type="overflow")["items"]
    assert len(stored) == 1 and stored[0]["evidence_path"] is None and p.frames_processed == 4


def test_fault_while_saving_old_events_does_not_stop_reading(tmp_path):
    p = pipeline(tmp_path, [0, 0])

    def broken():
        raise RuntimeError("unexpected")
    p.store.retry_unsaved = broken
    p._step()
    p._step()
    assert p.frames_processed == 2 and p.frame_errors == 0


@pytest.mark.parametrize("background", [False, True])
def test_error_observation_keeps_camera_and_frame_time(tmp_path, background):
    gate = Gate(error="no weights")
    gate.go.set()
    tracker = AsyncTracker(gate) if background else gate
    try:
        p = pipeline(tmp_path, [0, 0], tracker, stabilizer=Stabilizer())
        p._step()
        assert not background or wait_for(lambda: tracker.last_error)
        p._step()
        assert p.latest_observation["status"] == "error" and "camera" in p.latest_observation
        assert timestamp(p.latest_observation["measured_at"]) == T0 + 1
    finally:
        if background:
            tracker.stop()


def test_hidden_zone_breaks_the_confirmation():
    overflow = Overflow(FULL, learn_frames=1, confirm_frames=3)
    overflow.process(image(0), 0)
    for t in (1, 2):
        assert not overflow.process(image(255), t).events
    overflow.valid_mask = np.zeros((64, 64), bool)
    for t in range(3, 23):
        with pytest.raises(ValueError):
            overflow.process(image(255), t)
    overflow.valid_mask = None
    assert [len(overflow.process(image(255), t).events) for t in (23, 24, 25)] == [0, 0, 1]


def test_foam_outside_the_picture_is_not_measured():
    half_out = FoamCoverage([[-32, 0], [31, 0], [31, 63], [-32, 63]])
    assert half_out.coverage(image(255)) == 100
    with pytest.raises(ValueError, match="no measurable pixel"):
        FoamCoverage([[-99, 0], [-9, 0], [-9, 63], [-99, 63]]).coverage(image(255))


# --- evidence -------------------------------------------------------------------------------------------------
def test_clip_waits_for_frames_still_in_the_buffer(tmp_path, clock):
    p = pipeline(tmp_path, [0, 255, 255, 255], step=0.4, clips=ClipRecorder(tmp_path / "evidence", post_s=1),
                 analyzers=[Overflow(FULL, learn_frames=1, confirm_frames=1)])
    frames = []
    p.clips._write_async = lambda clip: frames.append([round(t - T0, 1) for t, _ in clip.frames])
    clock.t = 60.0                      # the pipeline is a minute behind the camera
    p._run()
    p.clips.flush()
    assert frames[0] == [0, 0.4, 0.8, 1.2]


def test_clip_is_written_when_no_thread_can_be_started(tmp_path, monkeypatch):
    states = []
    clips = ClipRecorder(tmp_path, post_s=0, on_status=lambda name, status, *rest: states.append(status))
    for i in range(3):
        clips.push(image(), T0 + i / 10)

    def no_thread(self):
        raise RuntimeError("can't start new thread")
    clips.start_clip("a", T0 + 0.2)
    with monkeypatch.context() as m:
        m.setattr("aiot.evidence.threading.Thread.start", no_thread)
        m.setattr("aiot.evidence.shutil.which", lambda _: None)
        clips.finish_due(T0 + 1)
    assert states == ["ready"] and (tmp_path / "a.mp4").is_file()


def test_shutdown_waits_as_long_as_the_encoder_may_take():
    assert ClipRecorder.FLUSH_S > 120


def test_vietnamese_source_and_folder_keep_their_picture(tmp_path):
    store = EventStore(tmp_path / "Đồ án bể")
    ev = store.emit("bể số 1", "overflow", T0, {}, frame=image())
    assert store.get(ev["event_id"])["image_status"] == "ready"


def test_event_is_stored_once_when_the_disk_fills_after_the_record(tmp_path, monkeypatch):
    store = EventStore(tmp_path)
    store.emit("a", "overflow", T0, {}, event_id="first")
    append = store._append

    def cut(ev):
        append(ev)
        store.path.write_bytes(store.path.read_bytes()[:-1])       # only the line end is missing
        disk_full()
    monkeypatch.setattr(store, "_append", cut)
    store.emit("a", "overflow", T0, {}, event_id="second")
    assert store.unsaved == 1 and store.history()["total"] == 2
    monkeypatch.setattr(store, "_append", append)
    store.retry_unsaved(force=True)
    store.emit("a", "overflow", T0, {}, event_id="third")
    assert [json.loads(line)["event_id"] for line in store.path.read_text("utf-8").splitlines()] == [
        "first", "second", "third"]


def test_cleanup_stops_at_the_budget_when_the_state_cannot_be_saved(tmp_path, monkeypatch):
    store = EventStore(tmp_path, max_evidence_mb=150 / 2**20)
    for name in ("old", "new"):
        store.emit("a", "overflow", T0, {}, event_id=name, clip_name=f"{name}.mp4")
        (tmp_path / f"evidence/{name}.mp4").write_bytes(bytes(100))
        store.update_clip(f"{name}.mp4", "ready")
    write = store._write_meta
    monkeypatch.setattr(store, "_write_meta", disk_full)
    assert store.cleanup() == 1 and (tmp_path / "evidence/new.mp4").is_file()
    assert store.get("old")["clip_status"] == "expired"
    monkeypatch.setattr(store, "_write_meta", write)
    store.retry_unsaved(force=True)
    assert EventStore(tmp_path).get("old")["clip_status"] == "expired"


def test_failed_clip_is_not_shown_as_interrupted(tmp_path, monkeypatch):
    store = EventStore(tmp_path)
    store.emit("a", "overflow", T0, {}, event_id="x", clip_name="x.mp4")
    write = store._write_meta
    monkeypatch.setattr(store, "_write_meta", disk_full)
    store.update_clip("x.mp4", "failed", "disk full")
    assert store.get("x")["clip_status"] == "failed"
    monkeypatch.setattr(store, "_write_meta", write)
    store.retry_unsaved(force=True)
    assert EventStore(tmp_path).get("x")["clip_status"] == "failed"


def test_not_a_number_never_reaches_the_log(tmp_path):
    store = EventStore(tmp_path)
    store.emit("a", "overflow", T0, {"ratio": NAN}, event_id="good")
    line = store.path.read_text("utf-8")
    assert json.loads(line)["result"] == {"ratio": None}
    with store.path.open("a", encoding="utf-8") as f:
        f.write(line.replace("good", "bad").replace("null}", "NaN}", 1))
    assert [ev["event_id"] for ev in store.history()["items"]] == ["good"]


# --- API ------------------------------------------------------------------------------------------------------
def replies(store, path, headers=()):
    """Status codes sent for one request, through the real handler, without a socket."""
    with make_server("127.0.0.1", 0, {}, store) as server:
        h = object.__new__(server.RequestHandlerClass)
    h.path, h.headers, codes = path, dict(headers), []

    def send(code, *args, **kwargs):
        h._replying = True
        codes.append(code)
    h._send = send
    h.do_GET()
    return codes


def test_api_faults_have_a_status_code(tmp_path, monkeypatch):
    store = EventStore(tmp_path)
    ev = store.emit("a", "overflow", T0, {}, frame=image())
    assert replies(store, "/" + ev["evidence_path"]) == [200]
    assert replies(store, "/" + ev["evidence_path"], {"Range": ""}) == [416]

    def internal(limit):
        raise ConnectionError("not the client")
    monkeypatch.setattr(store, "recent", internal)
    assert replies(store, "/events") == [500]


# --- configuration --------------------------------------------------------------------------------------------
BAD = [
    ("stream", {"reconnect_initial_s": "1"}), ("stream", {"stale_after_s": NAN}), ("events", {"clip_post_s": NAN}),
    ("events", {"clip_pre_s": -1}),
    ("overflow", {"confirm_frames": 0}), ("overflow", {"confirm_frames": NAN}), ("overflow", {"diff_thresh": -1}),
    ("overflow", {"learn_frames": NAN}), ("overflow", {"cooldown_s": NAN}), ("overflow", {"enabled": "false"}),
    ("water_colour", {"smooth_tau_s": NAN}), ("foam_coverage", {"smooth_tau_s": NAN}),
    ("zone", {"min_dwell_s": NAN}), ("zone", {"lost_timeout_s": -1}), ("zone", {"classes": "person"}),
    ("source", {"id": 42}), ("source", {"id": False}), ("source", {"id": " "}),
    ("source", {"zones": [{"id": "z", "polygon": FULL}] * 2}),
]


@pytest.mark.parametrize("block,option", BAD)
def test_unusable_option_stops_the_service_at_start(tmp_path, block, option):
    roi = {"overflow": {"roi": FULL}, "water_colour": {"polygon": FULL}, "foam_coverage": {}}
    source = {"id": "a", "uri": "x.mp4", "zones": [{"id": "z", "polygon": FULL}], "analyzers": roi}
    cfg = {"model": {"enabled": False}, "events": {"dir": str(tmp_path)}, "stream": {}, "sources": [source]}
    run.build(cfg)                      # the same configuration without the bad option is accepted
    target = {"zone": source["zones"][0], "source": source, **roi}.get(block)
    (cfg[block] if target is None else target).update(option)
    with pytest.raises(ValueError):
        run.build(cfg)


def test_misspelt_key_is_reported(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    run.build({"model": {"enabled": False}, "events": {"dir": str(tmp_path), "retenton_days": 1},
               "sources": [{"id": "a", "uri": "x.mp4", "analysers": {},
                            "zones": [{"id": "z", "polygon": FULL, "min_dwel_s": 1}]}]})
    text = caplog.text
    assert all(key in text for key in ("events.retenton_days", "source a.analysers", "zone z.min_dwel_s"))
    assert text.count("unknown key") == 3


def test_water_colour_and_tanks_still_accept_valid_options():
    WaterColour(FULL, confirm_s=None, smooth_tau_s=0)
    assert len(build_analyzers({"overflow": {"roi": FULL, "enabled": False}})) == 0


# --- exact limits that no test held ---------------------------------------------------------------------------
def test_camera_is_healthy_up_to_the_limit(monkeypatch):
    source = StreamSource("camera", "rtsp://x", stale_after_s=3)
    source.state, source._last_frame_mono = State.RUNNING, 10.0
    for now, healthy in ((13.0, True), (13.001, False)):
        monkeypatch.setattr(stream, "time", SimpleNamespace(monotonic=lambda now=now: now))
        assert source.health()["healthy"] is healthy


def test_repeated_fault_does_not_spin(tmp_path, monkeypatch):
    p = pipeline(tmp_path, [0])
    pauses = []

    def broken():
        raise RuntimeError("always")

    def pause(seconds):
        pauses.append(seconds)
        if len(pauses) == 3:
            p._stop.set()
    monkeypatch.setattr(p, "_step", broken)
    monkeypatch.setattr(p._stop, "wait", pause)
    p._run()
    assert len(pauses) == 3 and min(pauses) >= 0.05
