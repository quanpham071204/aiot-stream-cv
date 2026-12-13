"""Regression tests for the fifth CV review (2026-12-13). Simulated cameras, clocks and disk faults only."""
import json
import os
import urllib.request
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from test_cv_review4 import FULL, NAN, T0, Cap, Gate, clock, disk_full, image, pipeline, simulated_source, wait_for

import run
from aiot import events
from aiot.analyzers.overflow import Overflow
from aiot.api import make_server, serve_in_background
from aiot.async_tracker import AsyncTracker, NullTracker
from aiot.events import EventStore
from aiot.evidence import ClipRecorder
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.stream import State, StreamSource
from aiot.vision import Track

__all__ = ["clock"]      # fixture
INF = float("inf")


def spill(**kwargs):
    return Overflow(FULL, learn_frames=1, **kwargs)


# --- clock ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("minutes", [-59, 59])
def test_correcting_the_clock_changes_no_evidence_age(tmp_path, clock, monkeypatch, minutes):
    monkeypatch.setattr(events, "time", SimpleNamespace(
        time=lambda: T0 + clock.t + clock.step, monotonic=lambda: clock.t,
        strftime=events.time.strftime, localtime=events.time.localtime))
    store = EventStore(tmp_path, retention_days=30 / 1440)
    for name in ("a", "b"):
        ev = store.emit("a", "overflow", T0, {}, frame=image(), event_id=name)
        os.utime(tmp_path / ev["evidence_path"], (T0 + clock.t, T0 + clock.t))
        clock.t += 1000
    clock.step = minutes * 60
    assert store.cleanup() == 1                  # 2000 s old; the other one is 1000 s old
    assert store.get("a")["image_status"] == "expired" and store.get("b")["image_status"] == "ready"


def test_size_budget_removes_the_oldest_after_a_clock_correction(tmp_path):
    store = EventStore(tmp_path, max_evidence_mb=1)
    for i, name in enumerate(("first", "second")):
        ev = store.emit("a", "overflow", T0, {}, frame=image(), event_id=name)
        os.utime(tmp_path / ev["evidence_path"], (T0 - i * 3600, T0 - i * 3600))     # clock set back in between
        store._written[f"{name}.jpg"] = T0 + i
    store.max_evidence_bytes = (tmp_path / ev["evidence_path"]).stat().st_size
    assert store.cleanup() == 1 and store.get("second")["image_status"] == "ready"


@pytest.mark.parametrize("moment", ["clip", "picture"])
def test_event_id_and_times_agree_when_the_clock_is_set_while_saving(tmp_path, clock, monkeypatch, moment):
    p = pipeline(tmp_path, [0, 255], clips=ClipRecorder(tmp_path / "evidence"), analyzers=[spill(confirm_frames=1)])
    owner, name = (p.clips, "start_clip") if moment == "clip" else (events, "_write_jpeg")
    original = getattr(owner, name)

    def set_clock(*args):
        clock.step = 3600
        return original(*args)
    monkeypatch.setattr(owner, name, set_clock)
    p._run()
    ev = p.store.history(event_type="overflow")["items"][0]
    assert ev["event_id"].split("-")[1] == datetime.fromisoformat(ev["occurred_at"]).strftime("%Y%m%dT%H%M%S")


def test_video_goes_on_at_its_pace_after_the_computer_slept(clock, monkeypatch):
    cap = Cap([image()] * 8, on_read=lambda i: setattr(clock, "t", clock.t + 3600 * (i == 3)))
    source = simulated_source(clock, monkeypatch, [cap])
    source._run()
    times = np.array([source.read(0).measured_at for _ in range(8)]) - T0
    assert np.diff(times[3:]).tolist() == [0.5] * 4


def test_video_catches_up_after_a_short_delay(clock, monkeypatch):
    cap = Cap([image()] * 8, on_read=lambda i: setattr(clock, "t", clock.t + 1.2 * (i == 3)))
    source = simulated_source(clock, monkeypatch, [cap])
    source._run()
    assert source.last_frame_at == T0 + 3.5


# --- pipeline -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("values", [[255, 255, 255, 255], [255, 255, 255, 0]])
def test_one_hidden_frame_breaks_the_confirmation(timed, values):
    overflow = spill(confirm_frames=99, confirm_s=0.75) if timed else spill(confirm_frames=3)
    overflow.process(image(), 0)
    fired = [bool(overflow.process(image(255), t).events) for t in (0.5, 1.0)]
    if timed:
        assert fired == [False, False]
    overflow.valid_mask = np.zeros((64, 64), bool)
    with pytest.raises(ValueError):
        overflow.process(image(255), 1.5)
    overflow.valid_mask = None
    fired += [bool(overflow.process(image(v), 2 + i / 2).events) for i, v in enumerate(values)]
    assert fired.index(True) == 4 and sum(fired) == 1            # three new frames: 2.0, 2.5 and 3.0 s


@pytest.mark.parametrize("fault", ["encoder", "drawing"])
def test_clip_is_closed_while_frames_cannot_be_stored(tmp_path, monkeypatch, fault):
    p = pipeline(tmp_path, [0, 255] + [255] * 8, step=0.5, clips=ClipRecorder(tmp_path / "evidence", post_s=1),
                 analyzers=[spill(confirm_frames=1)])
    closed = []
    p.clips._write_async = lambda clip: closed.append(p.frames_processed)
    p._step()
    p._step()
    if fault == "encoder":
        monkeypatch.setattr("aiot.evidence.cv2.imencode", disk_full)
    else:
        monkeypatch.setattr(p, "_annotate", lambda *args: None)
    for _ in range(4):
        p._step()
    assert closed == [3]                         # event at 0.5 s, closed by the frame at 1.5 s


def test_detection_from_before_a_resolution_change(tmp_path):
    """Both frames may carry the same time: the Windows clock advances in steps of 15 ms."""
    gate = Gate([Track(7, "can", 0.9, (30, 30, 60, 60))])
    gate.go.set()
    tracker = AsyncTracker(gate)
    source = StreamSource("camera", "unused")
    source._push(image(0, 64), T0)
    source._push(image(0, 32), T0)
    p = SourcePipeline(source, tracker, [ZoneIntrusionRule("z", FULL, min_dwell_s=0)], EventStore(tmp_path),
                       detect_fps=0.1, analyze_warmup_frames=0)
    try:
        p._step()
        assert wait_for(lambda: tracker.runs == 1)
        p._step()
    finally:
        tracker.stop()
    ev = p.store.recent(1)[0]
    assert ev["event_type"] == "zone_intrusion" and ev["evidence_path"] is None
    assert p.latest_observation["status"] == "waiting" and "tracks" not in p.latest_observation


def test_expired_detection_is_waiting_not_an_empty_tank(tmp_path):
    gate = Gate()
    gate.go.set()
    tracker = AsyncTracker(gate)
    try:
        p = pipeline(tmp_path, [0, 0, 0], tracker)
        p._step()
        assert wait_for(lambda: tracker.runs == 1)
        gate.go.clear()
        p._step()
        assert p.latest_observation["status"] == "ok" and p.latest_observation["counts"] == {}
        tracker.expire_s = -1
        p._step()
        assert p.latest_observation["status"] == "waiting" and "counts" not in p.latest_observation
    finally:
        gate.go.set()
        tracker.stop()


def test_failed_frame_keeps_the_measurements_already_made(tmp_path, monkeypatch):
    p = pipeline(tmp_path, [0, 0], analyzers=[spill()])

    def no_memory(annotated, pkt):
        raise MemoryError("no memory")
    monkeypatch.setattr(p, "_frame_done", no_memory)
    p._run()
    seen = p.latest_observation
    assert (seen["status"], p.frame_errors) == ("error", 2) and "overflow" in seen["analyzers"]


# --- storage and API ------------------------------------------------------------------------------------------
def test_failed_clip_state_is_the_last_to_be_given_up(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(EventStore, "MAX_UNSAVED", 2)
    store = EventStore(tmp_path)
    store.emit("a", "overflow", T0, {}, event_id="x", clip_name="x.mp4")
    with monkeypatch.context() as m:
        m.setattr(store, "_write_meta", disk_full)
        store.update_clip("x.mp4", "failed", "encoder")
        for i in range(3):
            store.emit("a", "overflow", T0 + i, {}, event_id=f"y{i}")
    store.retry_unsaved(force=True)
    assert EventStore(tmp_path).get("x")["clip_status"] == "failed"
    assert "state of y0 is lost" in caplog.text


def test_long_source_id_keeps_its_picture(tmp_path):
    store = EventStore(tmp_path)
    ev = store.emit("bể" * 150, "overflow", T0, {}, frame=image())
    assert store.get(ev["event_id"])["image_status"] == "ready" and ev["source_id"] == "bể" * 150


def test_event_written_twice_is_listed_once(tmp_path):
    store = EventStore(tmp_path)
    store.emit("a", "overflow", T0, {}, event_id="x")
    store.path.write_bytes(store.path.read_bytes() * 2)
    assert EventStore(tmp_path).history()["total"] == 1


def test_api_sends_valid_json_and_hides_unfinished_clips(tmp_path):
    store = EventStore(tmp_path)
    store.emit("a", "overflow", T0, {"ratio": 0.5}, event_id="x")
    line = store.path.read_text(encoding="utf-8")          # only this field: a time such as 10.500 holds "0.5" too
    assert line.count('"ratio": 0.5') == 1
    store.path.write_text(line.replace('"ratio": 0.5', '"ratio": 1e400'), encoding="utf-8")
    (tmp_path / "evidence" / "x.recording.mp4").write_bytes(b"half")
    (tmp_path / "evidence" / "x.mp4").write_bytes(b"whole")
    p = SimpleNamespace(latest_observation={"source_id": "a", "confidence": NAN})
    server = make_server("127.0.0.1", 0, {"a": p}, store)
    serve_in_background(server)

    def get(path):
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}{path}", timeout=5) as reply:
            return reply.read().decode("utf-8")

    def refuse(token):
        raise AssertionError(f"{token} is not valid JSON")
    try:
        assert json.loads(get("/events/export"), parse_constant=refuse)[0]["result"] == {"ratio": None}
        assert json.loads(get("/observations"), parse_constant=refuse)["a"]["confidence"] is None
        assert "Infinity" not in get("/events/export?format=csv") and get("/evidence/x.mp4") == "whole"
        with pytest.raises(urllib.error.HTTPError, match="404"):
            get("/evidence/x.recording.mp4")
    finally:
        server.shutdown()
        server.server_close()


# --- configuration --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("option,value", [
    ("buffer_size", INF), ("buffer_size", NAN), ("buffer_size", 2.5), ("analyze_fps", INF), ("analyze_fps", 0),
    ("detect_fps", INF), ("detect_fps", NAN), ("analyze_warmup_frames", INF), ("stale_after_s", 10**400)])
def test_unusable_stream_option_is_named(tmp_path, option, value):
    cfg = {"stream": {option: value}, "model": {"enabled": False}, "events": {"dir": str(tmp_path)},
           "sources": [{"id": "a", "uri": "x.mp4"}]}
    with pytest.raises(ValueError, match=option):
        run.build(cfg)


def test_misspelt_key_in_a_tank_is_reported(tmp_path, caplog):
    good = {"id": "t2", "name": "B", "analyzers": {"overflow": {"roi": FULL}}}
    pipelines, _ = run.build({"model": {"enabled": False}, "events": {"dir": str(tmp_path)}, "sources": [
        {"id": "a", "uri": "x.mp4", "tanks": [{"id": "t1", "analysers": {}}, good]}]})
    assert "tank t1.analysers is ignored" in caplog.text and "t2" not in caplog.text
    assert [(a.tank_id, a.name) for a in pipelines["a"].analyzers] == [("t2", "overflow")]


# --- shutting down --------------------------------------------------------------------------------------------
def test_shutdown_waits_for_the_encoder(tmp_path, monkeypatch):
    gate = Gate()
    clips = ClipRecorder(tmp_path, post_s=60)
    done = []
    monkeypatch.setattr(clips, "_write", lambda clip: (gate.go.wait(0.3), done.append(clip.path.name)))
    clips.start_clip("a", T0)
    clips.flush()
    assert done == ["a.mp4"]


def test_camera_opened_after_stop_is_released():
    released = []
    cap = Cap([image()])
    cap.release = lambda: released.append(True)
    source = StreamSource("camera", "x.mp4", open_fn=lambda _: (source._stop.set(), cap)[1])
    source._run()
    assert released == [True] and source.frames_received == 0 and source.state != State.RUNNING


def test_clock_step_does_not_change_the_latency(tmp_path, clock):
    p = pipeline(tmp_path, [0], NullTracker())
    clock.t, clock.step = 0.125, 3600
    p._step()
    assert p.latest_observation["latency_ms"] == 125
