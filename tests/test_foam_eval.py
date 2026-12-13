import csv
import json
import sys
from argparse import Namespace

import numpy as np
import pytest

from scripts import eval_testset, foam_eval


@pytest.mark.parametrize("listing,files", [
    ("missing.jpg\n", ["other.jpg"]),
    ("a.jpg\na.jpg\n", ["a.jpg"]),
    ("a.jpg\n", ["one/a.jpg", "two/a.jpg"]),
    ("\n", ["a.jpg"]),
    ("sub/a.jpg\n", ["sub/a.jpg"]),
])
def test_only_rejects_invalid_selection_before_reading(tmp_path, monkeypatch, listing, files):
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    only = tmp_path / "only.txt"
    only.write_text(listing, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["foam_eval", str(tmp_path), "--only", str(only)])
    monkeypatch.setattr(foam_eval.np, "fromfile", lambda *a, **kw: pytest.fail("image read before validation"))
    with pytest.raises(SystemExit):
        foam_eval.main()


@pytest.mark.parametrize("flag,expected", [(None, None), ("--surface-refine", True), ("--no-surface-refine", False)])
def test_summary_only_filters_and_writes_both_errors(tmp_path, monkeypatch, capsys, flag, expected):
    (tmp_path / "a.jpg").touch()
    (tmp_path / "b.jpg").touch()
    only = tmp_path / "only.txt"
    only.write_text("a.jpg\n", encoding="utf-8")
    rois = tmp_path / "rois.json"
    rois.write_text(json.dumps({"a.jpg": {"ref_pct": 10, "ref_claude": 25}}), encoding="utf-8")
    out = tmp_path / "sheet.jpg"
    args = ["foam_eval", str(tmp_path), "--only", str(only), "--summary-only", "--rois", str(rois), "--out", str(out)]
    if flag:
        args.append(flag)
    monkeypatch.setattr(sys, "argv", args)
    reads = []
    monkeypatch.setattr(foam_eval.np, "fromfile", lambda path, *a: reads.append(path) or np.array([1], dtype=np.uint8))
    monkeypatch.setattr(foam_eval.cv2, "imdecode", lambda *a: np.zeros((2, 2, 3), dtype=np.uint8))

    class FakeCoverage:
        def __init__(self, **kwargs):
            assert kwargs.get("surface_refine") is expected
            assert ("surface_refine" in kwargs) == (expected is not None)

        def coverage(self, img):
            return 20.0

        def surface(self, img):
            pytest.fail("summary mode should not create a montage")

    monkeypatch.setattr(foam_eval, "FoamCoverage", FakeCoverage)
    foam_eval.main()
    assert reads == [str(tmp_path / "a.jpg")]
    assert not out.exists()
    with out.with_suffix(".csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["image"] == "a.jpg"
    assert rows[0]["error"] == "10.0"
    assert rows[0]["error_claude"] == "-5.0"
    output = capsys.readouterr().out
    assert "ref_pct: MAE 10.0  bias +10.0" in output
    assert "ref_claude: MAE 5.0  bias -5.0" in output
    assert "a.jpg" not in output


@pytest.mark.parametrize("override", [None, True, False])
def test_testset_override_reaches_pipeline_without_mutating_clip(tmp_path, monkeypatch, override):
    clip = {"id": "fake", "uri": "unused", "analyzers": {"foam_coverage": {"smooth_tau_s": 9}}}
    args = Namespace(smooth_tau=2.0, model=None, analyze_fps=None, detect_fps=None, warmup=0)
    if override is not None:
        args.surface_refine = override
    captured = []
    monkeypatch.setattr(eval_testset, "build_analyzers", lambda cfg: captured.append(cfg) or [])
    monkeypatch.setattr(eval_testset, "build_stabilizer", lambda cfg: None)
    monkeypatch.setattr(eval_testset, "EventStore", lambda path: None)

    class FakePipeline:
        def __init__(self, source, tracker, rules, store, analyzers, **kwargs):
            self.analyzers = analyzers
            self.frames_processed = self.frames_analysed = 0
            self._analyzer_ms = {}

        def run_until_end(self):
            pass

    monkeypatch.setattr(eval_testset, "EvalPipeline", FakePipeline)
    eval_testset.evaluate(clip, args, tmp_path)
    assert captured[0]["foam_coverage"]["smooth_tau_s"] == 2.0
    assert captured[0]["foam_coverage"].get("surface_refine") is override
    assert ("surface_refine" in captured[0]["foam_coverage"]) == (override is not None)
    assert clip["analyzers"]["foam_coverage"] == {"smooth_tau_s": 9}


@pytest.mark.parametrize("flag,expected", [(None, None), ("--surface-refine", True), ("--no-surface-refine", False)])
def test_testset_summary_records_smooth_override(tmp_path, monkeypatch, flag, expected):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("frozen: test\ntest: []\n", encoding="utf-8")
    args = ["eval_testset", "--manifest", str(manifest), "--out", str(tmp_path), "--smooth-tau", "4"]
    if flag:
        args.append(flag)
    monkeypatch.setattr(sys, "argv", args)
    eval_testset.main()
    summary = json.loads((tmp_path / "ket_qua.json").read_text(encoding="utf-8"))
    assert summary["smooth_tau_s"] == 4.0
    assert summary["surface_refine"] is expected
    assert "smooth_tau_s: 4.0" in (tmp_path / "ket_qua.md").read_text(encoding="utf-8")


def test_testset_run_counts_object_events(tmp_path, monkeypatch):
    """With --model the zone rule raises events through EvalPipeline: the count and the frame times must come out."""
    from aiot.stream import FramePacket, State
    from aiot.vision import Track

    class Source:
        def __init__(self, source_id, path):
            self.source_id, self.state, self.fps, self.i = source_id, State.CONNECTING, 10.0, 0

        def start(self):
            self.state = State.RUNNING

        def read(self, timeout=0.5):
            if self.i >= 30:
                self.state = State.ENDED
                return None
            self.i += 1
            n = self.i - 1
            return FramePacket(self.source_id, n, n / self.fps, 0.0, np.zeros((60, 80, 3), np.uint8))

        def health(self):
            return {"source_id": self.source_id, "state": self.state, "healthy": True, "fps": None,
                    "frames_received": self.i, "frames_dropped": 0, "reconnects": 0, "last_frame_age_s": 0.0,
                    "last_error": None}

    class Detector:
        def update(self, frame):
            return [Track(7, "bottle", 0.9, (20, 20, 40, 40))]

    monkeypatch.setattr(eval_testset, "ClipSource", Source)
    monkeypatch.setattr(eval_testset, "build_tracker", lambda args: Detector())
    clip = {"id": "fake", "uri": "unused", "analyzers": {}, "labels": {"foreign_objects": 1},
            "zones": [{"id": "z", "event_type": "foreign_object", "polygon": [[0, 0], [80, 0], [80, 60], [0, 60]]}]}
    args = Namespace(smooth_tau=None, model="x", analyze_fps=None, detect_fps=None, warmup=0, export_frames=False)
    assert eval_testset.evaluate(clip, args, tmp_path)["foreign_object"] == {"events": 1, "expected": 1, "at_s": [1.0]}
