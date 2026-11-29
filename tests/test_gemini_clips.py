"""Regression on the recorded test clips in data/gemini/ with the regions of config.demo.gemini.yaml
(no YOLO). About 1 minute, so opt-in: AIOT_CLIP_TESTS=1 pytest tests/test_gemini_clips.py
Expected values: data/gemini/README.md."""
import os
from pathlib import Path

import cv2
import pytest
import yaml

from aiot.analyzers import build_analyzers
from aiot.stabilize import build_stabilizer

pytestmark = pytest.mark.skipif(os.environ.get("AIOT_CLIP_TESTS") != "1",
                                reason="slow clip regression; set AIOT_CLIP_TESTS=1")
ROOT = Path(__file__).resolve().parents[1]
CFG = {s["id"]: s for s in yaml.safe_load((ROOT / "config.demo.gemini.yaml").read_text(encoding="utf-8"))["sources"]}


def run_clip(source_id):
    s = CFG[source_id]
    path = ROOT / s["uri"]
    if not path.is_file():
        pytest.skip(f"{path} missing")
    st = build_stabilizer(s.get("stabilize"))
    an = {a.name: a for a in build_analyzers(s["analyzers"])}
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    foam, events, i = {}, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = i / fps
        g = st.apply(f)
        foam[round(t, 1)] = an["foam_coverage"].process(g, t).measurement.get("foam_coverage_pct")
        events += [t for _ in an["overflow"].process(g, t).events]
        i += 1
    return foam, events, st


@pytest.mark.parametrize("source_id, clean_t, foam_t, foam_lo, foam_hi, ev_lo, ev_hi", [
    # clean water at 0.7 s, brown foam over most of the surface at the end, foam climbs the wall at ~4 s
    ("gemini1_bot_nau", 0.7, 9.9, 55, 65, 3.5, 4.5),
    # foam from the start (colour method), water reaches the floor zone at ~4.2-4.5 s
    ("gemini3_tran_be", None, 5.4, 50, 62, 4.3, 5.2),
])
def test_clip_foam_and_overflow(source_id, clean_t, foam_t, foam_lo, foam_hi, ev_lo, ev_hi):
    foam, events, st = run_clip(source_id)
    if clean_t is not None:
        assert foam[clean_t] < 2                  # no false foam on clean water (colour presets: 36 %)
    assert foam_lo <= foam[foam_t] <= foam_hi
    assert len(events) == 1 and ev_lo <= events[0] <= ev_hi
    assert st.lost == 0


def test_clip_turbid_water_not_counted_and_no_overflow():
    foam, events, _ = run_clip("gemini2_be_suc_khi")
    assert foam[0.7] < 2 and foam[5.4] < 20      # old thresholds read 27 % at 5.4 s, 86 % at the end
    assert foam[9.9] < 75
    assert events == []
