"""One camera, several tanks: per-tank analyzers, measurements and events carry the tank id."""
from types import SimpleNamespace

import numpy as np
import pytest

from aiot.analyzers import build_analyzers
from aiot.async_tracker import NullTracker
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.vision import Track

H, W = 120, 160
LEFT = [[0, 0], [79, 0], [79, 59], [0, 59]]          # tank A surface (top-left)
RIGHT = [[80, 0], [159, 0], [159, 59], [80, 59]]      # tank B surface (top-right)
FLOOR_A = [[0, 60], [79, 60], [79, 119], [0, 119]]    # overflow check zone under tank A
FLOOR_B = [[80, 60], [159, 60], [159, 119], [80, 119]]
WATER, FOAM, SPILL = (40, 35, 30), (240, 240, 240), (200, 200, 200)

TANKS = [
    {"id": "tank_a", "name": "Aeration A", "analyzers": {
        "foam_coverage": {"roi": LEFT, "kernel_px": 1, "smooth_alpha": 1.0},
        "overflow": {"roi": FLOOR_A, "zone_id": "floor_a", "learn_frames": 1, "confirm_frames": 1}}},
    {"id": "tank_b", "analyzers": {
        "foam_coverage": {"roi": RIGHT, "kernel_px": 1, "smooth_alpha": 1.0},
        "overflow": {"roi": FLOOR_B, "zone_id": "floor_b", "learn_frames": 1, "confirm_frames": 1}}},
]


def scene(foam_a=False, foam_b=False, spill_b=False):
    f = np.zeros((H, W, 3), np.uint8)
    f[:] = WATER
    if foam_a:
        f[:60, :80] = FOAM
    if foam_b:
        f[:60, 80:] = FOAM
    if spill_b:
        f[60:, 80:] = SPILL
    return f


def pipeline(analyzers):
    return SourcePipeline(SimpleNamespace(source_id="cam"), NullTracker(), [], store=None, analyzers=analyzers)


def test_build_tanks_tags_analyzers_and_keeps_plain_analyzers():
    a = build_analyzers({"foam_coverage": {"kernel_px": 1}}, TANKS)
    assert [(x.tank_id, x.name) for x in a] == [(None, "foam_coverage"), ("tank_a", "foam_coverage"),
                                                ("tank_a", "overflow"), ("tank_b", "foam_coverage"),
                                                ("tank_b", "overflow")]
    assert [x.key for x in a][:2] == ["foam_coverage", "tank_a.foam_coverage"]
    assert a[1].tank_name == "Aeration A" and a[3].tank_name is None
    assert [x.name for x in build_analyzers({"foam_coverage": {}})] == ["foam_coverage"]   # old config unchanged


@pytest.mark.parametrize("tanks, match", [
    ({"id": "a"}, "list"),
    ([{"analyzers": {}}], "id"),
    ([{"id": "  "}], "id"),
    ([{"id": "a"}, {"id": "a"}], "duplicate"),
    ([{"id": "a", "analyzers": {"bubbles": {}}}], "tank 'a': unknown analyzer"),
    ([{"id": "a", "analyzers": ["foam_coverage"]}], "mapping"),
])
def test_bad_tank_config_is_rejected(tanks, match):
    with pytest.raises(ValueError, match=match):
        build_analyzers(None, tanks)


def test_each_tank_reports_its_own_foam_and_overflow():
    p = pipeline(build_analyzers(None, TANKS))
    p._run_analyzers(scene(), 0.0)                                    # overflow learns the empty floors
    meas, events, _ = p._run_analyzers(scene(foam_a=True, spill_b=True), 1.0)
    tanks = meas["tanks"]
    assert [t["tank_id"] for t in tanks] == ["tank_a", "tank_b"]      # config order
    assert [t["name"] for t in tanks] == ["Aeration A", "tank_b"]     # name falls back to the id
    assert tanks[0]["foam_coverage"]["foam_coverage_pct"] == pytest.approx(100, abs=1)
    assert tanks[1]["foam_coverage"]["foam_coverage_pct"] == pytest.approx(0, abs=1)
    assert tanks[0]["overflow"]["active"] is False and tanks[1]["overflow"]["active"] is True
    assert "foam_coverage" not in meas                                # no plain (tank-less) analyzer
    assert [(e, d["tank_id"], d["zone_id"]) for e, d in events] == [("overflow", "tank_b", "floor_b")]
    assert set(p._analyzer_ms) == {"tank_a.foam_coverage", "tank_a.overflow",
                                   "tank_b.foam_coverage", "tank_b.overflow"}


def test_failing_tank_analyzer_is_reported_inside_its_tank():
    a = build_analyzers(None, [{"id": "t", "analyzers": {"foam_coverage": {"roi": LEFT, "kernel_px": 1}}}])

    def boom(f, t):
        raise RuntimeError("bad roi")
    a[0].process = boom
    p = pipeline(a)
    meas, _, _ = p._run_analyzers(scene(), 0.0)
    assert meas["tanks"][0]["foam_coverage"]["status"] == "error"
    assert p.analyzer_errors["t.foam_coverage"] == 1


def test_zone_foam_mask_covers_every_tank():
    p = pipeline(build_analyzers(None, TANKS))
    f = scene(foam_a=True, foam_b=True)
    p._run_analyzers(f, 0.0)
    mask = p._foam_mask(f)
    assert mask is not None and mask[:60].astype(bool).mean() > 0.95 and not mask[60:].any()


def test_zone_tank_id_is_in_the_foreign_object_event():
    rule = ZoneIntrusionRule("surface_b", RIGHT, min_dwell_s=0.0, event_type="foreign_object", tank_id="tank_b")
    ev = rule.update([Track(3, "bottle", 0.8, (100, 10, 110, 20))], 0.0)
    assert ev and ev[0]["tank_id"] == "tank_b"
    plain = ZoneIntrusionRule("surface", RIGHT, min_dwell_s=0.0, event_type="foreign_object")
    assert "tank_id" not in plain.update([Track(3, "bottle", 0.8, (100, 10, 110, 20))], 0.0)[0]


# --- several overflow zones for one tank -------------------------------------------------------------------------
TWO_ZONES = [{"id": "tank_b", "analyzers": {
    "foam_coverage": {"roi": RIGHT, "kernel_px": 1, "smooth_alpha": 1.0},
    "overflow": [
        {"zone_id": "floor_left", "roi": FLOOR_A, "learn_frames": 1, "confirm_frames": 1},
        {"zone_id": "floor_right", "roi": FLOOR_B, "learn_frames": 1, "confirm_frames": 1}]}}]


def test_overflow_list_gives_one_entry_and_event_per_zone():
    a = build_analyzers(None, TWO_ZONES)
    assert [x.key for x in a] == ["tank_b.foam_coverage", "tank_b.overflow.floor_left", "tank_b.overflow.floor_right"]
    p = pipeline(a)
    p._run_analyzers(scene(), 0.0)
    meas, events, _ = p._run_analyzers(scene(spill_b=True), 1.0)
    zones = meas["tanks"][0]["overflow"]
    assert [(z["zone_id"], z["active"]) for z in zones] == [("floor_left", False), ("floor_right", True)]
    assert [(e, d["tank_id"], d["zone_id"]) for e, d in events] == [("overflow", "tank_b", "floor_right")]


def test_overflow_list_works_without_tanks_and_single_zone_stays_an_object():
    p = pipeline(build_analyzers({"overflow": TWO_ZONES[0]["analyzers"]["overflow"]}))
    meas, _, _ = p._run_analyzers(scene(), 0.0)
    assert [z["zone_id"] for z in meas["overflow"]] == ["floor_left", "floor_right"]
    single = pipeline(build_analyzers(None, TANKS))
    meas, _, _ = single._run_analyzers(scene(), 0.0)
    assert isinstance(meas["tanks"][1]["overflow"], dict)


@pytest.mark.parametrize("overflow, match", [
    ([{"roi": FLOOR_A}], "zone_id"),
    ([{"zone_id": "z", "roi": FLOOR_A}, {"zone_id": "z", "roi": FLOOR_B}], "duplicate"),
])
def test_bad_overflow_list_is_rejected(overflow, match):
    with pytest.raises(ValueError, match=match):
        build_analyzers({"overflow": overflow})


def test_only_overflow_may_be_a_list():
    with pytest.raises(ValueError, match="may be a list"):
        build_analyzers({"foam_coverage": [{"roi": LEFT}]})


def test_failing_zone_reports_error_in_its_list_entry():
    a = build_analyzers({"overflow": TWO_ZONES[0]["analyzers"]["overflow"]})

    def boom(f, t):
        raise RuntimeError("bad roi")
    a[0].process = boom
    p = pipeline(a)
    meas, _, _ = p._run_analyzers(scene(), 0.0)
    assert meas["overflow"][0] == {"zone_id": "floor_left", "status": "error", "error": "bad roi",
                                   "updated_at": meas["overflow"][0]["updated_at"]}
    assert meas["overflow"][1]["zone_id"] == "floor_right"
    assert p.analyzer_errors["overflow.floor_left"] == 1
