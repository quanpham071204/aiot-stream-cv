"""foreign_object zone option foam_max: low-confidence boxes that are mostly foam are not foreign objects
(aeration bursts and foam clumps the river-trained model calls floating_waste)."""
import json
import time

import numpy as np
import pytest

from aiot.analyzers.foam import FoamCoverage
from aiot.events import EventStore
from aiot.pipeline import SourcePipeline
from aiot.rules import ZoneIntrusionRule
from aiot.stream import StreamSource
from aiot.vision import Track

TANK = [[0, 0], [160, 0], [160, 120], [0, 120]]


def foam_left_half():
    m = np.zeros((120, 160), bool)
    m[:, :80] = True
    return m


def rule(**kw):
    return ZoneIntrusionRule("tank_surface", TANK, min_dwell_s=0.0, event_type="foreign_object", **kw)


def test_low_confidence_box_on_foam_is_dropped_confident_one_kept():
    r = rule(foam_max=0.4, foam_below_conf=0.5)
    on_foam_weak = Track(1, "floating_waste", 0.3, (10, 10, 60, 60))
    on_foam_strong = Track(2, "floating_waste", 0.8, (10, 10, 60, 60))
    off_foam_weak = Track(3, "floating_waste", 0.3, (100, 10, 150, 60))
    ev = r.update([on_foam_weak, on_foam_strong, off_foam_weak], 0.0, foam_mask=foam_left_half())
    assert sorted(e["track_id"] for e in ev) == [2, 3]
    assert r.foam_rejected_ids == {1} and r.inside_ids == {2, 3}


def test_only_the_inner_box_counts():
    """A small object in the middle of a foam patch: its own pixels are not foam, so it is kept."""
    m = foam_left_half()
    m[30:50, 30:50] = False                              # the object itself, inside the foam
    r = rule(foam_max=0.4)
    assert len(r.update([Track(1, "floating_waste", 0.3, (20, 20, 60, 60))], 0.0, foam_mask=m)) == 1


def test_filter_off_without_option_or_mask():
    box = [Track(1, "floating_waste", 0.3, (10, 10, 60, 60))]
    assert len(rule().update(box, 0.0, foam_mask=foam_left_half())) == 1      # option not set
    assert len(rule(foam_max=0.4).update(box, 0.0)) == 1                      # no foam analyzer
    for bad in ({"foam_max": 0}, {"foam_max": 1.5}, {"foam_below_conf": 2}):
        with pytest.raises(ValueError):
            rule(**bad)


def test_frame_mask_maps_foam_back_to_frame_pixels():
    f = np.zeros((120, 160, 3), np.uint8)
    f[:, :80] = 240
    fc = FoamCoverage(roi=[[0, 0], [159, 0], [159, 119], [0, 119]], kernel_px=1)
    assert fc.frame_mask(f.shape) is None
    fc.coverage(f)
    m = fc.frame_mask(f.shape)
    assert m.shape == (120, 160) and m[:, :75].all() and not m[:, 85:].any()


# --- through the pipeline: the foam analyzer of the same source feeds the zone -------------------------------
class Capture:
    def __init__(self, frames):
        self.left = frames

    def isOpened(self):  # noqa: N802 - mirrors cv2 API
        return True

    def read(self):
        if self.left <= 0:
            return False, None
        self.left -= 1
        f = np.full((120, 160, 3), 40, np.uint8)
        f[:, :80] = 240                                  # white foam on the left half
        return True, f

    def get(self, _prop):
        return 0

    def release(self):
        pass


class FoamBurstAndBottle:
    def update(self, frame):
        return [Track(1, "floating_waste", 0.3, (10, 10, 60, 60)),      # aeration burst on the foam
                Track(2, "floating_waste", 0.3, (100, 10, 150, 60))]    # object on clear water


def test_pipeline_feeds_the_foam_mask_to_the_zone(tmp_path):
    src = StreamSource("tank01", "rtsp://fake", buffer_size=100, reconnect_initial_s=0.01,
                       open_fn=lambda _uri: Capture(30))
    store = EventStore(str(tmp_path))
    p = SourcePipeline(src, FoamBurstAndBottle(), [rule(foam_max=0.4)], store,
                       analyzers=[FoamCoverage(kernel_px=1)]).start()
    try:
        end = time.time() + 3
        while time.time() < end and p.metrics()["frames_processed"] < 20:
            time.sleep(0.01)
    finally:
        p.stop()
    lines = store.path.read_text(encoding="utf-8").splitlines() if store.path.exists() else []
    evs = [json.loads(x) for x in lines]
    assert [e["result"]["track_id"] for e in evs if e["event_type"] == "foreign_object"] == [2]
    assert p.latest_observation["foam_coverage"]["foam_coverage_pct"] == pytest.approx(50, abs=1)
