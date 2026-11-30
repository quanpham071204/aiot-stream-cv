"""water_colour: named water colour, foam and glare left out, the same colour under another light."""
import numpy as np
import pytest

from aiot.analyzers import build_analyzers
from aiot.analyzers.foam import FoamCoverage
from aiot.analyzers.water_colour import WaterColour, classify, lab_of_bgr, linear_to_srgb, srgb_to_linear
from aiot.events import EventStore
from aiot.pipeline import SourcePipeline

H, W = 120, 160
WATER = [[0, 40], [160, 40], [160, 120], [0, 120]]
CARD = [10, 5, 50, 30]                      # grey card above the water
BROWN = (40, 75, 110)                       # BGR


def tank(water_bgr=BROWN, foam=False, glare=False):
    f = np.full((H, W, 3), 60, np.uint8)
    f[5:30, 10:50] = 119                    # 18 % grey card (L ~ 50)
    f[40:] = water_bgr
    if foam:
        f[40:120, 100:160] = 235            # white foam on the right
    if glare:
        f[40:60, 0:60] = 250                # sky glare
    return f


def relight(frame, gains):
    return np.round(linear_to_srgb(srgb_to_linear(frame.astype(np.float32)) * np.float32(gains))).astype(np.uint8)


def de(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


@pytest.mark.parametrize("bgr, name", [((20, 20, 22), "black"), ((90, 92, 90), "grey"), (BROWN, "brown"),
                                       ((60, 170, 200), "yellow"), ((60, 120, 50), "green"),
                                       ((140, 90, 50), "blue"), ((60, 60, 160), "red")])
def test_classify(bgr, name):
    assert classify(*lab_of_bgr(np.float32(bgr))) == name


def test_foam_and_glare_left_out():
    wc = WaterColour(WATER, smooth_tau_s=0, sample_step=1)
    clean = wc.measure(tank())["lab"]
    dirty = wc.measure(tank(foam=True, glare=True))["lab"]
    assert de(clean, dirty) < 1.0 and classify(*dirty) == "brown"
    assert not wc.last_water[40:60, 0:60].any()          # glare pixels not used


def test_foam_mask_from_the_foam_analyzer_wins_when_foam_covers_most_water():
    f = tank()
    f[40:120, 30:160] = 235                              # 80 % of the water is foam
    wc = WaterColour(WATER, smooth_tau_s=0, sample_step=1)
    assert classify(*wc.measure(f)["lab"]) != "brown"     # darkest 40 % now includes foam
    wc.foam_mask = np.zeros((H, W), bool)
    wc.foam_mask[40:120, 30:160] = True
    assert classify(*wc.measure(f)["lab"]) == "brown"


@pytest.mark.parametrize("gains", [(0.6, 1.0, 1.35), (1.35, 1.0, 0.75), (0.4, 0.4, 0.4), (1.5, 1.5, 1.5)])
def test_white_reference_cancels_a_change_of_light(gains):
    raw = WaterColour(WATER, smooth_tau_s=0, sample_step=1)
    bal = WaterColour(WATER, white_ref=CARD, smooth_tau_s=0, sample_step=1)
    f0, f1 = tank(), relight(tank(), gains)
    assert de(bal.measure(f0)["lab"], bal.measure(f1)["lab"]) < 1.5
    assert de(raw.measure(f0)["lab"], raw.measure(f1)["lab"]) > 5
    assert classify(*bal.measure(f1)["lab"]) == "brown"


def test_measurement_smoothing_and_change_event():
    wc = WaterColour(WATER, smooth_tau_s=0, sample_step=1, confirm_s=2.0, cooldown_s=60)
    m = wc.process(tank(), 0.0)
    assert m.measurement["colour"] == "brown" and m.measurement["colour_vi"] == "nâu" and not m.events
    assert m.measurement["hex"].startswith("#") and m.measurement["balanced"] is False
    black = tank(water_bgr=(15, 15, 18))
    assert not wc.process(black, 1.0).events               # not yet confirmed
    ev = wc.process(black, 3.5).events
    assert len(ev) == 1 and ev[0]["from"] == "brown" and ev[0]["to"] == "black"
    assert not wc.process(tank(), 4.0).events and not wc.process(tank(), 7.0).events   # cooldown
    smooth = WaterColour(WATER, smooth_tau_s=10, sample_step=1)
    smooth.process(tank(), 0.0)
    assert smooth.process(black, 1.0).measurement["colour"] == "brown"   # one dark second does not flip it


def test_no_water_and_bad_options():
    wc = WaterColour([[0, 0], [3, 0], [3, 3]], smooth_tau_s=0, sample_step=1)
    assert wc.process(tank(), 0.0).measurement["status"] == "no_water"
    for kw in ({"keep_darkest": 0}, {"drop_darkest": 0.5, "keep_darkest": 0.4}, {"smooth_tau_s": -1},
               {"ref_L": 0}, {"sample_step": 0}):
        with pytest.raises(ValueError):
            WaterColour(WATER, **kw)
    assert [a.name for a in build_analyzers({"water_colour": {"polygon": WATER}})] == ["water_colour"]


class _Src:
    source_id = "tank01"


def test_pipeline_hands_the_foam_mask_to_water_colour(tmp_path):
    foam = FoamCoverage(kernel_px=1)
    wc = WaterColour(WATER, smooth_tau_s=0, sample_step=1)
    p = SourcePipeline(_Src(), None, [], EventStore(str(tmp_path)), analyzers=[foam, wc])
    f = tank()
    f[40:120, 30:160] = 235
    meas, _, ok = p._run_analyzers(f, 0.0)
    assert wc.foam_mask is not None and wc.foam_mask[60, 100] and not wc.foam_mask[60, 10]
    assert meas["water_colour"]["colour"] == "brown" and len(ok) == 2


def test_sampling_every_4th_pixel_gives_the_same_colour():
    f = tank(foam=True, glare=True)
    full = WaterColour(WATER, smooth_tau_s=0, sample_step=1).measure(f)["lab"]
    fast = WaterColour(WATER, smooth_tau_s=0, sample_step=4, min_pixels=50).measure(f)["lab"]
    assert de(full, fast) < 1.0
