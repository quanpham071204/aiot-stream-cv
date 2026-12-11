"""The black border of a stabilised frame (camera moved, warp shifts the picture) is not water:
Stabilizer.valid_mask marks it, and foam_coverage / water_colour leave it out (synthetic frames)."""
import numpy as np

from aiot.analyzers.foam import FoamCoverage
from aiot.analyzers.water_colour import WaterColour
from aiot.pipeline import SourcePipeline
from aiot.stabilize import Stabilizer

H, W = 120, 160
BROWN = (40, 75, 110)                       # BGR water
FULL = [[0, 0], [W, 0], [W, H], [0, H]]
BORDER = 40                                 # left columns that are black after the warp


def shifted_stabilizer(dx=BORDER):
    """A stabiliser whose last transform is a pure shift: first-frame point x -> x - dx in the current frame,
    so warping back moves the picture right and leaves a black band of ``dx`` columns on the left."""
    s = Stabilizer()
    s._shape = (H, W)
    s.h = np.array([[1, 0, -dx], [0, 1, 0], [0, 0, 1]], float)
    return s


def bordered(img):
    f = img.copy()
    f[:, :BORDER] = 0
    return f


def valid():
    v = np.ones((H, W), bool)
    v[:, :BORDER] = False
    return v


def test_valid_mask_marks_the_border():
    m = shifted_stabilizer().valid_mask((H, W, 3))
    assert m.shape == (H, W)
    assert not m[:, :BORDER].any()          # black band
    assert m[:, BORDER + 3:].all()          # picture (2 px eroded at the seam)


def test_valid_mask_none_without_warp():
    s = Stabilizer()
    s._shape = (H, W)
    assert s.valid_mask((H, W, 3)) is None                       # identity: frame returned unchanged
    assert shifted_stabilizer().valid_mask((60, 80, 3)) is None  # other resolution: not this transform


def brown_water():
    """Brown water whose brightness varies across the frame (real water is never one flat colour)."""
    shade = np.linspace(0.8, 1.2, W, dtype=np.float32)[None, :, None]
    return np.clip(np.float32(BROWN) * shade, 0, 255).astype(np.uint8).repeat(H, axis=0)


def test_water_colour_ignores_border():
    water = brown_water()
    frame = bordered(water)
    clean = WaterColour(polygon=FULL, smooth_tau_s=0, sample_step=1).process(water[:, BORDER:], 0).measurement
    wc = WaterColour(polygon=FULL, smooth_tau_s=0, sample_step=1)
    without = wc.process(frame, 0).measurement
    wc = WaterColour(polygon=FULL, smooth_tau_s=0, sample_step=1)
    wc.valid_mask = valid()
    with_mask = wc.process(frame, 0).measurement
    assert without["lab"][0] < clean["lab"][0] - 10   # the bug: border pulls the colour dark
    assert abs(with_mask["lab"][0] - clean["lab"][0]) < 1
    assert with_mask["colour"] == clean["colour"] == "brown"


def test_foam_colour_method_ignores_border():
    img = np.full((H, W, 3), (40, 50, 60), np.uint8)           # dark water
    img[:, 100:] = 240                                         # white foam on the right 60 columns
    fc = FoamCoverage(colors=["white"], surface_refine=False)
    fc.valid_mask = valid()
    pct = fc.coverage(bordered(img))
    assert abs(pct - 60 / (W - BORDER) * 100) < 3              # share of the seen part, not of the whole frame


def test_foam_reference_border_during_calibration_is_not_foam():
    water = np.full((H, W, 3), (60, 70, 80), np.uint8)
    fc = FoamCoverage(method="reference", calibrate_frames=3, surface_refine=False)
    for i in range(3):                                         # camera moved before start-up: border all along
        fc.valid_mask = valid()
        fc.process(bordered(water), i * 0.5)
    assert fc._ref_known is not None and not fc._ref_known[:, :BORDER - 2].any()
    fc.valid_mask = None                                       # camera back: the band shows plain water again
    r = fc.process(water, 2.0).measurement
    assert r["raw_pct"] < 1                                    # no reference there: left out, not "brighter"


def test_foam_all_border_is_an_error_not_zero():
    fc = FoamCoverage(colors=["white"], surface_refine=False)
    fc.valid_mask = np.zeros((H, W), bool)
    try:
        fc.coverage(np.zeros((H, W, 3), np.uint8))
    except ValueError as e:
        assert "no measurable pixel" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_pipeline_hands_valid_mask_to_analyzers():
    wc = WaterColour(polygon=FULL, smooth_tau_s=0, sample_step=1)

    class _Src:
        source_id = "s"

    p = SourcePipeline(_Src(), tracker=None, rules=[], store=None, analyzers=[wc])
    frame = bordered(brown_water())
    meas, _, _ = p._run_analyzers(frame, 0.0, valid=valid())
    assert wc.valid_mask is not None and not wc.valid_mask[:, :BORDER].any()
    assert meas["water_colour"]["colour"] == "brown"
