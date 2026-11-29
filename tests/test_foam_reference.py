"""Foam ``method: reference`` (per-pixel clean-tank reference), water polygon / exclude boxes,
ROI corner order with an off-frame corner, and camera stabilisation (synthetic frames)."""
import cv2
import numpy as np
import pytest

from aiot.analyzers import build_analyzers
from aiot.analyzers.foam import FoamCoverage, _order_corners
from aiot.stabilize import Stabilizer, build_stabilizer

H, W = 120, 160


def hsv_frame(h, s, v, hh=H, ww=W):
    """Uniform frame from an HSV colour (OpenCV ranges)."""
    f = np.zeros((hh, ww, 3), np.uint8)
    f[:] = (h, s, v)
    return cv2.cvtColor(f, cv2.COLOR_HSV2BGR)


WATER = (100, 40, 90)          # dull blue-grey water
SKY = (105, 25, 175)           # bright sky reflection on the same water: matches the "grey"/"shadow" presets


def clean_tank():
    f = hsv_frame(*WATER)
    f[:, :60] = hsv_frame(*SKY, ww=60)       # left part reflects the sky
    return f


def calibrated(**kw):
    fc = FoamCoverage(method="reference", calibrate_frames=3, kernel_px=1, smooth_alpha=1.0, **kw)
    for i in range(3):
        m = fc.process(clean_tank(), i * 0.1).measurement
    return fc, m


def test_reference_reports_calibrating_then_clean_tank_is_zero():
    fc = FoamCoverage(method="reference", calibrate_frames=3)
    m = fc.process(clean_tank(), 0.0).measurement
    assert m["status"] == "calibrating" and m["frames_left"] == 2
    fc, m = calibrated()
    assert m["status"] == "ok" and m["calibrated"] and m["method"] == "reference"
    assert fc.process(clean_tank(), 1.0).measurement["foam_coverage_pct"] == 0


def test_sky_reflection_is_foam_for_colour_presets_but_not_for_reference():
    """The test clip's failure: 36 % on a clean tank with the colour presets (sky matched grey/shadow)."""
    colour = FoamCoverage(colors=["white", "brown", "grey", "shadow"], kernel_px=1)
    assert colour.coverage(clean_tank()) > 30
    fc, _ = calibrated()
    assert fc.coverage(clean_tank()) == 0


def test_reference_counts_foam_patch_by_area():
    fc, _ = calibrated()
    f = clean_tank()
    f[:, 80:120] = hsv_frame(0, 0, 230, ww=40)          # white foam on the water: 40 of 160 columns
    assert fc.coverage(f) == pytest.approx(25, abs=0.5)
    f[:, 10:50] = hsv_frame(0, 0, 235, ww=40)           # foam on the sky reflection: still 30+ brighter
    assert fc.coverage(f) == pytest.approx(50, abs=0.5)


def test_turbid_water_more_saturated_but_barely_brighter_is_not_foam():
    """Clip 2: churned water went S 20 -> 85 but only ~15 V brighter; the old rule counted 86 %."""
    fc, _ = calibrated()
    f = hsv_frame(*WATER)
    f[:, 60:] = hsv_frame(WATER[0], WATER[1] + 60, WATER[2] + 15, ww=100)
    assert fc.coverage(f) == 0
    f[:, 60:] = hsv_frame(15, WATER[1] + 60, WATER[2] + 25, ww=100)    # cream scum: saturated AND brighter
    assert fc.coverage(f) == pytest.approx(100 / 160 * 100, abs=0.5)


def test_reference_from_clean_tank_image(tmp_path):
    path = tmp_path / "be_sach.png"
    cv2.imwrite(str(path), clean_tank())
    fc = FoamCoverage(method="reference", calibrate=str(path), kernel_px=1)
    m = fc.process(clean_tank(), 0.0).measurement
    assert m["status"] == "ok" and m["foam_coverage_pct"] == 0


def test_reference_without_reference_fails_loudly_not_zero():
    fc = FoamCoverage(method="reference")
    with pytest.raises(ValueError, match="no clean-tank reference"):
        fc.coverage(clean_tank())


def test_polygon_and_exclude_limit_the_measured_area():
    """Foam outside the water polygon (tank wall) and inside an exclude box (watermark) is not counted."""
    f = hsv_frame(*WATER)
    f[:, :40] = hsv_frame(0, 0, 240, ww=40)                  # white wall on the left, outside the water
    f[100:120, 140:160] = hsv_frame(0, 0, 250, hh=20, ww=20)  # watermark inside the water
    poly = [[40, 0], [159, 0], [159, 119], [40, 119]]
    fc = FoamCoverage(colors=["white"], kernel_px=1, polygon=poly, exclude=[[140, 100, 160, 120]])
    assert fc.coverage(f) == 0
    f[:, 40:70] = hsv_frame(0, 0, 240, ww=30)                # real foam on the water: 30 of 120 columns
    region = 120 * 120 - 20 * 20
    assert fc.coverage(f) == pytest.approx(30 * 120 / region * 100, abs=1.0)
    # without polygon/exclude the wall and the watermark count too
    whole = FoamCoverage(colors=["white"], kernel_px=1).coverage(f)
    assert whole == pytest.approx((70 * 120 + 400) / (160 * 120) * 100, abs=1.0)


def test_polygon_options_reach_analyzer_via_config_and_bad_values_fail():
    (fc,) = build_analyzers({"foam_coverage": {"method": "reference", "polygon": [[0, 0], [10, 0], [10, 10]],
                                               "exclude": [[0, 0, 2, 2]], "ref_brighter": 25}})
    assert fc.method == "reference" and fc.ref_brighter == 25 and fc._cal_mode == "first_frames"
    for bad in ({"method": "magic"}, {"polygon": [[0, 0], [1, 1]]}, {"exclude": [[5, 5, 1, 1]]},
                {"ref_brighter": -1}):
        with pytest.raises(ValueError):
            FoamCoverage(**bad)
    fc = FoamCoverage(polygon=[[500, 500], [600, 500], [600, 600]])   # entirely outside a small frame
    with pytest.raises(ValueError, match="no pixel"):
        fc.coverage(hsv_frame(*WATER))


def test_order_corners_with_a_corner_outside_the_frame():
    """Clip 4: x+y picked (-394, 700) as top-left and the warped surface came out turned by 90 degrees."""
    q = [[-394, 700], [1250, 700], [600, 145], [1220, 140]]
    assert _order_corners(q).tolist() == [[600, 145], [1220, 140], [1250, 700], [-394, 700]]
    assert _order_corners([[10, 80], [100, 10], [10, 10], [100, 80]]).tolist() == \
        [[10, 10], [100, 10], [100, 80], [10, 80]]


# --- stabiliser ----------------------------------------------------------------------------------------------
def textured(h=240, w=320, seed=3):
    rng = np.random.default_rng(seed)
    f = cv2.resize(rng.integers(0, 255, (h // 8, w // 8), dtype=np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
    for _ in range(40):
        x, y = rng.integers(0, w - 20), rng.integers(0, h - 20)
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.rectangle(f, (int(x), int(y)), (int(x) + 15, int(y) + 10), colour, -1)
    return f


def shift(f, dx, dy, deg=0.0):
    m = cv2.getRotationMatrix2D((f.shape[1] / 2, f.shape[0] / 2), deg, 1.0)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(f, m, f.shape[1::-1], borderMode=cv2.BORDER_REFLECT)


def test_stabilizer_recovers_camera_shift_and_maps_frame_back():
    base = textured()
    st = Stabilizer()
    assert st.apply(base) is base                        # first frame is the anchor
    moved = shift(base, 12, -7, deg=1.5)
    back = st.apply(moved)
    assert st.inliers >= 15 and st.lost == 0
    true = cv2.getRotationMatrix2D((160, 120), 1.5, 1.0)
    true[:, 2] += (12, -7)
    pts = np.float32([[0, 0], [319, 0], [319, 239], [0, 239]])        # corners land within 1.5 px
    assert np.abs(pts @ st.h[:2, :2].T + st.h[:2, 2] - (pts @ true[:, :2].T + true[:, 2])).max() < 1.5
    assert abs(st.measurement()["rotation_deg"] - (-1.5)) < 0.3
    inner = (slice(30, -30), slice(30, -30))             # borders are new / black after the warp
    err = np.abs(back[inner].astype(int) - base[inner].astype(int)).mean()
    assert err < np.abs(moved[inner].astype(int) - base[inner].astype(int)).mean() / 3


def test_stabilizer_ignores_masked_area_and_keeps_last_transform_when_lost():
    base = textured()
    st = Stabilizer(ignore=[[[0, 0], [319, 0], [319, 239], [0, 239]]])   # everything masked: nothing to match
    st.apply(base)
    st.apply(shift(base, 5, 5))
    assert st.lost == 1 and np.allclose(st.h, np.eye(3))
    st = Stabilizer()
    st.apply(base)
    st.apply(shift(base, 8, 0))
    st.apply(np.zeros_like(base))                       # lens covered: keep the last good transform
    assert st.lost == 1 and st.h[0, 2] == pytest.approx(8, abs=3)


def test_build_stabilizer_from_config():
    assert build_stabilizer(None) is None and build_stabilizer({"enabled": False}) is None
    st = build_stabilizer({"ignore": [[[0, 0], [10, 0], [10, 10]]], "ignore_boxes": [[0, 0, 5, 5]]})
    assert isinstance(st, Stabilizer)
    with pytest.raises(ValueError):
        build_stabilizer({"ignore": [[[0, 0], [1, 1]]]})
    with pytest.raises(TypeError):
        build_stabilizer({"no_such": 1})
