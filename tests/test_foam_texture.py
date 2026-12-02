"""Opt-in texture gating: synthetic water/foam, no evaluation-set inputs."""
import cv2
import numpy as np
import pytest

from aiot.analyzers import build_analyzers
from aiot.analyzers.foam import FoamCoverage


def hsv_frame(hue=15, saturation=100, value=180):
    hsv = np.empty((80, 100, 3), np.uint8)
    hsv[:] = (hue, saturation, value)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def analyzer(**kwargs):
    return FoamCoverage(warp_size=(100, 80), kernel_px=1, colors=["white", "brown", "grey", "shadow"],
                        **kwargs)


def test_smooth_brown_water_is_rejected_only_when_enabled():
    frame = hsv_frame()
    assert analyzer().coverage(frame) == 100
    assert analyzer(texture_min_std=None).coverage(frame) == 100
    assert analyzer(texture_min_std=3).coverage(frame) == 0


def test_smooth_lighting_gradient_is_not_bubble_texture():
    hsv = cv2.cvtColor(hsv_frame(), cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = np.linspace(145, 195, 100).astype(np.uint8)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert analyzer().coverage(frame) == 100
    assert analyzer(texture_min_std=3).coverage(frame) == 0


def test_fine_brown_bubble_texture_survives():
    hsv = cv2.cvtColor(hsv_frame(), cv2.COLOR_BGR2HSV)
    y, x = np.indices(hsv.shape[:2])
    hsv[:, :, 2] = np.where((x + y) % 2, 160, 200)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert analyzer(texture_min_std=3).coverage(frame) == 100


@pytest.mark.parametrize("colour", [(0, 0, 240), (110, 60, 180), (15, 80, 225)])
def test_dense_bright_or_blue_white_foam_is_preserved(colour):
    assert analyzer(texture_min_std=3).coverage(hsv_frame(*colour)) == 100


def test_texture_gate_never_adds_nonmatching_pixels():
    # The protected bright range only preserves an existing candidate.
    frame = hsv_frame(0, 255, 240)
    assert analyzer(texture_min_std=3).coverage(frame) == 0


def test_texture_gate_does_not_bypass_water_calibration():
    fc = analyzer(texture_min_std=3, brighter_than_local=8)
    clean = hsv_frame(0, 0, 180)
    fc.calibrate(clean)
    assert fc.coverage(clean) == 0


def test_reference_method_is_unchanged_by_texture_option():
    clean = hsv_frame(100, 40, 80)
    frame = clean.copy()
    frame[:, :40] = hsv_frame(0, 0, 230)[:, :40]
    plain = analyzer(method="reference")
    textured = analyzer(method="reference", texture_min_std=3)
    for fc in (plain, textured):
        fc.calibrate(clean)
        assert fc.coverage(frame) == pytest.approx(40, abs=1)
    np.testing.assert_array_equal(plain.last_mask, textured.last_mask)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), -float("inf"), 256, 1e200])
def test_texture_threshold_must_be_positive_and_finite(value):
    with pytest.raises(ValueError, match="texture_min_std"):
        analyzer(texture_min_std=value)


def test_texture_option_is_available_in_analyzer_config():
    fc, = build_analyzers({"foam_coverage": {"texture_min_std": 3, "colors": ["brown"]}})
    assert fc.texture_min_std == 3
    assert fc.coverage(hsv_frame()) == 0
