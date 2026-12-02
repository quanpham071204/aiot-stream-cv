import cv2
import numpy as np
import pytest

from aiot.analyzers.foam import FoamCoverage


def frame(hsv):
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def solid(colour, size=128):
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:] = colour
    return image


def veins(image, colour):
    truth = np.zeros(image.shape[:2], dtype=np.uint8)
    for y, thickness in ((24, 1), (52, 2), (82, 3), (108, 2)):
        cv2.line(truth, (10, y), (117, y + 4), 255, thickness)
    image[truth > 0] = colour
    return truth > 0


def test_refine_separates_brown_water_and_cream_veins():
    image = solid((18, 110, 155))
    truth = veins(image, (18, 35, 220))
    analyzer = FoamCoverage(warp_size=(128, 128), colors=("white", "brown"),
                            kernel_px=5, surface_refine=True)
    mask = analyzer.mask(frame(image)) > 0
    assert mask[truth].mean() >= 0.70
    assert mask[~truth].mean() <= 0.10


@pytest.mark.parametrize("colour", [(18, 35, 220), (0, 0, 245)])
def test_refine_preserves_full_foam(colour):
    analyzer = FoamCoverage(warp_size=(128, 128), colors=("white", "brown"), surface_refine=True)
    assert analyzer.coverage(frame(solid(colour))) >= 95


@pytest.mark.parametrize("filters", [{}, {"darker_than_local": 10, "brighter_than_local": 8}],
                         ids=["no-local-filters", "both-local-filters"])
@pytest.mark.parametrize("shadow_percent", [50, 60, 70, 80])
def test_refine_preserves_full_foam_with_large_shadow(shadow_percent, filters):
    image = solid((230, 230, 230), 100)
    image[:, :shadow_percent] = 150
    analyzer = FoamCoverage(warp_size=(100, 100), colors=("white", "brown", "grey", "shadow"),
                            surface_refine=True, **filters)
    assert analyzer.coverage(image) >= 90


@pytest.mark.parametrize("filters", [{}, {"darker_than_local": 10, "brighter_than_local": 8}],
                         ids=["no-local-filters", "both-local-filters"])
def test_refine_preserves_full_foam_with_dark_band(filters):
    image = solid((230, 230, 230))
    image[:, 54:74] = 150
    analyzer = FoamCoverage(warp_size=(128, 128), colors=("white", "brown", "grey", "shadow"),
                            surface_refine=True, **filters)
    assert analyzer.coverage(image) >= 90


def test_refine_separates_black_water_and_white_veins():
    image = solid((0, 0, 35))
    truth = veins(image, (0, 0, 230))
    analyzer = FoamCoverage(warp_size=(128, 128), kernel_px=5, surface_refine=True)
    mask = analyzer.mask(frame(image)) > 0
    assert mask[truth].mean() >= 0.70
    assert mask[~truth].mean() <= 0.10


def test_refine_recovers_thin_dark_scene_veins():
    image = solid((0, 0, 35))
    truth = veins(image, (0, 0, 110))
    baseline = FoamCoverage(warp_size=(128, 128), kernel_px=5, surface_refine=False)
    refined = FoamCoverage(warp_size=(128, 128), kernel_px=5, surface_refine=True)
    bgr = frame(image)
    before = baseline.mask(bgr) > 0
    after = refined.mask(bgr) > 0
    assert after[truth].mean() - before[truth].mean() >= 0.25


def test_refine_does_not_add_specular_speckles():
    image = solid((18, 110, 100))
    for y in range(12, 120, 16):
        for x in range(12, 120, 16):
            cv2.circle(image, (x, y), 1, (0, 0, 255), -1)
    bgr = frame(image)
    baseline = FoamCoverage(warp_size=(128, 128), colors=("white", "brown"), kernel_px=5,
                            surface_refine=False)
    refined = FoamCoverage(warp_size=(128, 128), colors=("white", "brown"), kernel_px=5,
                           surface_refine=True)
    assert refined.coverage(bgr) <= baseline.coverage(bgr) + 1.0


def test_one_mode_and_small_image_remain_stable():
    analyzer = FoamCoverage(warp_size=(8, 8), kernel_px=1, surface_refine=True)
    assert analyzer.coverage(frame(solid((0, 0, 220), 8))) >= 95
    assert analyzer.coverage(frame(solid((0, 0, 35), 8))) == 0


def test_polygon_and_exclude_control_coverage():
    image = solid((0, 0, 35))
    image[20:80, 20:80] = (0, 0, 240)
    analyzer = FoamCoverage(warp_size=(128, 128), kernel_px=1, surface_refine=True,
                            polygon=[[0, 0], [99, 0], [99, 99], [0, 99]],
                            exclude=[[20, 20, 80, 80]])
    assert analyzer.coverage(frame(image)) == 0
    assert not np.any(analyzer.last_mask)


def test_reference_calibration_still_rejects_clean_surface():
    clean = frame(solid((18, 110, 155)))
    analyzer = FoamCoverage(warp_size=(128, 128), method="reference", surface_refine=True)
    analyzer.calibrate(clean)
    assert analyzer.coverage(clean) == 0
    assert analyzer.coverage(frame(solid((0, 0, 240)))) >= 95


def test_colour_calibration_rejects_matching_clean_water_with_local_filters():
    clean = solid((150, 150, 150))
    analyzer = FoamCoverage(warp_size=(128, 128), colors=("white", "brown", "grey", "shadow"),
                            darker_than_local=10, brighter_than_local=8, surface_refine=True)
    analyzer.calibrate(clean)
    assert analyzer.coverage(clean) == 0
    assert analyzer.coverage(solid((230, 230, 230))) >= 95


def test_new_veins_do_not_depend_on_pixels_outside_polygon():
    dark = np.full((128, 128, 3), 35, np.uint8)
    dark[20:108, 64:67] = 110
    bright_outside = dark.copy()
    bright_outside[:, :64] = 110
    options = dict(warp_size=(128, 128), kernel_px=5, surface_refine=True,
                   polygon=[[64, 0], [127, 0], [127, 127], [64, 127]])
    a, b = FoamCoverage(**options), FoamCoverage(**options)
    a.coverage(dark)
    b.coverage(bright_outside)
    np.testing.assert_array_equal(a.last_mask, b.last_mask)


@pytest.mark.parametrize("filters", [{}, {"darker_than_local": 10, "brighter_than_local": 8}],
                         ids=["no-local-filters", "both-local-filters"])
@pytest.mark.parametrize("shadow_percent", [50, 70, 90])
@pytest.mark.parametrize("saturation", [80, 110, 130])
def test_refine_preserves_yellow_foam_in_shadow(saturation, shadow_percent, filters):
    analyzer = FoamCoverage(warp_size=(100, 100), colors=("white", "brown", "grey", "shadow"),
                            surface_refine=True, **filters)
    for lit_sat in (saturation, 65):
        one_sided = solid((22, lit_sat, 220), 100)
        one_sided[:, :shadow_percent] = (22, saturation, 155)
        assert analyzer.coverage(frame(one_sided)) >= 90

        centered = solid((22, lit_sat, 220), 100)
        x0 = (100 - shadow_percent) // 2
        centered[:, x0:x0 + shadow_percent] = (22, saturation, 155)
        assert analyzer.coverage(frame(centered)) >= 90


@pytest.mark.parametrize("saturation", [80, 110, 130])
def test_refine_preserves_shaded_spongy_yellow_foam_on_partial_layer(saturation):
    hsv = solid((12, 90, 80), 128)
    hsv[:, :96] = (22, saturation, 155)
    hsv[:, :64] = (22, max(65, saturation - 20), 220)
    rng = np.random.default_rng(42)
    tex = rng.integers(-12, 13, (128, 96), dtype=np.int16)
    hsv[:, :96, 2] = np.clip(hsv[:, :96, 2].astype(np.int16) + tex, 136, 250).astype(np.uint8)
    analyzer = FoamCoverage(warp_size=(128, 128), colors=("white", "brown", "grey", "shadow"),
                            darker_than_local=10, brighter_than_local=8, surface_refine=True)
    assert analyzer.coverage(frame(hsv)) >= 70.0
    assert (analyzer.last_mask[:, 96:] > 0).mean() <= 0.05


@pytest.mark.parametrize("filters", [{}, {"darker_than_local": 10, "brighter_than_local": 8}],
                         ids=["no-local-filters", "both-local-filters"])
@pytest.mark.parametrize("water_sat", [110, 130])
def test_refine_rejects_flat_brown_water_with_cream_veins_and_local_filters(water_sat, filters):
    image = solid((18, water_sat, 155))
    truth = veins(image, (18, 35, 220))
    analyzer = FoamCoverage(warp_size=(128, 128), colors=("white", "brown", "grey", "shadow"),
                            kernel_px=5, surface_refine=True, **filters)
    mask = analyzer.mask(frame(image)) > 0
    assert mask[truth].mean() >= 0.70
    assert mask[~truth].mean() <= 0.10
