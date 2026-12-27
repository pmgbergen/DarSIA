"""Median over the REV of the pixels a boolean weight selects (e.g. the pores).

Grains in the window do not shift the median of the pores; without a weight it is the
plain median. The signal stays a float signal, resolved to 4096 levels of its range
(12 bit). Compiled kernels give the median of skimage, which serves without numba.
"""

import warnings

import numpy as np
import pytest
import scipy.ndimage
import skimage

import darsia
from darsia.restoration import window_kernels

SHAPE = (40, 50)
RNG = np.random.default_rng(0)
GRID = darsia.ScalarImage(np.zeros(SHAPE), width=0.5, height=0.4)
REV = darsia.REV(size=0.05, img=GRID)
"""A window of 5 pixels."""
PORES = RNG.random(SHAPE) < 0.3
"""Scattered pores, fewer than half of the pixels."""
SIGNAL = np.where(PORES, 0.8 + 0.01 * RNG.standard_normal(SHAPE), 0.0)
"""The pores hold about 0.8, the grains 0."""
RESOLUTION = (SIGNAL.max() - SIGNAL.min()) / 4095
"""Resolution of the median (12 bit)."""
WEIGHTS = {
    "pores": PORES,
    "few pores": RNG.random(SHAPE) < 0.02,
    "every pixel": None,
}
"""Weights for the kernels; with few pores, some windows hold none."""
needs_numba = pytest.mark.skipif(
    not window_kernels.NUMBA_AVAILABLE, reason="The kernels require numba."
)


def test_is_a_restoration():
    assert isinstance(darsia.Median(REV, weight=PORES), darsia.Restoration)


def test_grains_in_the_window_do_not_shift_the_median_of_the_pores():
    """Fewer than half of the pixels are pores: the plain median is a grain value, the
    median of the pores is about 0.8 everywhere, on the grains, too."""
    masked = darsia.Median(REV, weight=PORES)(SIGNAL)
    plain = darsia.Median(REV)(SIGNAL)

    assert np.all(np.abs(masked - 0.8) < 0.05)
    assert np.median(plain) == 0


def test_without_weight_it_is_the_plain_median_within_the_resolution():
    signal = RNG.random(SHAPE)
    inner = (slice(REV.size, -REV.size),) * 2

    median = darsia.Median(REV)(signal)

    expected = scipy.ndimage.median_filter(signal, size=REV.size)
    resolution = (signal.max() - signal.min()) / 4095
    assert np.max(np.abs(median - expected)[inner]) <= resolution


def test_float_in_float_out_in_the_signal_range():
    signal = (SIGNAL * 3 - 1).astype(np.float32)

    median = darsia.Median(REV, weight=PORES)(signal)

    assert median.dtype == np.float32
    assert np.all(np.abs(median - (0.8 * 3 - 1)) < 0.15)


def test_windows_without_pores_grow_the_rest_gets_zero():
    pores = np.zeros(SHAPE, dtype=bool)
    pores[:2, :2] = True
    signal = np.where(pores, 0.5, 9.0)

    median = darsia.Median(REV, weight=pores, max_doublings=2)
    result = median(signal)

    assert [size for size, _ in median.growth] == [10, 20]
    assert result[8, 8] == pytest.approx(0.5, abs=(9.0 - 0.5) / 4095)
    assert result[-1, -1] == 0
    assert np.all(result[median.zero_indices] == 0)


def test_the_growth_is_the_growth_of_the_volume_average():
    """Both find the windows without weight alike (`WindowRestoration`): few scattered
    pores and an empty corner grow the window twice and leave pixels at 0."""
    pores = WEIGHTS["few pores"].copy()
    pores[20:, 30:] = False

    median = darsia.Median(REV, weight=pores, max_doublings=2)
    average = darsia.VolumeAveraging(REV, weight=pores, max_doublings=2)

    assert [size for size, _ in median.growth] == [10, 20]
    assert len(median.zero_indices[0]) > 0
    assert [size for size, _ in median.growth] == [size for size, _ in average.growth]
    for (_, mine), (_, theirs) in zip(median.growth, average.growth):
        assert all(np.array_equal(a, b) for a, b in zip(mine, theirs))
    assert all(
        np.array_equal(a, b) for a, b in zip(median.zero_indices, average.zero_indices)
    )


def test_outside_the_mask_the_signal_is_kept():
    result = darsia.Median(REV, weight=PORES, mask=~PORES)(SIGNAL)

    assert np.array_equal(result[PORES], SIGNAL[PORES])
    assert np.all(np.abs(result[~PORES] - 0.8) < 0.05)


def test_the_weight_must_be_boolean():
    with pytest.raises(ValueError, match="boolean"):
        darsia.Median(REV, weight=PORES.astype(float))


@needs_numba
@pytest.mark.parametrize("weight", WEIGHTS.values(), ids=WEIGHTS.keys())
@pytest.mark.parametrize("size", [5, 6, 40])
@pytest.mark.parametrize("dtype, num_levels", [(np.uint8, 256), (np.uint16, 4096)])
def test_the_kernels_give_the_median_of_skimage(dtype, num_levels, size, weight):
    """8 and 16 bit levels (the median uses 4096 levels in 16 bit); odd and even
    windows; 40 pixels reach over the borders of the 40 x 50 array. At scattered pixels
    only (`where`) the window slides over short gaps and is counted again after long
    ones; `out` keeps the other pixels."""
    levels = RNG.integers(0, num_levels, size=SHAPE).astype(dtype)
    pixels = RNG.random(SHAPE) < 0.2
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Bad rank filter performance")
        expected = skimage.filters.rank.median(
            levels, np.ones((size, size), dtype=bool), mask=weight
        )

    medians = window_kernels.masked_median(levels, weight, size)
    at_pixels = window_kernels.masked_median(levels, weight, size, where=pixels)
    kept = np.full(SHAPE, 7, dtype=dtype)
    window_kernels.masked_median(levels, weight, size, out=kept, where=pixels)

    assert medians.dtype == dtype and at_pixels.dtype == dtype
    np.testing.assert_array_equal(medians, expected)
    np.testing.assert_array_equal(at_pixels[pixels], expected[pixels])
    assert np.all(at_pixels[~pixels] == 0)
    np.testing.assert_array_equal(kept[pixels], expected[pixels])
    assert np.all(kept[~pixels] == 7)


@needs_numba
def test_without_numba_skimage_gives_the_same_median(monkeypatch):
    """Including the grown windows and the pixels left at 0."""
    pores = np.zeros(SHAPE, dtype=bool)
    pores[:2, :2] = True
    pores[20:, 30:] = PORES[20:, 30:]
    signal = RNG.random(SHAPE)
    median = darsia.Median(REV, weight=pores, max_doublings=2)
    assert median.growth and len(median.zero_indices[0]) > 0

    with_numba = median(signal)
    monkeypatch.setattr(window_kernels, "NUMBA_AVAILABLE", False)
    without_numba = median(signal)

    np.testing.assert_array_equal(with_numba, without_numba)


def test_image_in_image_out():
    image = darsia.ScalarImage(SIGNAL, width=0.5, height=0.4)

    result = darsia.Median(REV, weight=PORES)(image)

    assert isinstance(result, darsia.ScalarImage)
    assert result.metadata()["dimensions"] == image.metadata()["dimensions"]


def test_channels_one_by_one():
    signal = np.stack([SIGNAL, 2 * SIGNAL], axis=-1)

    result = darsia.Median(REV, weight=PORES)(signal)

    single = darsia.Median(REV, weight=PORES)(SIGNAL)
    assert result.shape == signal.shape
    assert np.allclose(result[..., 0], single, atol=RESOLUTION)
    assert np.allclose(result[..., 1], 2 * single, atol=2 * RESOLUTION)
