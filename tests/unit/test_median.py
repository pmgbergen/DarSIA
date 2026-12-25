"""Median over the REV of the pixels a boolean weight selects (e.g. the pores).

Grains in the window do not shift the median of the pores; without a weight it is the
plain median. The signal stays a float signal, resolved to 2**bits levels of its range
(8 bit by default).
"""

import numpy as np
import pytest
import scipy.ndimage

import darsia

SHAPE = (40, 50)
RNG = np.random.default_rng(0)
GRID = darsia.ScalarImage(np.zeros(SHAPE), width=0.5, height=0.4)
REV = darsia.REV(size=0.05, img=GRID)
"""A window of 5 pixels."""
PORES = RNG.random(SHAPE) < 0.3
"""Scattered pores, fewer than half of the pixels."""
SIGNAL = np.where(PORES, 0.8 + 0.01 * RNG.standard_normal(SHAPE), 0.0)
"""The pores hold about 0.8, the grains 0."""
RESOLUTION = (SIGNAL.max() - SIGNAL.min()) / 255
"""Resolution of the median at the default 8 bit."""


def test_is_a_restoration():
    assert isinstance(darsia.Median(REV, weight=PORES), darsia.Restoration)


def test_grains_in_the_window_do_not_shift_the_median_of_the_pores():
    """Fewer than half of the pixels are pores: the plain median is a grain value, the
    median of the pores is about 0.8 everywhere, on the grains, too."""
    masked = darsia.Median(REV, weight=PORES)(SIGNAL)
    plain = darsia.Median(REV)(SIGNAL)

    assert np.all(np.abs(masked - 0.8) < 0.05)
    assert np.median(plain) == 0


@pytest.mark.parametrize("bits", [8, 10, 12])
def test_without_weight_it_is_the_plain_median_within_the_resolution(bits):
    signal = RNG.random(SHAPE)
    inner = (slice(REV.size, -REV.size),) * 2

    median = darsia.Median(REV, bits=bits)(signal)

    expected = scipy.ndimage.median_filter(signal, size=REV.size)
    resolution = (signal.max() - signal.min()) / (2**bits - 1)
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
    assert result[8, 8] == pytest.approx(0.5, abs=(9.0 - 0.5) / 255)
    assert result[-1, -1] == 0
    assert np.all(result[median.zero_indices] == 0)


def test_outside_the_mask_the_signal_is_kept():
    result = darsia.Median(REV, weight=PORES, mask=~PORES)(SIGNAL)

    assert np.array_equal(result[PORES], SIGNAL[PORES])
    assert np.all(np.abs(result[~PORES] - 0.8) < 0.05)


def test_the_weight_must_be_boolean():
    with pytest.raises(ValueError, match="boolean"):
        darsia.Median(REV, weight=PORES.astype(float))


def test_bits_must_be_8_10_or_12():
    with pytest.raises(ValueError, match="bits"):
        darsia.Median(REV, bits=16)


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
