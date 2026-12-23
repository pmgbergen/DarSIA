"""Hole filling (inpainting): the holes are filled from the data, the data are kept.

The mask marks the holes. Each method fills them from the pixels outside the mask only,
whatever the holes hold.
"""

import numpy as np
import pytest

import darsia

SHAPE = (24, 32)
RNG = np.random.default_rng(0)
ROWS, COLS = np.indices(SHAPE)
SIGNAL = 0.5 + 0.01 * ROWS + 0.005 * COLS + 0.02 * RNG.random(SHAPE)
"""A ramp with noise."""


def _holes() -> np.ndarray:
    """A block, a line, single pixels (one at the border) and 10 % scattered single
    pixels, as grains are."""
    holes = np.random.default_rng(1).random(SHAPE) < 0.1
    holes[8:13, 10:16] = True
    holes[18, 4:20] = True
    holes[3, 25] = holes[20, 28] = holes[0, 5] = True
    return holes


METHODS = [
    darsia.NavierStokesInpainting,
    darsia.TeleaInpainting,
    darsia.HarmonicInpainting,
    darsia.BiharmonicInpainting,
]


@pytest.mark.parametrize("method", METHODS)
def test_is_an_inpainting_and_a_restoration(method):
    inpainting = method(_holes())
    assert isinstance(inpainting, darsia.Inpainting)
    assert isinstance(inpainting, darsia.Restoration)


@pytest.mark.parametrize("method", METHODS)
def test_mask_is_required(method):
    with pytest.raises(ValueError, match="needs a mask"):
        method(None)


@pytest.mark.parametrize("method", METHODS)
def test_mask_must_be_two_dimensional(method):
    with pytest.raises(ValueError, match="two-dimensional"):
        method(np.zeros(SHAPE + (2,), dtype=bool))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", METHODS)
def test_data_are_kept_and_the_type_too(method, dtype):
    holes = _holes()
    signal = SIGNAL.astype(dtype)

    filled = method(holes)(signal)

    assert filled.dtype == dtype
    np.testing.assert_array_equal(filled[~holes], signal[~holes])
    assert not np.array_equal(filled[holes], signal[holes])


@pytest.mark.parametrize("method", METHODS)
def test_values_in_the_holes_do_not_matter(method):
    """cv2 alone fails this (4.14): its float32 Telea by up to 2.9, the other paths
    a little."""
    holes = _holes()
    fills = [method(holes)(np.where(holes, value, SIGNAL)) for value in (0.0, 1.0)]
    np.testing.assert_allclose(fills[0], fills[1], rtol=0, atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_constant_is_filled_exactly(method):
    holes = _holes()
    filled = method(holes)(np.where(holes, 0.0, 0.7))
    np.testing.assert_allclose(filled, 0.7, rtol=0, atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_channels_are_filled_as_if_alone(method):
    holes = _holes()
    signal = np.stack([SIGNAL, 1 - SIGNAL**2], axis=-1)
    inpainting = method(holes)

    filled = inpainting(signal)

    for channel in range(2):
        alone = inpainting(np.ascontiguousarray(signal[..., channel]))
        np.testing.assert_array_equal(filled[..., channel], alone)


def test_harmonic_fills_a_linear_ramp_exactly():
    """A linear ramp is harmonic: each pixel is the mean of its four neighbors. The
    holes stay off the image border, where no flux crosses and the ramp is no
    solution."""
    holes = _holes()
    holes[[0, -1], :] = holes[:, [0, -1]] = False
    ramp = 0.5 + 0.01 * ROWS + 0.005 * COLS

    filled = darsia.HarmonicInpainting(holes)(np.where(holes, 0.0, ramp))

    np.testing.assert_allclose(filled, ramp, rtol=0, atol=1e-12)


@pytest.mark.parametrize("cache_factorization", [False, True])
@pytest.mark.parametrize("batch_size", [1, 30])
def test_harmonic_batches_give_the_fill_of_one_solve(batch_size, cache_factorization):
    """Connected holes do not interact: a batch per hole (size 1) or a few holes per
    batch, factorized per call or cached, give the fill of one batch of all holes."""
    holes = _holes()
    one = darsia.HarmonicInpainting(holes, batch_size=holes.sum())(SIGNAL)

    inpainting = darsia.HarmonicInpainting(
        holes, batch_size=batch_size, cache_factorization=cache_factorization
    )

    assert len(inpainting._batches) > 1
    np.testing.assert_allclose(inpainting(SIGNAL), one, rtol=0, atol=1e-12)
