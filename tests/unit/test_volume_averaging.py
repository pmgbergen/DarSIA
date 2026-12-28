"""Volume averaging on a field with grains, per weight.

A uniform pore concentration under a periodic pattern of pores (image porosity 1),
grains (0) and mixed pixels (0.5). Each pixel shows the pore concentration times its
image porosity (linear mixing). The REV is one period, so every window inside the field
holds the same pixels and the averages are known exactly:

* no weight (``weight = "none"``): the plain mean, diluted by the grains;
* the image porosity as weight: the pore value times sum(phi^2) / sum(phi);
* the boolean porosity as weight: the pore value;
* a window without weight: the REV doubles there until it holds weight; 0 where it
  still holds none after the last doubling.
"""

import numpy as np
import pytest
import scipy.ndimage

import darsia

PORE = 0.8
"""Concentration in the pores."""
CELL = np.array(
    [
        [1.0, 1.0, 0.0, 1.0, 0.5],
        [1.0, 0.0, 1.0, 1.0, 1.0],
        [0.5, 1.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 0.5, 1.0, 0.0],
        [0.0, 1.0, 1.0, 0.5, 1.0],
    ]
)
"""Image porosity of one period: 16 pores, 5 grains, 4 mixed pixels."""
PERIOD = CELL.shape[0]
POROSITY = np.tile(CELL, (8, 10))
SIGNAL = PORE * POROSITY
INTERIOR = np.s_[PERIOD // 2 : -(PERIOD // 2), PERIOD // 2 : -(PERIOD // 2)]
"""Pixels whose window lies inside the field."""


def _image(array: np.ndarray) -> darsia.Image:
    """Image with one length unit per pixel."""
    return darsia.ScalarImage(
        np.asarray(array, dtype=float), dimensions=list(array.shape)
    )


def _averaging(weight: np.ndarray, **kwargs) -> darsia.VolumeAveraging:
    rev = darsia.REV(size=float(PERIOD), img=_image(weight))
    assert rev.size == PERIOD
    return darsia.VolumeAveraging(rev=rev, weight=_image(weight), **kwargs)


def _hole(start: int, stop: int) -> np.ndarray:
    """The boolean porosity with a square block of grains (a hole in the weight)."""
    weight = POROSITY > 0.9
    weight[start:stop, start:stop] = False
    return weight


def _mask(indices: tuple) -> np.ndarray:
    mask = np.zeros(POROSITY.shape, dtype=bool)
    mask[indices] = True
    return mask


@pytest.mark.parametrize(
    "weight, expected",
    [
        # 18 / 25 of the pore value
        (np.ones_like(POROSITY), PORE * CELL.sum() / CELL.size),
        # 17 / 18 of the pore value
        (POROSITY, PORE * (CELL**2).sum() / CELL.sum()),
        (POROSITY > 0.9, PORE),
    ],
    ids=["none", "image porosity", "boolean porosity"],
)
def test_average_per_weight(weight, expected):
    averaged = _averaging(weight)(SIGNAL)
    assert np.allclose(averaged[INTERIOR], expected, rtol=1e-12, atol=0)


def _weighted_mean(signal: np.ndarray, weight: np.ndarray, size: int) -> np.ndarray:
    total = scipy.ndimage.uniform_filter(signal * weight, size)
    return total / scipy.ndimage.uniform_filter(weight.astype(float), size)


def test_window_without_weight_doubles_the_rev():
    """Where no pixel of the REV (5 px) has weight, the REV doubles until it reaches
    the pores around the hole: 10 px around the 11 px block of grains, 20 px at its
    center."""
    weight = _hole(10, 21)
    signal = np.random.default_rng(0).random(weight.shape)
    averaging = _averaging(weight)

    averaged = averaging(signal)

    hole = np.zeros_like(weight)
    hole[12:19, 12:19] = True  # the pixels whose REV lies in the block of grains
    center = np.zeros_like(weight)
    center[15:17, 15:17] = True  # ... and whose doubled REV, too
    expected = {2 * PERIOD: hole & ~center, 4 * PERIOD: center}
    assert [size for size, _, _ in averaging.growth] == list(expected)
    assert len(averaging.zero_indices[0]) == 0
    for size, indices, _ in averaging.growth:
        assert np.array_equal(_mask(indices), expected[size])
        grown = _weighted_mean(signal, weight, size)
        assert np.allclose(averaged[indices], grown[indices], rtol=1e-12, atol=0)
    same = _weighted_mean(signal, weight, PERIOD)
    assert np.allclose(averaged[~hole], same[~hole], rtol=1e-12, atol=0)


def test_window_without_weight_is_zero_without_doubling():
    """With ``max_doublings = 0`` the REV stays: pixels without weight get 0."""
    averaging = _averaging(_hole(10, 21), max_doublings=0)
    averaged = averaging(np.ones_like(SIGNAL))
    expected = np.zeros(POROSITY.shape, dtype=bool)
    expected[12:19, 12:19] = True
    assert averaging.growth == []
    assert np.array_equal(_mask(averaging.zero_indices), expected)
    assert np.all(averaged[expected] == 0)
    assert np.allclose(averaged[INTERIOR][~expected[INTERIOR]], 1, rtol=1e-12)


def test_hole_larger_than_the_largest_rev_is_zero():
    """After the last doubling, pixels still without weight get 0."""
    weight = _hole(5, 35)
    averaging = _averaging(weight, max_doublings=1)
    averaged = averaging(np.ones_like(SIGNAL))
    zero = _mask(averaging.zero_indices)
    largest = scipy.ndimage.uniform_filter(weight.astype(float), 2 * PERIOD)
    assert zero.any()
    assert np.array_equal(zero, largest < 1e-12)
    assert np.all(averaged[zero] == 0)
    assert np.allclose(averaged[~zero], 1, rtol=1e-12)
