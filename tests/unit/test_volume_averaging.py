"""Volume averaging on a field with grains, per weight.

A uniform pore concentration under a periodic pattern of pores (image porosity 1),
grains (0) and mixed pixels (0.5). Each pixel shows the pore concentration times its
image porosity (linear mixing). The REV is one period, so every window inside the field
holds the same pixels and the averages are known exactly:

* no weight (``mask = "none"``): the plain mean, diluted by the grains;
* the image porosity as weight: the pore value times sum(phi^2) / sum(phi);
* the boolean porosity as weight: the pore value;
* a window without weight: 0.
"""

import numpy as np
import pytest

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


def _averaging(weight: np.ndarray) -> darsia.VolumeAveraging:
    rev = darsia.REV(size=float(PERIOD), img=_image(weight))
    assert rev.size == PERIOD
    return darsia.VolumeAveraging(rev=rev, mask=_image(weight))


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


def test_window_without_weight_is_zero():
    """Where no pixel of a window has weight, the average is set to 0, not filled."""
    weight = POROSITY > 0.9
    weight[10:21, 10:21] = False
    averaging = _averaging(weight)
    averaged = averaging(np.ones_like(SIGNAL))
    without_weight = np.zeros_like(weight)
    without_weight[averaging.zero_indices] = True
    expected = np.zeros_like(weight)
    expected[12:19, 12:19] = True
    assert np.array_equal(without_weight, expected)
    assert np.all(averaged[expected] == 0)
    assert np.allclose(averaged[INTERIOR][~expected[INTERIOR]], 1, rtol=1e-12)
