"""The restoration base class: the same type out as in, and the mask.

The mask marks the pixels a restoration applies to; outside it the input is kept bit for
bit, whatever the weight of the restoration.
"""

import numpy as np
import pytest

import darsia

SHAPE = (12, 16)
RNG = np.random.default_rng(0)
SIGNAL = RNG.random(SHAPE)


def _image(array: np.ndarray) -> darsia.Image:
    """Image with one length unit per pixel."""
    return darsia.ScalarImage(np.asarray(array), dimensions=list(array.shape[:2]))


def _mask() -> np.ndarray:
    """Two holes: a block and a single pixel."""
    mask = np.zeros(SHAPE, dtype=bool)
    mask[3:7, 4:10] = True
    mask[9, 2] = True
    return mask


def _averaging(weight, **kwargs) -> darsia.VolumeAveraging:
    """Volume averaging over 3 x 3 pixels."""
    rev = darsia.REV(size=3.0, img=_image(np.ones(SHAPE)))
    return darsia.VolumeAveraging(rev=rev, weight=weight, **kwargs)


def _tvd(**kwargs) -> darsia.TVD:
    return darsia.TVD(method="chambolle", weight=0.1, **kwargs)


WEIGHTS = {
    "plain": np.ones(SHAPE),
    "continuous": 0.1 + 0.9 * RNG.random(SHAPE),
    "boolean": ~_mask(),
}
"""Weights of the volume averaging; the boolean one has its holes at the mask, so the
masked average fills the holes."""

RESTORATIONS = {
    **{
        f"volume averaging, {name}": (lambda w=weight, **kw: _averaging(w, **kw))
        for name, weight in WEIGHTS.items()
    },
    "tvd": _tvd,
}
"""Builders of the restorations, taking the keyword arguments of the base class."""


def test_volume_averaging_and_tvd_are_restorations():
    assert isinstance(_averaging(WEIGHTS["plain"]), darsia.Restoration)
    assert isinstance(_tvd(), darsia.Restoration)


def test_a_restoration_needs_restore():
    class Incomplete(darsia.Restoration):
        pass

    with pytest.raises(TypeError):
        Incomplete()


@pytest.mark.parametrize("build", RESTORATIONS.values(), ids=RESTORATIONS.keys())
def test_array_in_array_out_image_in_image_out(build):
    restoration = build()
    image = _image(SIGNAL)

    restored_array = restoration(SIGNAL)
    restored_image = restoration(image)

    assert isinstance(restored_array, np.ndarray)
    assert type(restored_image) is type(image)
    np.testing.assert_array_equal(restored_image.img, restored_array)
    np.testing.assert_array_equal(restored_image.dimensions, image.dimensions)
    np.testing.assert_array_equal(restored_image.origin, image.origin)


def test_other_inputs_raise():
    with pytest.raises(TypeError, match="not supported"):
        _tvd()(SIGNAL.tolist())


def test_volume_averaging_restores_each_channel():
    signal = np.stack([SIGNAL, 2 * SIGNAL, SIGNAL**2], axis=-1)
    averaging = _averaging(WEIGHTS["continuous"])

    restored = averaging(signal)

    for channel in range(3):
        np.testing.assert_array_equal(
            restored[..., channel], averaging(signal[..., channel])
        )


@pytest.mark.parametrize("build", RESTORATIONS.values(), ids=RESTORATIONS.keys())
def test_mask_keeps_the_input_outside(build):
    mask = _mask()

    everywhere = build()(SIGNAL)
    restored = build(mask=mask)(SIGNAL)

    np.testing.assert_array_equal(restored[~mask], SIGNAL[~mask])
    np.testing.assert_array_equal(restored[mask], everywhere[mask])
    assert not np.array_equal(restored[mask], SIGNAL[mask])


def test_mask_applies_to_all_channels():
    signal = np.stack([SIGNAL, 2 * SIGNAL], axis=-1)
    mask = _mask()

    everywhere = _averaging(WEIGHTS["plain"])(signal)
    restored = _averaging(WEIGHTS["plain"], mask=mask)(signal)

    np.testing.assert_array_equal(restored[~mask], signal[~mask])
    np.testing.assert_array_equal(restored[mask], everywhere[mask])


def test_mask_as_an_image():
    mask = _mask()

    from_array = _averaging(WEIGHTS["plain"], mask=mask)(SIGNAL)
    from_image = _averaging(WEIGHTS["plain"], mask=_image(mask))(SIGNAL)

    np.testing.assert_array_equal(from_image, from_array)


def test_mask_must_be_boolean():
    with pytest.raises(ValueError, match="mask must be boolean"):
        _averaging(WEIGHTS["plain"], mask=_mask().astype(float))


def test_mask_must_cover_the_signal():
    tvd = _tvd(mask=_mask())

    with pytest.raises(ValueError, match="does not cover"):
        tvd(SIGNAL[:5, :5])
