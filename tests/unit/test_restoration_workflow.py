import logging
from types import SimpleNamespace

import numpy as np
import pytest

import darsia
from darsia.presets.workflows.config.resize import ResizeConfig
from darsia.presets.workflows.config.restoration import (
    DenoisingConfig,
    InpaintingConfig,
    MedianConfig,
    RestorationConfig,
    RestorationStepConfig,
    TVDConfig,
    VolumeAveragingConfig,
)
from darsia.presets.workflows.restoration import RestorationSteps, build_restoration

META = {"space_dim": 2, "dimensions": [1.0, 2.0]}


def _config(*steps: RestorationStepConfig) -> RestorationConfig:
    return RestorationConfig(steps=list(steps))


def _resize(scale: float) -> RestorationStepConfig:
    return RestorationStepConfig(
        method="resize", resize_options=ResizeConfig(scale=scale)
    )


def _averaging(options: VolumeAveragingConfig) -> RestorationStepConfig:
    """A denoising step with the volume average."""
    return RestorationStepConfig(
        method="denoising", denoising_options=DenoisingConfig(volume_average=options)
    )


def _tvd(options: TVDConfig) -> RestorationStepConfig:
    """A denoising step with TVD."""
    return RestorationStepConfig(
        method="denoising",
        denoising_options=DenoisingConfig(denoiser="tvd", tvd=options),
    )


def _median(
    weight: str = "boolean_porosity", rev_size: float = 0.2
) -> RestorationStepConfig:
    """A denoising step with the median."""
    return RestorationStepConfig(
        method="denoising",
        denoising_options=DenoisingConfig(
            denoiser="median",
            median=MedianConfig(rev_size=rev_size, weight=weight),
        ),
    )


def _rig(shape=(2, 2), image_porosity=None, boolean_porosity=None):
    image_porosity = np.ones(shape) if image_porosity is None else image_porosity
    boolean_porosity = (
        np.ones(shape, dtype=bool) if boolean_porosity is None else boolean_porosity
    )
    return SimpleNamespace(
        baseline=darsia.ScalarImage(np.zeros(shape), **META),
        image_porosity=darsia.ScalarImage(np.asarray(image_porosity, float), **META),
        boolean_porosity=darsia.ScalarImage(np.asarray(boolean_porosity), **META),
    )


class _Porosity:
    """Stand-in for `processing.image_porosity.ImagePorosity`: the maps of a fake rig."""

    def __init__(self, rig):
        self.rig = rig

    def map_on(self, grid):
        return darsia.transfer(self.rig.image_porosity, grid)

    def boolean_on(self, grid):
        return darsia.transfer(self.rig.boolean_porosity, grid)


def _build(restoration_config, rig):
    return build_restoration(restoration_config, rig, _Porosity(rig))


def test_build_restoration_volume_averaging_with_default_rev_size():
    """Regression test: VolumeAveragingConfig default rev_size works with real REV."""
    restoration_config = _config(
        _averaging(VolumeAveragingConfig())
    )  # default rev_size

    # Should not raise TypeError about int not being subscriptable
    restoration = _build(restoration_config, _rig(shape=(10, 10)))
    assert isinstance(restoration, RestorationSteps)
    assert isinstance(restoration.models[0], darsia.VolumeAveraging)


def test_build_restoration_volume_averaging_weights_by_the_boolean_porosity():
    """By default only the pixels of the boolean porosity count, equally weighted."""
    boolean_porosity = np.ones((10, 10), dtype=bool)
    boolean_porosity[3:5, 2:7] = False
    image_porosity = np.where(boolean_porosity, 0.8, 0.1)

    restoration = _build(
        RestorationConfig().load({"method": "denoising"}),
        _rig(
            shape=(10, 10),
            image_porosity=image_porosity,
            boolean_porosity=boolean_porosity,
        ),
    )

    np.testing.assert_array_equal(
        restoration.models[0].weight, boolean_porosity.astype(float)
    )
    assert restoration.models[0].mask is None  # changes every pixel


def _grain_rig(shape=(10, 10)):
    """Rig with a block of grains (outside the boolean porosity), and the porosity."""
    boolean_porosity = np.ones(shape, dtype=bool)
    boolean_porosity[3:5, 2:7] = False
    image_porosity = np.where(boolean_porosity, 0.8, 0.1)
    rig = _rig(
        shape=shape, image_porosity=image_porosity, boolean_porosity=boolean_porosity
    )
    return rig, boolean_porosity


def test_build_restoration_median_over_the_boolean_porosity():
    """By default only the pixels of the boolean porosity enter the median."""
    rig, pores = _grain_rig()
    signal = np.random.default_rng(4).random(pores.shape)

    restoration = _build(_config(_median(rev_size=0.4)), rig)

    median = restoration.models[0]
    assert isinstance(median, darsia.Median)
    np.testing.assert_array_equal(median.weight, pores)
    assert median.mask is None
    expected = darsia.Median(darsia.REV(size=0.4, img=rig.baseline), weight=pores)(
        signal
    )
    np.testing.assert_array_equal(restoration(signal), expected)


def test_build_restoration_plain_median():
    rig, _ = _grain_rig()

    median = _build(_config(_median(weight="none")), rig).models[0]

    assert median.weight is None


def test_build_restoration_plain_average():
    """Unit weight as None: no array of ones."""
    rig, _ = _grain_rig()

    average = _build(_config(_volume_average("none")), rig).models[0]

    assert average.weight is None


@pytest.mark.parametrize("weight", ["image_porosity", "boolean_porosity"])
def test_build_restoration_runs_heterogeneous_tvd(weight):
    """Regression test: the routes to 'heterogeneous bregman' run the real TVD with the
    configured regularization (it also reached the solver as an unknown keyword)."""
    boolean_porosity = np.ones((8, 8), dtype=bool)
    boolean_porosity[2:4, 3:6] = False
    image_porosity = np.where(boolean_porosity, 0.8, 0.1)
    options = TVDConfig(weight=weight, regularization=0.1, max_num_iter=5)
    restoration = _build(
        _config(_tvd(options)),
        _rig(
            shape=(8, 8),
            image_porosity=image_porosity,
            boolean_porosity=boolean_porosity,
        ),
    )
    signal = np.random.default_rng(2).random((8, 8))

    restored = restoration(signal)

    tvd = restoration.models[0]
    assert tvd.method == "heterogeneous bregman"
    expected = darsia.split_bregman_tvd(
        signal,
        mu=tvd.weight,
        omega=options.omega,
        ell=0.1,
        max_num_iter=5,
        eps=options.eps,
    )
    np.testing.assert_allclose(restored, expected)


@pytest.mark.parametrize("active", [[], [False, False]])
def test_build_restoration_without_active_steps_is_none(active):
    steps = [_resize(0.5) for _ in active]
    for step, is_active in zip(steps, active):
        step.active = is_active

    assert _build(_config(*steps), _rig()) is None


def test_build_restoration_skips_inactive_steps():
    inactive = _resize(0.5)
    inactive.active = False
    restoration_config = _config(inactive, _tvd(TVDConfig()))

    restoration = _build(restoration_config, _rig(shape=(8, 8)))

    assert len(restoration.models) == 1
    assert isinstance(restoration.models[0], darsia.TVD)
    assert restoration.grid.img.shape == (8, 8)


def test_build_restoration_tracks_the_grid_of_resize_steps():
    restoration_config = _config(
        _resize(0.5),
        RestorationStepConfig(
            method="resize",
            resize_options=ResizeConfig(mode="target_shape", target_shape=(3, 5)),
        ),
    )

    restoration = _build(restoration_config, _rig(shape=(12, 20)))

    assert restoration.grid.img.shape[:2] == (3, 5)
    assert np.allclose(restoration.grid.dimensions, META["dimensions"])
    signal = np.random.default_rng(0).random((12, 20))
    assert restoration(signal).shape == (3, 5)


def test_build_restoration_averages_by_area_like_the_legacy_restoration():
    signal = np.random.default_rng(1).random((10, 15))

    restoration = _build(_config(_resize(0.2)), _rig(shape=(10, 15)))

    legacy = darsia.Resize(fx=0.2, fy=0.2, interpolation="inter_area")(signal)
    assert np.array_equal(restoration(signal), legacy)


@pytest.mark.parametrize(
    "weight, expected",
    [
        # Porosity averaged onto the 2 x 2 grid
        ("image_porosity", [[0.2, 0.4], [0.2, 0.4]]),
        # Boolean porosity without the upper half (center sampled)
        ("boolean_porosity", [[0.0, 0.0], [1.0, 1.0]]),
    ],
)
def test_build_restoration_takes_rig_data_on_the_grid_after_a_resize(
    monkeypatch, weight, expected
):
    """The porosity of later steps is on the grid of their input."""
    captured = {}

    class _FakeTVD:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def __call__(self, img):
            return img

    monkeypatch.setattr("darsia.presets.workflows.restoration.darsia.TVD", _FakeTVD)
    boolean_porosity = np.ones((10, 10), dtype=bool)
    boolean_porosity[:5] = False  # upper half without porosity
    image_porosity = np.full((10, 10), 0.4)
    image_porosity[:, :5] = 0.2  # left half with lower porosity
    restoration_config = _config(
        _resize(0.2),
        _tvd(TVDConfig(weight=weight)),
    )

    _build(
        restoration_config,
        _rig(
            shape=(10, 10),
            image_porosity=image_porosity,
            boolean_porosity=boolean_porosity,
        ),
    )

    np.testing.assert_allclose(captured["weight"], expected)


def _volume_average(weight: str = "boolean_porosity") -> RestorationStepConfig:
    return _averaging(VolumeAveragingConfig(rev_size=0.2, weight=weight))


def _inpainting(**options) -> RestorationStepConfig:
    return RestorationStepConfig(
        method="inpainting", inpainting_options=InpaintingConfig(**options)
    )


@pytest.mark.parametrize(
    "steps, warned",
    [
        ([_resize(0.5), _volume_average()], True),
        ([_volume_average(), _resize(0.5)], False),
        ([_resize(0.5), _volume_average("none")], False),
        (
            [_resize(0.5), _tvd(TVDConfig(weight="image_porosity"))],
            True,
        ),
        (
            [
                _resize(0.5),
                _tvd(TVDConfig()),
            ],
            False,
        ),
        ([_resize(0.5), _inpainting()], True),
        ([_resize(0.5), _median()], True),
        ([_resize(0.5), _median(weight="none")], False),
    ],
    ids=[
        "resize, average",
        "average, resize",
        "resize, plain average",
        "resize, tvd with porosity",
        "resize, tvd",
        "resize, inpainting",
        "resize, median",
        "resize, plain median",
    ],
)
def test_build_restoration_warns_on_a_resize_before_the_porosity(caplog, steps, warned):
    """A resize averages grains into the signal; later porosity weights cannot undo it."""
    with caplog.at_level(
        logging.WARNING, logger="darsia.presets.workflows.restoration"
    ):
        _build(_config(*steps), _rig(shape=(20, 40)))

    messages = [record.getMessage() for record in caplog.records]
    assert any("resize step comes before" in message for message in messages) == warned


def test_build_restoration_volume_averaging_after_a_resize_uses_the_coarse_grid():
    restoration_config = _config(
        _resize(0.5), _averaging(VolumeAveragingConfig(rev_size=0.2))
    )

    restoration = _build(restoration_config, _rig(shape=(20, 40)))

    averaging = restoration.models[1]
    assert averaging.weight.shape == (10, 20)
    # 0.2 m are 2 pixels of 0.1 m on the coarse grid (not 4 of the rig grid)
    assert averaging.size == 2


# ! ---- Inpainting ----


EXPECTED_FILLS = {
    "harmonic": lambda rig, pores: darsia.HarmonicInpainting(~pores),
    "telea": lambda rig, pores: darsia.TeleaInpainting(~pores),
    "navier_stokes": lambda rig, pores: darsia.NavierStokesInpainting(~pores),
    "biharmonic": lambda rig, pores: darsia.BiharmonicInpainting(~pores),
    # The REV fills read the pores only (the weight) and fill the holes (the mask).
    "volume_average": lambda rig, pores: darsia.VolumeAveraging(
        rev=darsia.REV(size=0.4, img=rig.baseline),
        weight=pores.astype(float),
        mask=~pores,
    ),
    "median": lambda rig, pores: darsia.Median(
        rev=darsia.REV(size=0.4, img=rig.baseline), weight=pores, mask=~pores
    ),
}
"""Per fill: the darsia class the factory should build (REV fills: 0.4 m)."""


@pytest.mark.parametrize("fill", EXPECTED_FILLS)
def test_build_restoration_inpainting_fills_outside_the_boolean_porosity(fill):
    """Each fill acts on the pixels outside the boolean porosity and keeps the pores; it
    equals its darsia class built by hand."""
    rig, pores = _grain_rig()
    signal = np.random.default_rng(4).random(pores.shape)

    # Only the REV fills read rev_size.
    restored = _build(_config(_inpainting(fill=fill, rev_size=0.4)), rig)(signal)

    assert np.array_equal(restored[pores], signal[pores])
    np.testing.assert_array_equal(restored, EXPECTED_FILLS[fill](rig, pores)(signal))


def test_build_restoration_inpainting_passes_its_options():
    rig, _ = _grain_rig()

    harmonic = _build(_config(_inpainting(cache_factorization=True)), rig).models[0]
    telea = _build(_config(_inpainting(fill="telea", radius=5)), rig).models[0]

    assert harmonic._factorizations is not None
    assert telea.radius == 5


def test_build_restoration_inpainting_after_a_resize_uses_the_coarse_grid():
    restoration = _build(_config(_resize(0.5), _inpainting()), _rig(shape=(20, 40)))

    assert restoration.models[1].mask.shape == (10, 20)


def test_build_restoration_chains_a_fill_a_plain_average_and_tvd():
    """The chain of the docs equals the three classes chained by hand."""
    rig, pores = _grain_rig()
    signal = np.random.default_rng(5).random(pores.shape)
    restoration = _build(
        _config(
            _inpainting(),
            _volume_average("none"),
            _tvd(TVDConfig()),
        ),
        rig,
    )

    filled = darsia.HarmonicInpainting(~pores)(signal)
    averaged = darsia.VolumeAveraging(
        rev=darsia.REV(size=0.2, img=rig.baseline), weight=np.ones(pores.shape)
    )(filled)
    expected = darsia.TVD(
        method="chambolle",
        weight=0.1,
        max_num_iter=200,
        eps=2e-4,
        omega=1.0,
        regularization=1.0,
    )(averaged)
    np.testing.assert_array_equal(restoration(signal), expected)
