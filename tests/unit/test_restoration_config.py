"""Unit tests for RestorationConfig parsing: steps, and the single method form."""

from pathlib import Path
from typing import get_args

import pytest

from darsia.presets.workflows.config.resize import ResizeConfig
from darsia.presets.workflows.config.restoration import (
    DenoisingConfig,
    InpaintingConfig,
    MedianBits,
    MedianConfig,
    RestorationConfig,
    TVDConfig,
    VolumeAveragingConfig,
)
from darsia.restoration.median import BITS


def _write_toml(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "config.toml"
    p.write_text(content)
    return p


def _single_step(cfg: RestorationConfig):
    assert len(cfg.steps) == 1
    return cfg.steps[0]


# ! ---- Single method form (one step) ----


def test_restoration_config_denoising_defaults(tmp_path):
    cfg_path = _write_toml(tmp_path, '[restoration]\nmethod = "denoising"\n')
    step = _single_step(RestorationConfig().load(cfg_path))
    assert step.method == "denoising"
    assert step.active
    denoising = step.denoising_options
    assert isinstance(denoising, DenoisingConfig)
    assert denoising.denoiser == "volume_average"  # default
    assert isinstance(denoising.volume_average, VolumeAveragingConfig)
    assert denoising.tvd is None
    assert denoising.volume_average.rev_size == pytest.approx(0.005)  # default
    assert denoising.volume_average.weight == "boolean_porosity"  # default


def test_restoration_config_volume_average_weight(tmp_path):
    cfg_path = _write_toml(
        tmp_path,
        '[[restoration.steps]]\nmethod = "denoising"\noptions = { weight = "none" }\n',
    )
    denoising = _single_step(RestorationConfig().load(cfg_path)).denoising_options
    assert denoising.volume_average.weight == "none"


def test_restoration_config_volume_average_custom_rev_size(tmp_path):
    cfg_path = _write_toml(
        tmp_path,
        '[restoration]\nmethod = "denoising"\n\n'
        '[restoration.options]\ndenoiser = "volume_average"\nrev_size = 0.01\n',
    )
    step = _single_step(RestorationConfig().load(cfg_path))
    assert step.denoising_options.volume_average.rev_size == pytest.approx(0.01)


def _tvd_options(tmp_path, options: str = "") -> TVDConfig:
    cfg_path = _write_toml(
        tmp_path,
        '[restoration]\nmethod = "denoising"\n\n'
        f'[restoration.options]\ndenoiser = "tvd"\n{options}',
    )
    denoising = _single_step(RestorationConfig().load(cfg_path)).denoising_options
    assert denoising.denoiser == "tvd" and denoising.volume_average is None
    return denoising.tvd


def test_restoration_config_tvd_defaults(tmp_path):
    options = _tvd_options(tmp_path)
    assert isinstance(options, TVDConfig)
    # Check defaults
    assert options.method == "chambolle"
    assert options.weight == pytest.approx(0.1)
    assert options.max_num_iter == 200
    assert options.eps == pytest.approx(2e-4)
    assert options.omega == pytest.approx(1.0)
    assert options.regularization == pytest.approx(1.0)
    assert options.kwargs == {}  # `denoiser` is not an extra TVD argument


def test_restoration_config_tvd_custom_options(tmp_path):
    options = _tvd_options(
        tmp_path,
        (
            'method = "isotropic bregman"\n'
            "weight = 0.05\n"
            "max_num_iter = 100\n"
            "eps = 1e-3\n"
            "omega = 2.0\n"
            "regularization = 0.5\n"
        ),
    )
    assert options.method == "isotropic bregman"
    assert options.weight == pytest.approx(0.05)
    assert options.max_num_iter == 100
    assert options.eps == pytest.approx(1e-3)
    assert options.omega == pytest.approx(2.0)
    assert options.regularization == pytest.approx(0.5)


@pytest.mark.parametrize("weight", ["image_porosity", "boolean_porosity"])
def test_restoration_config_tvd_porosity_weight(tmp_path, weight):
    assert _tvd_options(tmp_path, f'weight = "{weight}"\n').weight == weight


def _median_options(tmp_path, options: str = "") -> MedianConfig:
    cfg_path = _write_toml(
        tmp_path,
        '[restoration]\nmethod = "denoising"\n\n'
        f'[restoration.options]\ndenoiser = "median"\n{options}',
    )
    denoising = _single_step(RestorationConfig().load(cfg_path)).denoising_options
    assert denoising.denoiser == "median"
    assert denoising.volume_average is None and denoising.tvd is None
    return denoising.median


def test_restoration_config_median_defaults(tmp_path):
    options = _median_options(tmp_path)
    assert isinstance(options, MedianConfig)
    assert options.rev_size == pytest.approx(0.005)
    assert options.weight == "boolean_porosity"
    assert options.bits == 8


def test_restoration_config_median_custom_options(tmp_path):
    options = _median_options(tmp_path, 'rev_size = 0.01\nweight = "none"\nbits = 12\n')
    assert options.rev_size == pytest.approx(0.01)
    assert options.weight == "none"
    assert options.bits == 12


@pytest.mark.parametrize(
    "option, message",
    [
        ('weight = "image_porosity"', "median weight must be one of"),
        ("bits = 16", "median bits must be one of"),
    ],
    ids=["image porosity weight", "16 bit"],
)
def test_restoration_config_median_rejects(tmp_path, option, message):
    """The median takes a boolean weight only, and 8, 10 or 12 bit."""
    with pytest.raises(ValueError, match=message):
        _median_options(tmp_path, f"{option}\n")


def test_restoration_config_median_bits_are_those_of_darsia():
    assert get_args(MedianBits) == BITS


def test_restoration_config_rejects_an_unknown_denoiser(tmp_path):
    cfg_path = _write_toml(
        tmp_path,
        '[[restoration.steps]]\nmethod = "denoising"\noptions = { denoiser = "gauss" }\n',
    )
    with pytest.raises(ValueError, match="denoising denoiser must be one of"):
        RestorationConfig().load(cfg_path)


def test_restoration_config_inpainting_defaults(tmp_path):
    cfg_path = _write_toml(tmp_path, '[[restoration.steps]]\nmethod = "inpainting"\n')
    step = _single_step(RestorationConfig().load(cfg_path))
    assert step.method == "inpainting"
    options = step.inpainting_options
    assert isinstance(options, InpaintingConfig)
    assert (
        options.fill,
        options.rev_size,
        options.radius,
        options.cache_factorization,
    ) == ("harmonic", 0.005, 3, False)


def test_restoration_config_inpainting_options(tmp_path):
    cfg_path = _write_toml(
        tmp_path,
        '[[restoration.steps]]\nmethod = "inpainting"\n'
        'options = { fill = "telea", radius = 5, cache_factorization = true }\n',
    )
    options = _single_step(RestorationConfig().load(cfg_path)).inpainting_options
    assert (options.fill, options.radius, options.cache_factorization) == (
        "telea",
        5,
        True,
    )


def test_restoration_config_inpainting_volume_average(tmp_path):
    cfg_path = _write_toml(
        tmp_path,
        '[[restoration.steps]]\nmethod = "inpainting"\n'
        'options = { fill = "volume_average", rev_size = 0.01 }\n',
    )
    options = _single_step(RestorationConfig().load(cfg_path)).inpainting_options
    assert (options.fill, options.rev_size) == ("volume_average", 0.01)


def test_restoration_config_rejects_an_unknown_fill(tmp_path):
    cfg_path = _write_toml(
        tmp_path,
        '[[restoration.steps]]\nmethod = "inpainting"\noptions = { fill = "median" }\n',
    )
    with pytest.raises(ValueError, match="inpainting fill must be one of"):
        RestorationConfig().load(cfg_path)


@pytest.mark.parametrize(
    "content", ['[restoration]\nmethod = "none"\n', "[restoration]"]
)
def test_restoration_config_without_method_has_no_steps(tmp_path, content):
    cfg = RestorationConfig().load(_write_toml(tmp_path, content))
    assert cfg.steps == []


@pytest.mark.parametrize("method", ["unknown_method", "volume_average", "tvd"])
def test_restoration_config_unsupported_method_raises(tmp_path, method):
    """`volume_average` and `tvd` are denoisers of `denoising` since D1b.6 step 4."""
    cfg_path = _write_toml(tmp_path, f'[restoration]\nmethod = "{method}"\n')
    with pytest.raises(NotImplementedError, match="invalid restoration method"):
        RestorationConfig().load(cfg_path)


# ! ---- Steps ----


def test_restoration_config_steps_keep_their_order(tmp_path):
    cfg_path = _write_toml(
        tmp_path,
        """
[[restoration.steps]]
method = "resize"
options = { mode = "scale", scale = 0.2 }

[[restoration.steps]]
method = "denoising"
options = { denoiser = "tvd", weight = 0.3 }

[[restoration.steps]]
method = "resize"
active = false
options = { mode = "target_shape", target_shape = [10, 20] }
""",
    )
    cfg = RestorationConfig().load(cfg_path)

    assert [step.method for step in cfg.steps] == ["resize", "denoising", "resize"]
    assert [step.active for step in cfg.steps] == [True, True, False]
    assert cfg.steps[0].resize_options == ResizeConfig(mode="scale", scale=0.2)
    assert cfg.steps[1].denoising_options.tvd.weight == pytest.approx(0.3)
    assert cfg.steps[2].resize_options.target_shape == (10, 20)


def test_restoration_config_rejects_steps_and_a_single_method(tmp_path):
    cfg_path = _write_toml(
        tmp_path,
        '[restoration]\nmethod = "denoising"\n\n[[restoration.steps]]\nmethod = "resize"\n',
    )
    with pytest.raises(ValueError, match="not both"):
        RestorationConfig().load(cfg_path)


def test_restoration_config_rejects_unknown_step_keys(tmp_path):
    cfg_path = _write_toml(
        tmp_path, '[[restoration.steps]]\nmethod = "resize"\nscale = 0.2\n'
    )
    with pytest.raises(ValueError, match=r"restoration.steps\[0\]: unknown keys"):
        RestorationConfig().load(cfg_path)


def test_restoration_config_rejects_a_step_without_method(tmp_path):
    cfg_path = _write_toml(tmp_path, "[[restoration.steps]]\nactive = true\n")
    with pytest.raises(ValueError, match="needs a 'method'"):
        RestorationConfig().load(cfg_path)


def test_restoration_config_resize_step_needs_its_options(tmp_path):
    cfg_path = _write_toml(tmp_path, '[[restoration.steps]]\nmethod = "resize"\n')
    with pytest.raises(ValueError, match=r"restoration.steps\[0\].options\] mode"):
        RestorationConfig().load(cfg_path)
