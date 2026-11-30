"""The depth of the rig: a constant depth fills the map directly, measurements from a
CSV are interpolated."""

from pathlib import Path

import numpy as np
import pytest

import darsia
from darsia.presets.workflows.config.depth import DepthConfig
from darsia.presets.workflows.setup.setup_depth import setup_depth_map

CONSTANT = 'measurements_mode = "constant"\nconstant_depth = 0.02'


def _config(tmp_path: Path, depth: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(
        f"""
[rig]
dim = 2
width = 2.0
height = 1.0
path = "{(tmp_path / "rig").as_posix()}"

[depth]
depth_map = "{(tmp_path / "depth_map.npz").as_posix()}"
resolution = [4, 6]
{depth}
"""
    )
    return path


def test_constant_depth_needs_no_measurements(tmp_path: Path) -> None:
    depth = DepthConfig().load(_config(tmp_path, CONSTANT))
    assert depth.measurements_mode == "constant"
    assert depth.constant_depth == 0.02
    assert depth.measurements is None


@pytest.mark.parametrize("value", ["", "constant_depth = 0.0", "constant_depth = -1"])
def test_constant_depth_must_be_positive(tmp_path: Path, value: str) -> None:
    path = _config(tmp_path, f'measurements_mode = "constant"\n{value}')
    with pytest.raises(ValueError, match="constant_depth > 0"):
        DepthConfig().load(path)


def test_measurements_are_required_for_a_csv(tmp_path: Path) -> None:
    path = _config(tmp_path, 'measurements_mode = "Load from CSV"')
    with pytest.raises(KeyError, match="measurements"):
        DepthConfig().load(path)


def test_constant_depth_map(tmp_path: Path) -> None:
    setup_depth_map(_config(tmp_path, CONSTANT), key="depth")

    depth_map = darsia.imread(tmp_path / "depth_map.npz")
    assert depth_map.img.shape == (4, 6)
    assert np.all(depth_map.img == 0.02)
    assert depth_map.dimensions == pytest.approx([1.0, 2.0])
    assert (tmp_path / "depth_map.jpg").exists()


def test_measurements_are_interpolated(tmp_path: Path) -> None:
    measurements = tmp_path / "depth.csv"
    rows = [
        f"{x},{y},{0.01 + 0.01 * x}" for x in (0.0, 1.0, 2.0) for y in (0.0, 1.0)
    ]
    measurements.write_text("\n".join(["x,y,depth", *rows]) + "\n")
    depth = (
        'measurements_mode = "Load from CSV"\n'
        f'measurements = "{measurements.as_posix()}"'
    )
    setup_depth_map(_config(tmp_path, depth), key="depth")

    depth_map = darsia.imread(tmp_path / "depth_map.npz")
    assert depth_map.img.shape == (4, 6)
    # Deeper to the right, as the measurements
    assert np.all(np.diff(depth_map.img.mean(axis=0)) > 0)
