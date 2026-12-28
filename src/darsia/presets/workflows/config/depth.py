"""Depth configuration for the setup."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from .utils import _get_key, _get_section_from_toml, _normalize_mode

logger = logging.getLogger(__name__)

_SUPPORTED_MEASUREMENTS_MODES = {"constant", "Load from CSV"}


@dataclass
class DepthConfig:
    """Depth configuration for the setup."""

    measurements_mode: str = field(
        default="Load from CSV",
        metadata={
            "name": "Measurements mode",
            "help": (
                "'constant': a uniform depth, the value below; the depth map is "
                "filled with it directly. 'Load from CSV': depth measurements in the "
                "file below, interpolated onto the rig."
            ),
            "options": ["constant", "Load from CSV"],
        },
    )
    """Depth mode: 'constant' or 'Load from CSV'."""
    constant_depth: float = field(
        default=0.0,
        metadata={
            "name": "Constant depth (m)",
            "help": "Uniform depth in meters (greater than 0).",
            "depends_on": {"field": "measurements_mode", "value": "constant"},
        },
    )
    """Constant depth in meters (measurements_mode='constant' only)."""
    measurements: Path | None = field(
        default=None,
        metadata={
            "name": "Measurements",
            "help": (
                "CSV file with the depth measurements (columns x, y, depth; "
                "coordinates in meters)."
            ),
            "table_viewer": "csv",
            "depends_on": {"field": "measurements_mode", "value": "Load from CSV"},
        },
    )
    """CSV file with the depth measurements (measurements_mode='Load from CSV')."""
    depth_map: Path | None = field(
        default=None,
        metadata={
            "name": "Depth map",
            "help": (
                "Path to the depth map file. If left empty, computed automatically "
                "as <results>/setup/depth/depth_map.npz."
            ),
            "hidden": True,
        },
    )
    """Path to the depth map file. Computed under `results` if not given."""
    target_resolution: tuple[int, int] = field(
        default=(20, 20),
        metadata={
            "name": "Depth map resolution",
            "help": (
                "Pixel resolution (height, width) of the depth map, onto which the "
                "measurements are interpolated."
            ),
            "depends_on": {"field": "measurements_mode", "value": "Load from CSV"},
            "toml_key": "resolution",
        },
    )
    """Pixel resolution (height, width) of the depth map (TOML key `resolution`)."""

    def load(self, path: Path, results: Path | None = None) -> "DepthConfig":
        """Load depth config from a toml file from [section]."""
        sec = _get_section_from_toml(path, "depth")
        self.measurements_mode = _normalize_mode(
            sec.get("measurements_mode", "Load from CSV"),
            _SUPPORTED_MEASUREMENTS_MODES,
            key="[depth].measurements_mode",
        )
        if self.measurements_mode == "constant":
            self.constant_depth = float(sec.get("constant_depth", 0.0))
            if self.constant_depth <= 0:
                raise ValueError(
                    "[depth] measurements_mode = 'constant' requires constant_depth "
                    "> 0 (in meters)."
                )
            self.measurements = None
        else:
            self.measurements = _get_key(sec, "measurements", required=True, type_=Path)

        default_depth_map = (
            results / "setup" / "depth" / "depth_map.npz" if results else None
        )
        self.depth_map = _get_key(
            sec, "depth_map", default=default_depth_map, required=False, type_=Path
        )
        assert self.depth_map is not None, "results is required if depth_map is not set"
        self.target_resolution = _get_key(
            sec, "resolution", default=(20, 20), required=False, type_=tuple
        )
        return self

    def error(self):
        raise ValueError("Use [depth] in the config file to load depth.")
