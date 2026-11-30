"""Standard workflow step for depth: the depth map of the rig."""

import logging
from pathlib import Path

import numpy as np

import darsia
from darsia.presets.workflows.config.fluidflower_config import FluidFlowerConfig
from darsia.presets.workflows.config.sections import (
    list_required_sections,
    required_sections,
)
from darsia.presets.workflows.setup.illustrations import save_scalar_map_illustration

logger = logging.getLogger(__name__)


@required_sections("depth", "rig")
def setup_depth_map(path: Path | list[Path], key="mean", show: bool = False) -> None:
    """Set up the depth map of the rig.

    In mode 'constant', the map is filled with `[depth] constant_depth`. In mode
    'Load from CSV', the measurements are interpolated onto the map (RBF).

    NOTE: This function stores the depth map in npz format according to the
    specifications in the config file.

    Parameters
    ----------
    path : Path | list[Path]
        Path to configuration file (needs to comply with FluidFlowerConfig).
    key : str, optional
        Column identifier in the csv file to use for interpolation (default: "mean").
    show : bool
        Whether to show the resulting depth map.
    """
    logger.info("[92mSetting up depth map...[0m")

    # ! ---- READ CONFIG ---- ! #
    config = FluidFlowerConfig(path, require_data=False, require_results=False)
    config.check(*list_required_sections(setup_depth_map))

    # Mypy type checking
    for c in [
        config.depth,
        config.rig,
    ]:
        assert c is not None

    if config.depth.measurements_mode == "constant":
        depth_map = darsia.Image(
            img=np.full(config.depth.target_resolution, config.depth.constant_depth),
            width=config.rig.width,
            height=config.rig.height,
            scalar=True,
            space_dim=config.rig.dim,
        )
    else:
        # Convert to depth map by interpolation
        proxy_image = darsia.Image(
            img=np.zeros(config.depth.target_resolution),
            width=config.rig.width,
            height=config.rig.height,
            scalar=True,
            space_dim=config.rig.dim,
        )
        depth_map = darsia.interpolate_to_image_from_csv(
            csv_file=config.depth.measurements,
            key=key,
            image=proxy_image,
            method="rbf",
        )
    depth_map_path = config.depth.depth_map.with_suffix(".npz")
    depth_map.save(depth_map_path)
    save_scalar_map_illustration(
        depth_map.img,
        config.depth.depth_map.with_suffix(".jpg"),
        title="Depth map",
        colorbar_label="Depth",
    )

    if show:
        depth_map.show(title="Depth map")
