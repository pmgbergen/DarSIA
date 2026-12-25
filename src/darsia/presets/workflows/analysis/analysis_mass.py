"""Template for mass analysis."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

import darsia
from darsia.presets.workflows.analysis.analysis_context import (
    AnalysisContext,
    prepare_analysis_context,
    select_image_paths,
)
from darsia.presets.workflows.analysis.image_export_formats import ImageExportFormats
from darsia.presets.workflows.analysis.progress import (
    AnalysisProgressEvent,
    publish_image_progress,
)
from darsia.presets.workflows.analysis.scalar_products import (
    analysis_scalar_products,
    check_rescaling_possible,
    requires_rescaled_modes,
    rescale_basis,
)
from darsia.presets.workflows.analysis.streaming import publish_stream_images
from darsia.presets.workflows.config.analysis import (
    SUPPORTED_ANALYSIS_MASS_EXPORT_MODES,
)
from darsia.presets.workflows.config.physics import check_fluid_modes
from darsia.presets.workflows.results_folder import (
    DEFAULT_MASS_FORMATS,
    INTEGRATED_MASS,
    field_map_folder,
    sparse_data_csv,
)
from darsia.presets.workflows.rig import Rig

logger = logging.getLogger(__name__)

_DEFAULT_MASS_EXPORT_MODES = ["mass"]


def _safe_finite_max(name: str, values: np.ndarray) -> float:
    """Return max finite value and fail with clear error for all-NaN arrays."""
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError(
            f"Cannot determine scalar export vmax: '{name}' contains no finite values."
        )
    return float(np.max(finite))


def _save_scalar_image_artifacts(
    image: darsia.Image,
    folder: Path,
    stem: str,
    exporter: ImageExportFormats,
    quality: int = 50,
    scalar_write_kwargs: dict[str, float] | None = None,
) -> None:
    """Store scalar image in configured analysis export formats."""
    exporter.export_image(
        image,
        folder,
        stem,
        supported_types={"jpg", "png", "npz", "npy", "csv"},
        jpg_quality=quality,
        scalar_write_kwargs=scalar_write_kwargs,
    )


def analysis_mass_from_context(
    ctx: AnalysisContext,
    show: bool = False,
    stream_callback: Callable[[dict[str, bytes] | None], None] | None = None,
    progress_callback: Callable[[AnalysisProgressEvent], None] | None = None,
) -> None:
    """Mass analysis using pre-prepared context.

    Parameters
    ----------
    ctx : AnalysisContext
        Pre-prepared analysis context with color_to_mass_analysis initialized.
    show : bool
        Whether to show the images.
    """
    assert ctx.config.data is not None
    assert ctx.config.analysis is not None
    assert ctx.color_to_mass_analysis is not None

    config = ctx.config
    experiment = ctx.experiment
    fluidflower = ctx.fluidflower
    color_to_mass_analysis = ctx.color_to_mass_analysis

    # ! ---- ENSURE MASS CONFIGURATION ----
    if config.analysis.mass is None:
        raise ValueError("Mass analysis requires an explicit [analysis.mass] section.")
    check_fluid_modes(
        config,
        "Mass analysis",
        {
            f"analysis.mass.export[{index}]": mode
            for index, mode in enumerate(
                getattr(config.analysis.mass, "export", None) or []
            )
        },
    )

    # Respect this consumer's expert-knowledge toggle. Not restored afterwards,
    # so if color_to_mass_analysis/ctx are shared with other analysis types in one
    # run (--all path), disabling here can leak into the next consumer - acceptable
    # known limitation.
    if not config.analysis.mass.expert_knowledge:
        color_to_mass_analysis.expert_knowledge_adapter = None
        ctx.expert_knowledge_adapter = None

    # Select image paths based on mass config's data_selection
    image_paths = select_image_paths(
        config,
        experiment,
        all=False,
        sub_config=config.analysis.mass,
    )
    if not hasattr(color_to_mass_analysis, "fluid_model"):
        raise AttributeError(
            "Mass rescaling requires 'fluid_model' on color_to_mass_analysis."
        )
    fluid_model = color_to_mass_analysis.fluid_model

    # Resolve ROI registry keys to actual ROI configs
    resolved_roi = config.roi_registry.resolve_rois(config.analysis.mass.roi)

    # ! ---- GEOMETRY FOR INTEGRATION ----
    geometry = {}
    geometry.update(
        {
            roi_config.name: fluidflower.geometry.subregion(roi_config.roi)
            for roi_config in resolved_roi.values()
        }
    )

    # ! ---- ANALYSIS ----

    # Plotting
    raw_export_modes = getattr(config.analysis.mass, "export", None)
    export_modes = (
        _DEFAULT_MASS_EXPORT_MODES
        if raw_export_modes is None
        else [
            mode
            for mode in raw_export_modes
            if mode in SUPPORTED_ANALYSIS_MASS_EXPORT_MODES
        ]
    )

    # Without an injection protocol, only the detected amounts: no exact amounts, and
    # no rescaled products (they match the detected amount to the injected one)
    has_injection = experiment.injection_protocol is not None
    if has_injection or requires_rescaled_modes(
        {mode.removeprefix("extensive_") for mode in export_modes}
    ):
        check_rescaling_possible(
            fluid_model, experiment.injection_protocol, "Mass analysis"
        )

    output_folders = {
        mode: field_map_folder(config.data.results, mode)
        for mode in SUPPORTED_ANALYSIS_MASS_EXPORT_MODES
    }
    for mode in export_modes:
        output_folders[mode].mkdir(parents=True, exist_ok=True)

    exporter = ImageExportFormats(
        config, config.analysis.mass.formats or DEFAULT_MASS_FORMATS
    )

    vmax_mass = fluid_model.max_density
    geometry_voxel_size = float(np.prod(np.asarray(fluidflower.geometry.voxel_size)))
    depth = getattr(fluidflower.geometry, "depth", 1.0)
    if hasattr(depth, "img"):
        max_depth = _safe_finite_max("geometry.depth", depth.img)
    else:
        max_depth = _safe_finite_max("geometry.depth", depth)
    vmax_extensive_mass = geometry_voxel_size * max_depth * vmax_mass
    scalar_write_kwargs_by_mode: dict[str, dict[str, float]] = {
        "mass": {"vmin": 0.0, "vmax": vmax_mass},
        "rescaled_mass": {"vmin": 0.0, "vmax": vmax_mass},
        "extensive_mass": {"vmin": 0.0, "vmax": vmax_extensive_mass},
        "extensive_rescaled_mass": {"vmin": 0.0, "vmax": vmax_extensive_mass},
        **{
            f"{prefix}mass_{phase}": {"vmin": 0.0, "vmax": vmax_mass}
            for prefix in ("", "rescaled_")
            for phase in ("g", "aq")
        },
        **{
            f"extensive_{prefix}mass_{phase}": {
                "vmin": 0.0,
                "vmax": vmax_extensive_mass,
            }
            for prefix in ("", "rescaled_")
            for phase in ("g", "aq")
        },
        "saturation_g": {"vmin": 0.0, "vmax": 1.0},
        "rescaled_saturation_g": {"vmin": 0.0, "vmax": 1.0},
        "concentration_aq": {"vmin": 0.0, "vmax": 1.0},
        "rescaled_concentration_aq": {"vmin": 0.0, "vmax": 1.0},
    }

    # Live preview: colormap and fixed value ranges of the exports, so preview colors
    # match the exported images and are comparable across frames. The phase masses
    # are parts of the total mass density and share its bound.
    def _range(mode: str) -> tuple[float, float]:
        kwargs = scalar_write_kwargs_by_mode[mode]
        return kwargs["vmin"], kwargs["vmax"]

    stream_cmap = exporter.preview_cmap()
    rescaled_phase_modes = {
        mode
        for mode in ("rescaled_mass_g", "rescaled_mass_aq")
        if mode in export_modes or f"extensive_{mode}" in export_modes
    }
    stream_value_ranges = {
        "mass_total": _range("mass"),
        "mass_aq": _range("mass"),
        "mass_g": _range("mass"),
        "rescaled_mass": _range("rescaled_mass"),
        "rescaled_concentration_aq": _range("rescaled_concentration_aq"),
        "rescaled_saturation_g": _range("rescaled_saturation_g"),
    }

    # Single-phase fluids (tracer) have no gas phase and are matched to the injected
    # volume: no gas products or columns; the mass columns stay (exact mass = injected
    # volume x model density) and volume columns (in m3) are added.
    volume_basis = rescale_basis(fluid_model) == "volume"
    has_gas = not volume_basis

    # Initialize DataFrame for storing integrated masses
    detected_cols = [
        f"{roi_config.name}_detected_mass" for roi_config in resolved_roi.values()
    ]
    detected_cols_g = (
        [f"{roi_config.name}_detected_mass_g" for roi_config in resolved_roi.values()]
        if has_gas
        else []
    )
    detected_cols_aq = [
        f"{roi_config.name}_detected_mass_aq" for roi_config in resolved_roi.values()
    ]
    # The exact amounts and the rescaling come from the injection protocol
    exact_total_cols = (
        ["exact_mass_total", "detected_mass_total_rescaled", "mass_scaling_factor"]
        if has_injection
        else []
    )
    exact_cols = (
        [f"{roi_config.name}_exact_mass" for roi_config in resolved_roi.values()]
        if has_injection
        else []
    )
    exact_volume_cols = (
        ["exact_volume_total_m3"]
        + [f"{roi_config.name}_exact_volume_m3" for roi_config in resolved_roi.values()]
        if has_injection
        else []
    )
    volume_cols = (
        ["detected_volume_total_m3"]
        + exact_volume_cols
        + [
            f"{roi_config.name}_detected_volume_m3"
            for roi_config in resolved_roi.values()
        ]
        if volume_basis
        else []
    )
    columns = (
        ["time", "datetime", "image_stem", "detected_mass_total"]
        + exact_total_cols
        + exact_cols
        + detected_cols
        + detected_cols_g
        + detected_cols_aq
        + volume_cols
    )
    mass_df = pd.DataFrame(columns=columns)
    # TODO control this path through toml/config.
    csv_path = sparse_data_csv(config.data.results, INTEGRATED_MASS)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Loop over images and analyze
    step_started_at = time.monotonic()
    image_total = len(image_paths)

    # Random shuffle for faster preview of analysis.
    if config.options and config.options.analysis.random_traverse:
        random.shuffle(image_paths)

    for image_index, path in enumerate(image_paths, start=1):
        # Free the previous image before reading the next one
        img = mass_analysis_result = products = rescaled = None
        mass = mass_g = mass_aq = concentration_aq = saturation_g = None
        rescaled_mass = rescaled_concentration_aq = rescaled_saturation_g = None
        export_images = stream_payload = None
        image_started_at = time.monotonic()
        try:
            img = fluidflower.read(path, native=True)
        except Exception as e:
            logger.error(f"Failed to read image '{path}': {e!r}", exc_info=True)
            continue
        # Extract color signal and assign mass
        mass_analysis_result = color_to_mass_analysis(img)

        # Log time
        image_time = mass_analysis_result.time

        products, rescaled = analysis_scalar_products(
            mass_analysis_result=mass_analysis_result,
            requested_modes=(
                {"rescaled_mass", "rescaled_saturation_g", "rescaled_concentration_aq"}
                | rescaled_phase_modes
                if has_injection
                else set()
            ),
            geometry=fluidflower.geometry,
            injection_protocol=experiment.injection_protocol,
            fluid_model=fluid_model,
            date=img.date,
            expert_knowledge_adapter=ctx.expert_knowledge_adapter,
        )
        mass = products["mass_total"]
        mass_aq = products["mass_aq"]
        concentration_aq = products["concentration_aq"]

        # Store data to disk
        export_images: dict[str, darsia.Image] = {
            "mass": mass,
            "concentration_aq": concentration_aq,
            "mass_aq": mass_aq,
        }
        if has_gas:
            mass_g = products["mass_g"]
            saturation_g = products["saturation_g"]
            export_images["saturation_g"] = saturation_g
            export_images["mass_g"] = mass_g
        if has_injection:
            assert rescaled is not None
            rescaled_mass = products["rescaled_mass"]
            rescaled_concentration_aq = products["rescaled_concentration_aq"]
            export_images["rescaled_mass"] = rescaled_mass
            export_images["rescaled_concentration_aq"] = rescaled_concentration_aq
            if has_gas:
                rescaled_saturation_g = products["rescaled_saturation_g"]
                export_images["rescaled_saturation_g"] = rescaled_saturation_g
        for mode in rescaled_phase_modes:
            if mode in products:
                export_images[mode] = products[mode]
        for mode in export_modes:
            if mode.startswith("extensive_"):
                export_images[mode] = fluidflower.geometry.make_extensive(
                    export_images[mode.removeprefix("extensive_")]
                )
        for mode in export_modes:
            _save_scalar_image_artifacts(
                export_images[mode],
                output_folders[mode],
                path.stem,
                exporter=exporter,
                scalar_write_kwargs=scalar_write_kwargs_by_mode.get(mode),
            )

        # Prepare row data for DataFrame
        row_data = {"time": image_time, "datetime": img.date, "image_stem": path.stem}
        # The detected totals integrate the analysis result, as the rescaling does
        row_data["detected_mass_total"] = fluidflower.geometry.integrate(
            mass_analysis_result.mass
        )
        if has_injection:
            row_data["exact_mass_total"] = rescaled.exact_mass_total
            row_data["detected_mass_total_rescaled"] = fluidflower.geometry.integrate(
                rescaled_mass
            )
            row_data["mass_scaling_factor"] = rescaled.mass_scaling_factor
        if volume_basis:
            row_data["detected_volume_total_m3"] = float(
                fluidflower.geometry.integrate(mass_analysis_result.concentration_aq)
            )
            if has_injection:
                row_data["exact_volume_total_m3"] = rescaled.exact_volume_total

        # Exact and detected amounts in the ROIs
        for roi_config in resolved_roi.values():
            key = roi_config.name
            roi = roi_config.roi
            # Fetch exact mass from injection protocol; for a volume basis the mass is
            # the injected volume times the density of the fluid model
            if has_injection:
                if volume_basis:
                    exact_volume_roi = experiment.injection_protocol.injected_volume(
                        date=img.date, roi=roi
                    )
                    row_data[f"{key}_exact_volume_m3"] = exact_volume_roi
                    row_data[f"{key}_exact_mass"] = exact_volume_roi * fluid_model.scale
                else:
                    row_data[f"{key}_exact_mass"] = (
                        experiment.injection_protocol.injected_mass(
                            date=img.date, roi=roi
                        )
                    )
            if volume_basis:
                row_data[f"{key}_detected_volume_m3"] = geometry[key].integrate(
                    concentration_aq.subregion(roi)
                )

            # Integrate over chosen roi
            mass_roi = geometry[key].integrate(mass.subregion(roi))
            mass_aq_roi = geometry[key].integrate(mass_aq.subregion(roi))

            # Store
            row_data[f"{key}_detected_mass"] = mass_roi
            if has_gas:
                row_data[f"{key}_detected_mass_g"] = geometry[key].integrate(
                    mass_g.subregion(roi)
                )
            row_data[f"{key}_detected_mass_aq"] = mass_aq_roi

        # Add row to DataFrame using pd.concat for better performance
        new_row = pd.DataFrame([row_data])
        mass_df = pd.concat([mass_df, new_row], ignore_index=True)

        # Sort by time to ensure chronological order
        mass_df.sort_values(by="time", inplace=True)

        # Save DataFrame to CSV after each image analysis
        mass_df.to_csv(csv_path, index=False)  # Log the current analysis results
        logger.info(f"Processed {path.stem} at time {image_time}")

        if has_injection:
            for roi_config in resolved_roi.values():
                key = roi_config.name
                exact = row_data[f"{key}_exact_mass"]
                detected = row_data[f"{key}_detected_mass"]
                error = (detected - exact) / max(exact, 1e-8) if exact else 0
                logger.info(
                    f"  {key}: detected={detected:.6f}, exact={exact:.6f}, "
                    f"error={error:.2%}"
                )

        if show:
            import matplotlib.pyplot as plt

            img.show(title=f"Image at {path.stem}", delay=True)
            mass.show(title=f"Mass at {path.stem}", delay=True)
            if has_gas:
                mass_g.show(title=f"Mass G at {path.stem}", delay=True)
            mass_aq.show(title=f"Mass AQ at {path.stem}", delay=True)
            plt.show()

        stream_payload = {
            "mass_source_image": img,
            "mass_total": mass,
            "mass_aq": mass_aq,
        }
        if has_injection:
            stream_payload["rescaled_mass"] = rescaled_mass
            stream_payload["rescaled_concentration_aq"] = rescaled_concentration_aq
        if has_gas:
            stream_payload["mass_g"] = mass_g
            if has_injection:
                stream_payload["rescaled_saturation_g"] = rescaled_saturation_g
        publish_stream_images(
            stream_callback=stream_callback,
            image_payload=stream_payload,
            logger=logger,
            error_message=f"Failed to stream mass previews for image '{path}'.",
            cmap=stream_cmap,
            value_ranges=stream_value_ranges,
        )
        publish_image_progress(
            progress_callback,
            step="mass",
            image_path=str(path.resolve()),
            image_index=image_index,
            image_total=image_total,
            image_duration_s=time.monotonic() - image_started_at,
            step_elapsed_s=time.monotonic() - step_started_at,
            image_datetime=(
                img.date.isoformat() if getattr(img, "date", None) else None
            ),
        )


def analysis_mass(
    cls: type[Rig],
    path: Path | list[Path],
    show: bool = False,
    all: bool = False,
    stream_callback: Callable[[dict[str, bytes] | None], None] | None = None,
):
    """Mass analysis (standalone entry point).

    Parameters
    ----------
    cls : type[Rig]
        Rig class.
    path : Path | list[Path]
        Path or list of paths to config files.
    show : bool
        Whether to show the images.
    all : bool
        Whether to use all images.
    """
    ctx = prepare_analysis_context(
        cls=cls,
        path=path,
        all=all,
        require_color_to_mass=True,
    )
    analysis_mass_from_context(ctx, show=show, stream_callback=stream_callback)
