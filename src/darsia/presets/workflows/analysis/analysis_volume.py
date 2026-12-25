"""Template for color signal analysis."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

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
from darsia.presets.workflows.analysis.streaming import publish_stream_images
from darsia.presets.workflows.config.analysis import AnalysisVolumeConfig
from darsia.presets.workflows.results_folder import (
    INTEGRATED_VOLUME,
    field_map_folder,
    sparse_data_csv,
)
from darsia.presets.workflows.rig import Rig

logger = logging.getLogger(__name__)


def analysis_volume_from_context(
    ctx: AnalysisContext,
    show: bool = False,
    stream_callback: Callable[[dict[str, bytes] | None], None] | None = None,
    progress_callback: Callable[[AnalysisProgressEvent], None] | None = None,
) -> None:
    """Volume analysis using pre-prepared context.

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
    fluidflower = ctx.fluidflower
    experiment = ctx.experiment
    color_to_mass_analysis = ctx.color_to_mass_analysis

    # ! ---- ENSURE VOLUME CONFIGURATION ----
    if config.analysis.volume is None:
        config.analysis.volume = AnalysisVolumeConfig().load(
            sec={"volume": {}},
            results=config.data.results,
            roi_registry=config.roi_registry,
        )

    # Respect this consumer's expert-knowledge toggle. Not restored afterwards,
    # so if color_to_mass_analysis/ctx are shared with other analysis types in one
    # run (--all path), disabling here can leak into the next consumer - acceptable
    # known limitation.
    if not config.analysis.volume.expert_knowledge:
        color_to_mass_analysis.expert_knowledge_adapter = None
        ctx.expert_knowledge_adapter = None

    # Select image paths based on volume config's data_selection
    image_paths = select_image_paths(
        config,
        experiment,
        all=False,
        sub_config=config.analysis.volume,
    )

    # Resolve ROI registry keys to actual ROI configs
    resolved_roi = config.roi_registry.resolve_rois(config.analysis.volume.roi)

    # ! ---- GEOMETRY FOR INTEGRATION ----
    geometry = {}
    geometry.update(
        {
            roi_config.name: fluidflower.geometry.subregion(roi_config.roi)
            for roi_config in resolved_roi.values()
        }
    )

    # A single-phase fluid (tracer) has no gas: no gas products or columns, and the
    # volume (in m3) is the integrated aqueous concentration; the unit is in the names.
    has_gas = getattr(color_to_mass_analysis, "has_gas", True)
    unit = "" if has_gas else "_m3"

    # Initialize DataFrame for storing integrated masses
    detected_cols = [
        f"{roi_config.name}_detected_volume{unit}"
        for roi_config in resolved_roi.values()
    ]
    detected_cols_g = (
        [f"{roi_config.name}_detected_volume_g" for roi_config in resolved_roi.values()]
        if has_gas
        else []
    )
    detected_cols_aq = (
        [
            f"{roi_config.name}_detected_volume_aq"
            for roi_config in resolved_roi.values()
        ]
        if has_gas
        else []
    )
    # The injected volume is only known for an injection protocol with a volumetric
    # rate; an experiment without injection has none.
    injection_protocol = experiment.injection_protocol
    has_exact_volume = injection_protocol is not None and injection_protocol.has_volume
    exact_cols = (
        [
            f"{roi_config.name}_exact_volume{unit}"
            for roi_config in resolved_roi.values()
        ]
        if has_exact_volume
        else []
    )
    columns = (
        ["time", "datetime", "stem"]
        + exact_cols
        + detected_cols
        + detected_cols_g
        + detected_cols_aq
    )
    volume_df = pd.DataFrame(columns=columns)
    csv_path = sparse_data_csv(config.data.results, INTEGRATED_VOLUME)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Storing and plotting
    folder_saturation_g = field_map_folder(config.data.results, "saturation_g")
    folder_concentration_aq = field_map_folder(config.data.results, "concentration_aq")
    if has_gas:
        folder_saturation_g.mkdir(parents=True, exist_ok=True)
    folder_concentration_aq.mkdir(parents=True, exist_ok=True)
    exporter = ImageExportFormats(config, config.analysis.volume.formats or ["npz"])

    # Live preview: colormap of the exports; saturations and concentration are
    # fractions in [0, 1] (as the exports assume), fixed so frames are comparable.
    stream_cmap = exporter.preview_cmap()
    stream_value_ranges = {
        key: (0.0, 1.0) for key in ("concentration_aq", "saturation_g", "saturation_aq")
    }

    # ! ---- ANALYSIS ----

    # Loop over images and analyze
    step_started_at = time.monotonic()
    image_total = len(image_paths)

    # Random shuffle for faster preview of analysis.
    if ctx.config.options and ctx.config.options.analysis.random_traverse:
        random.shuffle(image_paths)

    for image_index, path in enumerate(image_paths, start=1):
        # Free the previous image before reading the next one
        img = mass_analysis_result = concentration_aq = None
        saturation_g = saturation_aq = stream_payload = None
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

        # Fetch results
        concentration_aq = mass_analysis_result.concentration_aq
        if has_gas:
            saturation_g = mass_analysis_result.saturation_g
            saturation_aq = concentration_aq.copy()
            saturation_aq.img *= 1 - saturation_g.img

        # Store coarse data to disk
        if has_gas:
            exporter.export_image(
                saturation_g,
                folder_saturation_g,
                path.stem,
                supported_types={"jpg", "png", "npz", "npy", "csv"},
            )
        exporter.export_image(
            concentration_aq,
            folder_concentration_aq,
            path.stem,
            supported_types={"jpg", "png", "npz", "npy", "csv"},
        )

        # Prepare row data for DataFrame
        row_data = {"time": image_time, "datetime": img.date, "stem": path.stem}

        # Compute exact mass in ROIs and add to row data
        for roi_config in resolved_roi.values():
            key = roi_config.name
            roi = roi_config.roi

            # Integrate over chosen roi
            if has_gas:
                volume_g_roi = geometry[key].integrate(saturation_g.subregion(roi))
                volume_aq_roi = geometry[key].integrate(saturation_aq.subregion(roi))
                volume_roi = volume_g_roi + volume_aq_roi
            else:
                volume_roi = geometry[key].integrate(concentration_aq.subregion(roi))

            # Store
            if has_exact_volume:
                row_data[f"{key}_exact_volume{unit}"] = (
                    injection_protocol.injected_volume(date=img.date, roi=roi)
                )
            row_data[f"{key}_detected_volume{unit}"] = volume_roi
            if has_gas:
                row_data[f"{key}_detected_volume_g"] = volume_g_roi
                row_data[f"{key}_detected_volume_aq"] = volume_aq_roi

        # Add row to DataFrame using pd.concat for better performance
        new_row = pd.DataFrame([row_data])
        volume_df = pd.concat([volume_df, new_row], ignore_index=True)

        # Save DataFrame to CSV after each image analysis
        volume_df.to_csv(csv_path, index=False)
        logger.info(f"Processed {path.stem} at time {image_time}")

        # Log the current analysis results
        for roi_config in resolved_roi.values():
            key = roi_config.name
            detected = row_data[f"{key}_detected_volume{unit}"]
            if not has_gas:
                logger.info(f"  {key}: detected = {detected:.6e} m3")
                continue
            detected_g = row_data[f"{key}_detected_volume_g"]
            detected_aq = row_data[f"{key}_detected_volume_aq"]
            logger.info(
                f"""  {key}: detected = {detected:.6f}, """
                f"""detected_g={detected_g:.6f}, """
                f"""detected_aq={detected_aq:.6f}"""
            )

        if show:
            import matplotlib.pyplot as plt

            img.show(title=f"Image at {path.stem}", delay=True)
            if has_gas:
                saturation_g.show(title=f"Saturation_g at {path.stem}", delay=True)
            concentration_aq.show(title=f"Concentration_aq at {path.stem}", delay=True)
            plt.show()

        stream_payload = {
            "volume_source_image": img,
            "concentration_aq": concentration_aq,
        }
        if has_gas:
            stream_payload["saturation_g"] = saturation_g
            stream_payload["saturation_aq"] = saturation_aq
        publish_stream_images(
            stream_callback=stream_callback,
            image_payload=stream_payload,
            logger=logger,
            error_message=f"Failed to stream volume previews for image '{path}'.",
            cmap=stream_cmap,
            value_ranges=stream_value_ranges,
        )
        publish_image_progress(
            progress_callback,
            step="volume",
            image_path=str(path.resolve()),
            image_index=image_index,
            image_total=image_total,
            image_duration_s=time.monotonic() - image_started_at,
            step_elapsed_s=time.monotonic() - step_started_at,
            image_datetime=(
                img.date.isoformat() if getattr(img, "date", None) else None
            ),
        )


def analysis_volume(
    cls: type[Rig],
    path: Path,
    all: bool = False,
    show: bool = False,
    stream_callback: Callable[[dict[str, bytes] | None], None] | None = None,
):
    """Volume analysis (standalone entry point).

    Parameters
    ----------
    cls : type[Rig]
        Rig class.
    path : Path
        Path to config file.
    all : bool
        Whether to use all images.
    show : bool
        Whether to show the images.
    """
    ctx = prepare_analysis_context(
        cls=cls,
        path=path,
        all=all,
        require_color_to_mass=True,
    )
    analysis_volume_from_context(ctx, show=show, stream_callback=stream_callback)
