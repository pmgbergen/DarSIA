"""Template for segmentation analysis."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from pathlib import Path

from darsia.presets.workflows.analysis.analysis_context import (
    AnalysisContext,
    infer_require_color_to_mass_from_config,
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
)
from darsia.presets.workflows.analysis.streaming import publish_stream_images
from darsia.presets.workflows.config.physics import check_fluid_modes
from darsia.presets.workflows.mode_resolution import mode_requires_color_to_mass
from darsia.presets.workflows.results_folder import analysis_folder
from darsia.presets.workflows.rig import Rig
from darsia.presets.workflows.segmentation_contours import SegmentationContours
from darsia.utils.augmented_plotting import stretch_channels

logger = logging.getLogger(__name__)


def analysis_segmentation_from_context(
    ctx: AnalysisContext,
    show: bool = False,
    stream_callback: Callable[[dict[str, bytes] | None], None] | None = None,
    progress_callback: Callable[[AnalysisProgressEvent], None] | None = None,
) -> None:
    """Segmentation analysis using pre-prepared context.

    Parameters
    ----------
    ctx : AnalysisContext
        Pre-prepared analysis context with color_to_mass_analysis initialized.
    show : bool
        Whether to show the images.
    stream_callback : Callable[[dict[str, bytes] | None], None] | None
        Optional callback receiving streamed segmentation previews.
    """
    assert ctx.config.analysis is not None
    assert ctx.config.analysis.segmentation is not None

    fluidflower = ctx.fluidflower
    experiment = ctx.experiment

    # Extract segmentation config (asserted not None above)
    segmentation_config = ctx.config.analysis.segmentation
    check_fluid_modes(
        ctx.config,
        "Segmentation",
        {
            f"analysis.segmentation.config.{name}.mode": cfg.mode
            for name, cfg in segmentation_config.config.items()
        },
    )

    # Select image paths based on segmentation config's data_selection
    image_paths = select_image_paths(
        ctx.config,
        experiment,
        all=False,
        sub_config=segmentation_config,
    )
    modes = [
        cfg.mode for cfg in segmentation_config.config.values() if cfg.mode is not None
    ]
    requires_color_to_mass = any(mode_requires_color_to_mass(mode) for mode in modes)
    if requires_color_to_mass and ctx.color_to_mass_analysis is None:
        raise ValueError(
            "Segmentation config uses color-to-mass modes, but color-to-mass analysis "
            "is not initialized."
        )
    color_to_mass_analysis = ctx.color_to_mass_analysis

    # Respect this consumer's expert-knowledge toggle. Not restored afterwards,
    # so if color_to_mass_analysis/ctx are shared with other analysis types in one
    # run (--all path), disabling here can leak into the next consumer - acceptable
    # known limitation.
    if not segmentation_config.expert_knowledge:
        if color_to_mass_analysis is not None:
            color_to_mass_analysis.expert_knowledge_adapter = None
        ctx.expert_knowledge_adapter = None

    # ! ---- CONTOUR PLOTTING ----
    segmentation_contours = SegmentationContours(segmentation_config.config)
    requested_modes = segmentation_contours.requested_modes()
    need_rescaled = requires_rescaled_modes(requested_modes)
    if need_rescaled:
        check_rescaling_possible(
            getattr(color_to_mass_analysis, "fluid_model", None),
            experiment.injection_protocol,
            "Segmentation",
        )
    exporter = ImageExportFormats(ctx.config, segmentation_config.formats or ["jpg"])

    # Loop over images and analyze
    step_started_at = time.monotonic()
    image_total = len(image_paths)

    # Random shuffle for faster preview of analysis.
    if ctx.config.options and ctx.config.options.analysis.random_traverse:
        random.shuffle(image_paths)

    for image_index, path in enumerate(image_paths, start=1):
        # Free the previous image before reading the next one
        img = mass_analysis_result = scalar_products = contour_image = None
        image_started_at = time.monotonic()
        # Extract color signal and assign mass
        try:
            img = fluidflower.read(path, native=True)
        except Exception as e:
            logger.error(f"Failed to read image '{path}': {e!r}", exc_info=True)
            continue
        mass_analysis_result = (
            color_to_mass_analysis(img) if requires_color_to_mass else None
        )
        scalar_products = {}
        if mass_analysis_result is not None:
            scalar_kwargs = {}
            if need_rescaled:
                fluid_model = None
                if hasattr(color_to_mass_analysis, "fluid_model"):
                    fluid_model = color_to_mass_analysis.fluid_model
                scalar_kwargs = {
                    "geometry": fluidflower.geometry,
                    "injection_protocol": experiment.injection_protocol,
                    "fluid_model": fluid_model,
                    "date": img.date,
                }
            scalar_products, _ = analysis_scalar_products(
                mass_analysis_result=mass_analysis_result,
                requested_modes=requested_modes,
                expert_knowledge_adapter=ctx.expert_knowledge_adapter,
                **scalar_kwargs,
            )

        # Produce contour images
        contour_image = segmentation_contours(
            img,
            background=(
                stretch_channels(img.as_float())
                if segmentation_config.filter_background
                else None
            ),
            scalar_products=scalar_products,
            mass_analysis_result=mass_analysis_result,
            color_embedding_registry=getattr(ctx.config, "color", None),
            color_embedding_runtime=getattr(ctx, "color_embedding_runtime", None),
            restoration=getattr(ctx, "restoration", None),
        )

        if show:
            contour_image.show(
                title=f"Contours for {path.stem} | {img.time} seconds", delay=False
            )

        exporter.export_image(
            contour_image,
            analysis_folder(ctx.config.data.results, "segmentation"),
            path.stem,
            supported_types={"jpg", "png"},
        )

        publish_stream_images(
            stream_callback=stream_callback,
            image_payload={"segmentation": contour_image},
            logger=logger,
            error_message=f"Failed to stream segmentation preview for image '{path}'.",
        )
        publish_image_progress(
            progress_callback,
            step="segmentation",
            image_path=str(path.resolve()),
            image_index=image_index,
            image_total=image_total,
            image_duration_s=time.monotonic() - image_started_at,
            step_elapsed_s=time.monotonic() - step_started_at,
            image_datetime=(
                img.date.isoformat() if getattr(img, "date", None) else None
            ),
        )


def analysis_segmentation(
    cls: type[Rig],
    path: Path | list[Path],
    show: bool = False,
    all: bool = False,
    stream_callback: Callable[[dict[str, bytes] | None], None] | None = None,
):
    """Segmentation analysis (standalone entry point).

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
    stream_callback : Callable[[dict[str, bytes] | None], None] | None
        Optional callback receiving streamed segmentation previews.
    """
    ctx = prepare_analysis_context(
        cls=cls,
        path=path,
        all=all,
        require_color_to_mass=infer_require_color_to_mass_from_config(
            path,
            include_segmentation=True,
        ),
    )
    analysis_segmentation_from_context(
        ctx,
        show=show,
        stream_callback=stream_callback,
    )
