"""Factory for building restoration objects from workflow configuration."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

import darsia
from darsia.presets.workflows.config.restoration import (
    DenoisingConfig,
    InpaintingConfig,
    MedianConfig,
    RestorationConfig,
    RestorationStepConfig,
    TVDConfig,
    VolumeAveragingConfig,
)

if TYPE_CHECKING:
    from darsia.presets.workflows.processing.image_porosity import ImagePorosity
    from darsia.presets.workflows.rig import Rig

logger = logging.getLogger(__name__)


class RestorationSteps(darsia.CombinedModel):
    """Restoration steps applied in order, and the grid of their result."""

    def __init__(self, models: list, grid: darsia.Image) -> None:
        """
        Parameters
        ----------
        models : list
            Models of the steps, in the order of application.
        grid : darsia.Image
            Image on the grid of the restored images: the rig baseline after the
            resize steps (the baseline itself without them).

        """
        super().__init__(models)
        self.grid = grid
        """Image on the grid of the restored images."""


def _not_boolean_porosity(
    image_porosity: "ImagePorosity | None", grid: darsia.Image
) -> np.ndarray:
    """Every pixel outside the boolean porosity, on the grid: the pixels an inpainting
    step fills."""
    boolean_porosity = _required(image_porosity).boolean_on(grid)
    return ~boolean_porosity.img.astype(bool)


def _required(image_porosity: "ImagePorosity | None") -> "ImagePorosity":
    if image_porosity is None:
        raise ValueError(
            "This restoration uses the image porosity, but none was given to "
            "build_restoration."
        )
    return image_porosity


def build_restoration(
    restoration_config: RestorationConfig | None,
    fluidflower: "Rig",
    image_porosity: "ImagePorosity | None" = None,
) -> RestorationSteps | None:
    """Build the restoration from configuration.

    The steps are built in order. A resize step changes the grid; the rig data of
    later steps (porosity, masks, REV size in pixels) is taken on the new grid.

    Parameters
    ----------
    restoration_config : RestorationConfig | None
        Parsed restoration configuration, or None if no
        restoration section was present in the config file.
    fluidflower : 'Rig'
        The loaded rig instance (provides the baseline and inner labels).
    image_porosity : ImagePorosity, optional
        Stored image porosity (`processing.image_porosity.load_image_porosity`),
        read only if a step uses it.

    Returns
    -------
    RestorationSteps or None
        The active steps and the grid of their result, or None without active steps.

    """
    if restoration_config is None:
        logger.info(
            "No restoration configuration found. "
            "See in the template config file for options under [restoration]. "
            "Proceeding without restoration."
        )
        return None

    steps = [step for step in restoration_config.steps if step.active]
    if len(steps) == 0:
        return None
    _warn_on_resize_before_porosity(steps)

    grid = fluidflower.baseline
    models = []
    for step in steps:
        model, grid = _build_step(step, fluidflower, grid, image_porosity)
        models.append(model)
    return RestorationSteps(models, grid)


def _uses_porosity(step: RestorationStepConfig) -> bool:
    """Whether a step weights the signal by the image porosity or fills outside it."""
    if step.method == "inpainting":
        return True
    if step.method == "denoising":
        denoising = step.denoising_options or DenoisingConfig()
        if denoising.denoiser == "volume_average":
            volume_average = denoising.volume_average or VolumeAveragingConfig()
            return volume_average.weight != "none"
        if denoising.denoiser == "median":
            return (denoising.median or MedianConfig()).weight != "none"
        return isinstance((denoising.tvd or TVDConfig()).weight, str)
    return False


def _warn_on_resize_before_porosity(steps: list[RestorationStepConfig]) -> None:
    """Warn if a resize step comes before a step that uses the image porosity.

    The resize averages the signal by area, grains and pores alike; the porosity of a
    later step cannot take the grains out again.

    """
    methods = [step.method for step in steps]
    if "resize" not in methods:
        return
    later = steps[methods.index("resize") + 1 :]
    weighted = [step.method for step in later if _uses_porosity(step)]
    if weighted:
        logger.warning(
            f"[restoration]: a resize step comes before steps that use the image "
            f"porosity ({', '.join(weighted)}). The resize averages grains and pores "
            "alike, so the grains stay in the signal; to keep them out, move the "
            "resize after these steps."
        )


def _build_step(
    step: RestorationStepConfig,
    fluidflower: "Rig",
    grid: darsia.Image,
    image_porosity: "ImagePorosity | None" = None,
) -> tuple:
    """Model of one step on a grid, and the grid of its result."""
    if step.method == "resize":
        resize = step.resize_options
        if resize is None:
            raise ValueError("A resize step needs options (scale or target_shape).")
        if resize.mode == "scale":
            model = darsia.Resize(
                fx=resize.scale, fy=resize.scale, interpolation="inter_area"
            )
        else:
            model = darsia.Resize(shape=resize.target_shape, interpolation="inter_area")
        return model, model(grid)

    if step.method == "denoising":
        denoising = step.denoising_options or DenoisingConfig()
        if denoising.denoiser == "volume_average":
            volume_average = denoising.volume_average or VolumeAveragingConfig()
            return _volume_average(volume_average, grid, image_porosity), grid
        if denoising.denoiser == "median":
            median = denoising.median or MedianConfig()
            return _median(median, grid, image_porosity), grid
        return _tvd(denoising.tvd or TVDConfig(), grid, image_porosity), grid

    if step.method == "inpainting":
        inpainting = step.inpainting_options or InpaintingConfig()
        # The pores are the data: the fill always acts outside the boolean porosity.
        mask = _not_boolean_porosity(image_porosity, grid)
        fills = {
            # The holes-only average: only the pores inform it.
            "volume_average": lambda: darsia.VolumeAveraging(
                rev=darsia.REV(size=inpainting.rev_size, img=grid),
                weight=~mask,
                mask=mask,
            ),
            # The holes-only median: the median of the pores of the REV.
            "median": lambda: darsia.Median(
                rev=darsia.REV(size=inpainting.rev_size, img=grid),
                weight=~mask,
                mask=mask,
            ),
            "harmonic": lambda: darsia.HarmonicInpainting(
                mask, cache_factorization=inpainting.cache_factorization
            ),
            "telea": lambda: darsia.TeleaInpainting(mask, radius=inpainting.radius),
            "navier_stokes": lambda: darsia.NavierStokesInpainting(
                mask, radius=inpainting.radius
            ),
            "biharmonic": lambda: darsia.BiharmonicInpainting(mask),
        }
        return fills[inpainting.fill](), grid

    raise NotImplementedError(f"Unknown restoration method {step.method!r}.")


def _volume_average(
    options: VolumeAveragingConfig,
    grid: darsia.Image,
    image_porosity: "ImagePorosity | None",
) -> darsia.VolumeAveraging:
    """The volume average of a denoising step, on a grid."""
    if options.weight == "image_porosity":
        # Read only by the average, so the stored image porosity is not copied.
        weight = _required(image_porosity).map_on(grid)
    elif options.weight == "boolean_porosity":
        # Boolean: no float copy of the frame (the kernels take it as 0 and 1).
        weight = _required(image_porosity).boolean_on(grid).img.astype(bool)
    else:
        # Unit weight: every pixel counts, without an array of ones.
        weight = None
    return darsia.VolumeAveraging(
        rev=darsia.REV(size=options.rev_size, img=grid), weight=weight
    )


def _median(
    options: MedianConfig,
    grid: darsia.Image,
    image_porosity: "ImagePorosity | None",
) -> darsia.Median:
    """The median of a denoising step, on a grid."""
    weight = None
    if options.weight == "boolean_porosity":
        weight = _required(image_porosity).boolean_on(grid).img.astype(bool)
    return darsia.Median(rev=darsia.REV(size=options.rev_size, img=grid), weight=weight)


def _tvd(
    options: TVDConfig,
    grid: darsia.Image,
    image_porosity: "ImagePorosity | None",
) -> darsia.TVD:
    """The TVD of a denoising step, on a grid."""
    # Resolve porosity-based weight strings to actual arrays, forcing
    # "heterogeneous bregman" as the TVD method in those cases.
    tvd_method = options.method
    if isinstance(options.weight, str):
        if options.weight == "image_porosity":
            weight = _required(image_porosity).map_on(grid)
        elif options.weight == "boolean_porosity":
            weight = _required(image_porosity).boolean_on(grid)
        else:
            raise ValueError(
                f"Unknown weight string '{options.weight}'. "
                "Valid string values are 'image_porosity' and 'boolean_porosity'. "
                "For a scalar weight, provide a numeric value in the config."
            )
        tvd_method = "heterogeneous bregman"
    else:
        weight = options.weight

    if isinstance(weight, darsia.Image):
        weight = weight.img

    return darsia.TVD(
        method=tvd_method,
        weight=weight,
        max_num_iter=options.max_num_iter,
        eps=options.eps,
        omega=options.omega,
        regularization=options.regularization,
        **options.kwargs,
    )
