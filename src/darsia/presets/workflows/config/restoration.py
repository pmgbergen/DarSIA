"""Interface to configure restoration methods."""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Union, get_args

from .resize import ResizeConfig
from .utils import _get_key, _get_section_from_toml, load_choice

RestorationWeight = Literal["none", "image_porosity", "boolean_porosity"]
"""Weights of a restoration step, how much each pixel informs it: none (all equally),
the image porosity, or the boolean porosity."""

InpaintingFill = Literal[
    "harmonic", "telea", "navier_stokes", "biharmonic", "volume_average"
]
"""Fills of an inpainting step (`darsia.HarmonicInpainting`, `TeleaInpainting`,
`NavierStokesInpainting`, `BiharmonicInpainting`, and `darsia.VolumeAveraging` over the
pores)."""


@dataclass
class VolumeAveragingConfig:
    rev_size: float = field(
        default=0.005,
        metadata={
            "name": "REV size",
            "help": "Size of the representative elementary volume (REV) in meters.",
        },
    )
    weight: RestorationWeight = field(
        default="boolean_porosity",
        metadata={
            "name": "Weight",
            "help": (
                "Pixels that inform the average: 'boolean_porosity': the pixels of the "
                "boolean porosity of Setup > Image porosity, equally weighted (only sure "
                "pore pixels inform the pore concentration); 'image_porosity': all "
                "pixels, weighted by the image porosity (pixels with porosity 0 do not "
                "contribute: those below [image_porosity] cutoff and the band at label "
                "boundaries); 'none': all pixels, equally weighted (plain average). "
                "After an inpainting step use 'none': the porosity weights read only "
                "the pores, so the filled pixels would not inform the average."
            ),
            "options": list(get_args(RestorationWeight)),
        },
    )

    def load(self, sec: dict) -> "VolumeAveragingConfig":
        self.rev_size = _get_key(
            sec, "rev_size", self.rev_size, required=False, type_=float
        )
        self.weight = load_choice(
            sec, "weight", self.weight, RestorationWeight, "volume_average"
        )
        return self


@dataclass
class TVDConfig:
    """Configuration for TVD (Total Variation Denoising) restoration.

    Attributes
    ----------
    method
        TVD solver method. One of "chambolle", "anisotropic bregman",
        "isotropic bregman", "heterogeneous bregman".
    weight
        Regularization weight. Either a float or one of the strings
        "image_porosity" (the stored image porosity of the setup step "Image
        porosity" as heterogeneous weight) or "boolean_porosity" (its boolean
        porosity). When a string value is provided, "heterogeneous bregman" is
        automatically selected as the TVD method.
    max_num_iter
        Maximum number of iterations.
    eps
        Convergence tolerance.
    omega
        Data fidelity weight (only for "heterogeneous bregman").
    regularization
        Regularization parameter (only for "heterogeneous bregman").
    """

    method: Literal[
        "chambolle", "anisotropic bregman", "isotropic bregman", "heterogeneous bregman"
    ] = field(
        default="chambolle",
        metadata={
            "name": "TVD solver method",
            "help": (
                "Solver method for Total Variation Denoising. "
                "'heterogeneous bregman' is automatically selected when weight is a "
                "string (image_porosity/boolean_porosity)."
            ),
            "options": [
                "chambolle",
                "anisotropic bregman",
                "isotropic bregman",
                "heterogeneous bregman",
            ],
        },
    )
    weight: Union[float, Literal["image_porosity", "boolean_porosity"]] = field(
        default=0.1,
        metadata={
            "name": "Regularization weight",
            "help": (
                "Regularization weight (float value) or special string: 'image_porosity' "
                "(the image porosity of Setup > Image porosity) or 'boolean_porosity' "
                "(its boolean porosity). String values automatically "
                "select 'heterogeneous bregman' method."
            ),
            "placeholder": "e.g., 0.1 or 'image_porosity'",
        },
    )
    max_num_iter: int = field(
        default=200,
        metadata={
            "name": "Maximum iterations",
            "help": "Maximum number of iterations for the TVD solver.",
        },
    )
    eps: float = field(
        default=2e-4,
        metadata={
            "name": "Convergence tolerance",
            "help": "Convergence tolerance (epsilon) for the TVD solver.",
        },
    )
    omega: float = field(
        default=1.0,
        metadata={
            "name": "Data fidelity weight",
            "help": "Data fidelity weight (only used for 'heterogeneous bregman' method).",
        },
    )
    regularization: float = field(
        default=1.0,
        metadata={
            "name": "Regularization parameter",
            "help": "Regularization parameter (only used for 'heterogeneous bregman' method).",
        },
    )
    kwargs: dict = field(
        default_factory=dict,
        metadata={
            "name": "Additional options",
            "help": "Additional keyword arguments passed to the TVD solver.",
            "hidden": True,
        },
    )

    def load(self, sec: dict) -> "TVDConfig":
        self.method = _get_key(sec, "method", self.method, required=False, type_=str)
        # weight can be float or special string ("porosity" / "boolean-porosity")
        raw_weight = _get_key(sec, "weight", self.weight, required=False)
        if isinstance(raw_weight, str):
            self.weight = raw_weight
        else:
            self.weight = float(raw_weight)
        self.max_num_iter = _get_key(
            sec, "max_num_iter", self.max_num_iter, required=False, type_=int
        )
        self.eps = _get_key(sec, "eps", self.eps, required=False, type_=float)
        self.omega = _get_key(sec, "omega", self.omega, required=False, type_=float)
        self.regularization = _get_key(
            sec, "regularization", self.regularization, required=False, type_=float
        )
        # Collect any remaining keys as extra kwargs, excluding known dataclass fields
        known_keys = {f.name for f in dataclasses.fields(self)} - {"kwargs"}
        self.kwargs = {k: v for k, v in sec.items() if k not in known_keys}
        return self


@dataclass
class InpaintingConfig:
    """Inpainting: every pixel outside the boolean porosity is filled from the pores
    around it; the pores keep the measured signal."""

    fill: InpaintingFill = field(
        default="harmonic",
        metadata={
            "name": "Fill",
            "help": (
                "How the pixels outside the boolean porosity are filled from the pores "
                "around them. 'harmonic': each filled pixel is the mean of its four "
                "neighbors; the smoothest fill, no values beyond those around; memory "
                "about 0.4 GB per million pixels of the largest connected region to "
                "fill. 'telea': fast marching from the edge inward; fast, little "
                "memory. 'navier_stokes': carries the level lines of the signal into "
                "the region. 'biharmonic': smoother, but can overshoot; slow. "
                "'volume_average': the mean of the pores in the REV around the pixel "
                "(the holes-only average); fast, little memory."
            ),
            "options": list(get_args(InpaintingFill)),
        },
    )
    rev_size: float = field(
        default=0.005,
        metadata={
            "name": "REV size",
            "help": (
                "Size of the REV in meters ('volume_average'). Where the REV holds no "
                "pore, it doubles, at most 4 times."
            ),
            "depends_on": {"field": "fill", "value": "volume_average"},
        },
    )
    radius: int = field(
        default=3,
        metadata={
            "name": "Radius",
            "help": (
                "Neighborhood of a filled pixel, in pixels ('telea', 'navier_stokes')."
            ),
            "depends_on": {"field": "fill", "value": ["telea", "navier_stokes"]},
        },
    )
    cache_factorization: bool = field(
        default=False,
        metadata={
            "name": "Cache factorization",
            "help": (
                "Keep the factorization of the harmonic fill in memory for the whole "
                "run: faster per image (pt, 25 million filled pixels: 2 s instead of "
                "41 s), but it holds about 0.3 GB of RAM per million filled pixels "
                "until the run ends. Off: it is computed for each image and freed "
                "after it."
            ),
            "depends_on": {"field": "fill", "value": "harmonic"},
        },
    )

    def load(self, sec: dict) -> "InpaintingConfig":
        self.fill = load_choice(sec, "fill", self.fill, InpaintingFill, "inpainting")
        self.rev_size = _get_key(
            sec, "rev_size", self.rev_size, required=False, type_=float
        )
        self.radius = _get_key(sec, "radius", self.radius, required=False, type_=int)
        self.cache_factorization = _get_key(
            sec,
            "cache_factorization",
            self.cache_factorization,
            required=False,
            type_=bool,
        )
        return self


MedianWeight = Literal["none", "boolean_porosity"]
"""Pixels that enter the median: all, or those of the boolean porosity (the median takes
a boolean weight only)."""

MedianBits = Literal[8, 10, 12]
"""Resolutions of the median (`darsia.restoration.median.BITS`)."""


@dataclass
class MedianConfig:
    """The median over a REV (`darsia.Median`)."""

    rev_size: float = field(
        default=0.005,
        metadata={
            "name": "REV size",
            "help": (
                "Size of the representative elementary volume (REV) in meters: the "
                "median is taken over a square window of this size. Where the window "
                "holds no pixel of the weight, it doubles, at most 4 times."
            ),
        },
    )
    weight: MedianWeight = field(
        default="boolean_porosity",
        metadata={
            "name": "Weight",
            "help": (
                "Pixels that enter the median: 'boolean_porosity': the pixels of the "
                "boolean porosity of Setup > Image porosity, so grains do not shift it; "
                "'none': all pixels (plain median; where grains fill half of the window "
                "or more, it gives a grain value). After an inpainting step use 'none'."
            ),
            "options": list(get_args(MedianWeight)),
        },
    )
    bits: int = field(
        default=8,
        metadata={
            "name": "Bits",
            "help": (
                "Steps the signal is rounded to before the median, 2**bits over its "
                "range: 8 (256 steps), 10 or 12 (finer). Fewer steps are faster where "
                "the median lies high in the range (in a plume, 8 bit is about five "
                "times as fast as 12 bit); on background about the same. On the pt "
                "tracer, 8 and 12 bit gave the same mass (to 1e-5)."
            ),
            "options": list(get_args(MedianBits)),
        },
    )

    def load(self, sec: dict) -> "MedianConfig":
        self.rev_size = _get_key(
            sec, "rev_size", self.rev_size, required=False, type_=float
        )
        self.weight = load_choice(sec, "weight", self.weight, MedianWeight, "median")
        self.bits = load_choice(sec, "bits", self.bits, MedianBits, "median")
        return self


Denoiser = Literal["volume_average", "tvd", "median"]
"""Denoisers of a denoising step (`darsia.VolumeAveraging`, `darsia.TVD`,
`darsia.Median`)."""


@dataclass
class DenoisingConfig:
    """Denoising: every pixel is smoothed. The options of the chosen denoiser are in the
    same table as `denoiser`."""

    denoiser: Denoiser = field(
        default="volume_average",
        metadata={
            "name": "Denoiser",
            "help": (
                "How the signal is smoothed, on every pixel. 'volume_average': the "
                "mean over a representative elementary volume (REV) around the pixel, "
                "weighted; 'tvd': total variation denoising, removes noise and keeps "
                "sharp fronts; 'median': the median over the REV, of the pores by "
                "default; robust against grains and outliers, keeps fronts, but much "
                "slower than the average (pt, 35 Mpx photos: about 3 minutes per photo "
                "where many windows hold no pore and grow)."
            ),
            "options": list(get_args(Denoiser)),
        },
    )
    volume_average: VolumeAveragingConfig | None = field(
        default=None,
        metadata={
            "name": "Volume average",
            "in_parent_table": True,
            "depends_on": {"field": "denoiser", "value": "volume_average"},
        },
    )
    tvd: TVDConfig | None = field(
        default=None,
        metadata={
            "name": "TVD",
            "in_parent_table": True,
            "depends_on": {"field": "denoiser", "value": "tvd"},
        },
    )
    median: MedianConfig | None = field(
        default=None,
        metadata={
            "name": "Median",
            "in_parent_table": True,
            "depends_on": {"field": "denoiser", "value": "median"},
        },
    )

    def load(self, sec: dict) -> "DenoisingConfig":
        self.denoiser = load_choice(
            sec, "denoiser", self.denoiser, Denoiser, "denoising"
        )
        # The denoiser's options, without `denoiser` (not an extra TVD argument).
        options = {key: value for key, value in sec.items() if key != "denoiser"}
        if self.denoiser == "volume_average":
            self.volume_average = VolumeAveragingConfig().load(options)
        elif self.denoiser == "median":
            self.median = MedianConfig().load(options)
        else:
            self.tvd = TVDConfig().load(options)
        return self


RESTORATION_METHODS = ("resize", "inpainting", "denoising")
"""Methods of a restoration step."""


@dataclass
class RestorationStepConfig:
    """One restoration step: a method and its options.

    A ``resize`` step changes the grid of the images (always by area averaging); all
    later steps and the rest of the analysis work on the new grid.

    """

    active: bool = field(
        default=True,
        metadata={
            "name": "Active",
            "help": "When unchecked, the step is skipped; its values are kept.",
            "section_active": True,
            "hidden": True,
        },
    )
    """Whether the step is applied (the checkbox of the step in the GUI)."""
    method: Literal["resize", "inpainting", "denoising"] = field(
        default="denoising",
        metadata={
            "name": "Method",
            "help": (
                "'resize' (change the resolution by area averaging; all later steps "
                "work on the new grid), 'inpainting' (fill every pixel outside the "
                "boolean porosity of Setup > Image porosity from the pores around "
                "them; the pores keep the measured signal) or 'denoising' (smooth the "
                "signal on every pixel: volume average, total variation denoising or "
                "median)."
            ),
            "options": list(RESTORATION_METHODS),
        },
    )
    """Restoration method of the step."""
    resize_options: ResizeConfig | None = field(
        default=None,
        metadata={
            "name": "Options",
            "toml_key": "options",
            "depends_on": {"field": "method", "value": "resize"},
        },
    )
    inpainting_options: InpaintingConfig | None = field(
        default=None,
        metadata={
            "name": "Options",
            "toml_key": "options",
            "depends_on": {"field": "method", "value": "inpainting"},
        },
    )
    denoising_options: DenoisingConfig | None = field(
        default=None,
        metadata={
            "name": "Options",
            "toml_key": "options",
            "depends_on": {"field": "method", "value": "denoising"},
        },
    )

    def load(self, sec: dict, context: str = "restoration") -> "RestorationStepConfig":
        """Load a step from its table.

        Parameters
        ----------
        sec : dict
            Table with ``method``, optional ``options`` and optional ``active``.
        context : str
            Location of the step in the config, for error messages.

        Returns
        -------
        RestorationStepConfig
            The loaded step.

        Raises
        ------
        ValueError
            For unknown keys, a missing method, or options which are not a table.
        NotImplementedError
            For an unknown method.

        """
        unknown = set(sec) - {"active", "method", "options"}
        if unknown:
            raise ValueError(
                f"{context}: unknown keys {sorted(unknown)}; a step has 'method', "
                "'options' and 'active'."
            )
        if "method" not in sec:
            raise ValueError(f"{context}: a step needs a 'method'.")
        method = str(sec["method"]).lower()
        if method not in RESTORATION_METHODS:
            raise NotImplementedError(
                f"{context}: invalid restoration method {sec['method']!r}; "
                f"methods are {list(RESTORATION_METHODS)}."
            )
        self.method = method  # type: ignore[assignment]
        self.active = bool(sec.get("active", True))
        options = sec.get("options", {})
        if not isinstance(options, dict):
            raise ValueError(f"{context}.options must be a table.")
        if method == "resize":
            self.resize_options = ResizeConfig().load(
                options, context=f"{context}.options"
            )
        elif method == "inpainting":
            self.inpainting_options = InpaintingConfig().load(options)
        else:
            self.denoising_options = DenoisingConfig().load(options)
        return self


@dataclass
class RestorationConfig:
    """Restoration: steps applied in order to the signal.

    The steps are given as ``[[restoration.steps]]``. The form with a single method,
    ``[restoration] method = ...`` and ``[restoration.options]``, is read as one step.

    """

    active: bool = field(
        default=True,
        metadata={
            "name": "Activate restoration",
            "help": (
                "When unchecked, restoration is skipped (equivalent to omitting "
                "[restoration] from the config). Other values below are preserved even "
                "when unchecked."
            ),
            "section_active": True,
            "hidden": True,
        },
    )
    """Whether to enable restoration processing."""
    steps: list[RestorationStepConfig] = field(
        default_factory=list,
        metadata={
            "name": "Steps",
            "help": (
                "Restoration steps, applied in this order. A resize step changes the "
                "resolution for all later steps and the rest of the analysis."
            ),
            "widget": "dataclass_list",
            "entry_title": "Step",
            "single_entry_keys": ["method", "options"],
        },
    )
    """Restoration steps, in the order of application."""

    def load(self, path: Path | dict) -> "RestorationConfig":
        if isinstance(path, dict):
            sec = path
        else:
            sec = _get_section_from_toml(path, "restoration")

        # Check if restoration is active.
        self.active = bool(sec.get("active", self.active))

        # Steps, or a single method (read as one step)
        if "steps" in sec:
            if "method" in sec or "options" in sec:
                raise ValueError(
                    "restoration: give either [[restoration.steps]] or a single "
                    "'method' with [restoration.options], not both."
                )
            raw_steps = sec["steps"]
            if not isinstance(raw_steps, list) or not all(
                isinstance(step, dict) for step in raw_steps
            ):
                raise ValueError("restoration.steps must be an array of tables.")
        elif sec.get("method") is None or str(sec["method"]).lower() == "none":
            raw_steps = []
        else:
            raw_steps = [{"method": sec["method"], "options": sec.get("options", {})}]
        self.steps = [
            RestorationStepConfig().load(step, context=f"restoration.steps[{index}]")
            for index, step in enumerate(raw_steps)
        ]
        return self
