"""Configuration for corrections."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Type, get_args

import numpy as np

from darsia.corrections.color.axisilluminationcorrection import DAMPING
from darsia.corrections.color.colorstatisticsilluminationcorrection import (
    MAP_RESOLUTION,
    MIN_MEDIAN,
)
from darsia.signals.color.statistics.marginal import check_levels
from darsia.signals.color.statistics.patchwise import MIN_COVER

from ._key_list_sources import ROI_SOURCES
from .facies import RegionName
from .image_porosity import PorosityMask
from .resize import ResizeConfig
from .roi_registry import _load_roi_key_list
from .utils import _get_section_from_toml, load_choice

if TYPE_CHECKING:
    from .roi_registry import RoiRegistry


@dataclass
class TypeCorrectionConfig:
    """Configuration for type conversion correction.

    Attributes
    ----------
    target_type
        Target data type for conversion (default: np.float64).
    """

    target_type: Type[np.floating] = field(
        default=np.float64,
        metadata={
            "name": "Target type",
            "help": "Target data type for conversion (float32 or float64).",
            "options": ["float32", "float64"],
        },
    )

    def load(self, sec: dict) -> "TypeCorrectionConfig":
        """Load type correction configuration from a dictionary.

        Parameters
        ----------
        sec : dict
            Dictionary containing type correction settings.

        Returns
        -------
            Self with loaded configuration.
        """
        str_target_type = sec.get("target_type", "float64")
        if str_target_type == "float32":
            self.target_type = np.float32
        elif str_target_type == "float64":
            self.target_type = np.float64
        return self


@dataclass
class InitCorrectionConfig:
    """Configuration for initial (pre-bulge) curvature correction stage.

    Attributes
    ----------
    horizontal_bulge
        Horizontal bulge coefficient (default: 0.0).
    vertical_bulge
        Vertical bulge coefficient (default: 0.0).
    horizontal_center_offset
        Horizontal offset of bulge center in pixels (default: 0).
    vertical_center_offset
        Vertical offset of bulge center in pixels (default: 0).
    """

    horizontal_bulge: float = field(
        default=0.0,
        metadata={"name": "Horizontal bulge", "help": "Horizontal bulge coefficient."},
    )
    vertical_bulge: float = field(
        default=0.0,
        metadata={"name": "Vertical bulge", "help": "Vertical bulge coefficient."},
    )
    horizontal_center_offset: int = field(
        default=0,
        metadata={
            "name": "Horizontal center offset",
            "help": "Horizontal offset of bulge center in pixels.",
        },
    )
    vertical_center_offset: int = field(
        default=0,
        metadata={
            "name": "Vertical center offset",
            "help": "Vertical offset of bulge center in pixels.",
        },
    )

    def load(self, sec: dict) -> "InitCorrectionConfig":
        """Load initial correction configuration from a dictionary."""
        self.horizontal_bulge = float(
            sec.get("horizontal_bulge", self.horizontal_bulge)
        )
        self.vertical_bulge = float(sec.get("vertical_bulge", self.vertical_bulge))
        self.horizontal_center_offset = int(
            sec.get("horizontal_center_offset", self.horizontal_center_offset)
        )
        self.vertical_center_offset = int(
            sec.get("vertical_center_offset", self.vertical_center_offset)
        )
        return self


@dataclass
class CropCorrectionConfig:
    """Configuration for crop curvature correction stage.

    Attributes
    ----------
    top_left
        Top-left corner as [row, col] in pixels (matrix indexing).
    bottom_left
        Bottom-left corner as [row, col] in pixels (matrix indexing).
    bottom_right
        Bottom-right corner as [row, col] in pixels (matrix indexing).
    top_right
        Top-right corner as [row, col] in pixels (matrix indexing).
    width, height
        Physical size of the cropped region. Set from `[rig]` by the rig setup (the
        only place for the size); values in the TOML must equal `[rig]` (default:
        None, i.e. from `[rig]`).
    in_meters
        Whether width/height are in meters (default: True; set by the rig setup).
    """

    top_left: tuple[int, int] | None = field(
        default=None,
        metadata={
            "name": "Top-left corner",
            "help": (
                "Top-left corner as row, col in pixels. "
                "Row is vertical (0 at top), col is horizontal (0 at left)."
            ),
            "placeholder": "e.g., 47, 415",
        },
    )
    bottom_left: tuple[int, int] | None = field(
        default=None,
        metadata={
            "name": "Bottom-left corner",
            "help": "Bottom-left corner as row, col in pixels.",
            "placeholder": "e.g., 7886, 448",
        },
    )
    bottom_right: tuple[int, int] | None = field(
        default=None,
        metadata={
            "name": "Bottom-right corner",
            "help": "Bottom-right corner as row, col in pixels.",
            "placeholder": "e.g., 7829, 5228",
        },
    )
    top_right: tuple[int, int] | None = field(
        default=None,
        metadata={
            "name": "Top-right corner",
            "help": "Top-right corner as row, col in pixels.",
            "placeholder": "e.g., 110, 5263",
        },
    )
    width: float | None = field(
        default=None,
        metadata={"hidden": True},
    )
    """Width of the cropped region; from `[rig] width` (rig setup)."""
    height: float | None = field(
        default=None,
        metadata={"hidden": True},
    )
    """Height of the cropped region; from `[rig] height` (rig setup)."""
    in_meters: bool = field(
        default=True,
        metadata={"hidden": True},
    )
    """Whether width and height are in metres (always, with `[rig]`)."""

    @property
    def pts_src(self) -> list[list[int]] | None:
        """Get the source points as a list of lists."""
        corners = [self.top_left, self.bottom_left, self.bottom_right, self.top_right]
        if any([c is None for c in corners]):
            return None
        return [list(c) for c in corners]

    def load(self, sec: dict) -> "CropCorrectionConfig":
        """Load crop correction configuration from a dictionary.

        Parameters
        ----------
        sec : dict
            Dictionary containing crop correction settings.

        Returns
        -------
            Self with loaded configuration.
        """
        # Try to load individual corner fields first
        corners = [
            sec.get("top_left"),
            sec.get("bottom_left"),
            sec.get("bottom_right"),
            sec.get("top_right"),
        ]
        make_tuple = lambda c: tuple(c) if c is not None else None
        self.top_left = make_tuple(corners[0])
        self.bottom_left = make_tuple(corners[1])
        self.bottom_right = make_tuple(corners[2])
        self.top_right = make_tuple(corners[3])

        # The size comes from [rig]; given values are only checked against it.
        self.width = float(sec["width"]) if "width" in sec else self.width
        self.height = float(sec["height"]) if "height" in sec else self.height
        self.in_meters = sec.get("in_meters", self.in_meters)
        if not isinstance(self.in_meters, bool):
            self.in_meters = bool(self.in_meters)
        return self


@dataclass
class BulgeCorrectionConfig:
    """Configuration for bulge curvature correction stage.

    Attributes
    ----------
    horizontal_bulge
        Horizontal bulge coefficient (default: 0.0).
    vertical_bulge
        Vertical bulge coefficient (default: 0.0).
    horizontal_center_offset
        Horizontal offset of bulge center in pixels (default: 0).
    vertical_center_offset
        Vertical offset of bulge center in pixels (default: 0).
    """

    horizontal_bulge: float = field(
        default=0.0,
        metadata={"name": "Horizontal bulge", "help": "Horizontal bulge coefficient."},
    )
    vertical_bulge: float = field(
        default=0.0,
        metadata={"name": "Vertical bulge", "help": "Vertical bulge coefficient."},
    )
    horizontal_center_offset: int = field(
        default=0,
        metadata={
            "name": "Horizontal center offset",
            "help": "Horizontal offset of bulge center in pixels.",
        },
    )
    vertical_center_offset: int = field(
        default=0,
        metadata={
            "name": "Vertical center offset",
            "help": "Vertical offset of bulge center in pixels.",
        },
    )

    def load(self, sec: dict) -> "BulgeCorrectionConfig":
        """Load bulge correction configuration from a dictionary."""
        self.horizontal_bulge = float(
            sec.get("horizontal_bulge", self.horizontal_bulge)
        )
        self.vertical_bulge = float(sec.get("vertical_bulge", self.vertical_bulge))
        self.horizontal_center_offset = int(
            sec.get("horizontal_center_offset", self.horizontal_center_offset)
        )
        self.vertical_center_offset = int(
            sec.get("vertical_center_offset", self.vertical_center_offset)
        )
        return self


@dataclass
class StretchCorrectionConfig:
    """Configuration for stretch curvature correction stage.

    Attributes
    ----------
    horizontal_stretch
        Horizontal stretch coefficient (default: 0.0).
    vertical_stretch
        Vertical stretch coefficient (default: 0.0).
    horizontal_center_offset
        Horizontal offset of stretch center in pixels (default: 0).
    vertical_center_offset
        Vertical offset of stretch center in pixels (default: 0).
    """

    horizontal_stretch: float = field(
        default=0.0,
        metadata={
            "name": "Horizontal stretch",
            "help": "Horizontal stretch coefficient.",
        },
    )
    vertical_stretch: float = field(
        default=0.0,
        metadata={"name": "Vertical stretch", "help": "Vertical stretch coefficient."},
    )
    horizontal_center_offset: int = field(
        default=0,
        metadata={
            "name": "Horizontal center offset",
            "help": "Horizontal offset of stretch center in pixels.",
        },
    )
    vertical_center_offset: int = field(
        default=0,
        metadata={
            "name": "Vertical center offset",
            "help": "Vertical offset of stretch center in pixels.",
        },
    )

    def load(self, sec: dict) -> "StretchCorrectionConfig":
        """Load stretch correction configuration from a dictionary."""
        self.horizontal_stretch = float(
            sec.get("horizontal_stretch", self.horizontal_stretch)
        )
        self.vertical_stretch = float(
            sec.get("vertical_stretch", self.vertical_stretch)
        )
        self.horizontal_center_offset = int(
            sec.get("horizontal_center_offset", self.horizontal_center_offset)
        )
        self.vertical_center_offset = int(
            sec.get("vertical_center_offset", self.vertical_center_offset)
        )
        return self


@dataclass
class CurvatureCorrectionConfig:
    """Configuration for curvature correction with hierarchical sub-stages.

    Supports 4 independent curvature correction stages applied in order:
    init (pre-bulge) → crop → bulge → stretch. Each stage is independently
    toggleable via the ``active`` list.

    Attributes
    ----------
    init
        Initial (pre-bulge) correction stage.
    crop
        Crop correction stage.
    bulge
        Bulge correction stage.
    stretch
        Stretch correction stage.
    inactive
        Parsed but deactivated stage configs (preserved when toggled off).
    """

    init: InitCorrectionConfig | None = field(
        default=None,
        metadata={
            "name": "Initial bulge correction",
            "active_list_key": "active",
        },
    )
    crop: CropCorrectionConfig | None = field(
        default=None,
        metadata={
            "name": "Crop",
            "active_list_key": "active",
        },
    )
    bulge: BulgeCorrectionConfig | None = field(
        default=None,
        metadata={
            "name": "Bulge correction",
            "active_list_key": "active",
        },
    )
    stretch: StretchCorrectionConfig | None = field(
        default=None,
        metadata={
            "name": "Stretch correction",
            "active_list_key": "active",
        },
    )
    inactive: dict[str, Any] = field(
        default_factory=dict,
        repr=False,
        metadata={"hidden": True},
    )
    """Parsed sub-configs for stages present in TOML but deactivated via ``active``.
    Kept so tuned parameters survive toggling a stage off."""

    def load(self, sec: dict) -> "CurvatureCorrectionConfig":
        """Load curvature correction configuration from a dictionary.

        Parameters
        ----------
        sec : dict
            Dictionary containing curvature correction settings.

        Returns
        -------
            Self with loaded configuration.
        """
        # Mapping of stage names to their config classes
        _STAGE_CLASSES = {
            "init": InitCorrectionConfig,
            "crop": CropCorrectionConfig,
            "bulge": BulgeCorrectionConfig,
            "stretch": StretchCorrectionConfig,
        }

        # Parse active list (None = all present stages active)
        active = sec.get("active")

        # Parse all stages; active list decides exposure
        for stage_name, stage_cls in _STAGE_CLASSES.items():
            stage_sec = sec.get(stage_name)
            if not stage_sec:
                continue
            parsed = stage_cls().load(stage_sec)
            is_active = active is None or stage_name in active
            if is_active:
                setattr(self, stage_name, parsed)
            else:
                self.inactive[stage_name] = parsed

        return self

    def to_dict(self) -> dict:
        """Convert to flat dict format expected by CurvatureCorrection engine.

        Returns a dict with keys for active stages only, suitable for passing to
        darsia.CurvatureCorrection(config=...).
        """
        result = {}
        for stage_name in ["init", "crop", "bulge", "stretch"]:
            stage_config = getattr(self, stage_name, None)
            if stage_config is None:
                continue

            # Build stage dict based on type
            if isinstance(stage_config, InitCorrectionConfig):
                result["init"] = {
                    "horizontal_bulge": stage_config.horizontal_bulge,
                    "vertical_bulge": stage_config.vertical_bulge,
                    "horizontal_center_offset": stage_config.horizontal_center_offset,
                    "vertical_center_offset": stage_config.vertical_center_offset,
                }
            elif isinstance(stage_config, CropCorrectionConfig):
                result["crop"] = {
                    "top_left": stage_config.top_left,
                    "bottom_left": stage_config.bottom_left,
                    "bottom_right": stage_config.bottom_right,
                    "top_right": stage_config.top_right,
                    "in_meters": stage_config.in_meters,
                }
                # Size (and aspect ratio of the crop) only when set (from [rig])
                for key in ("width", "height"):
                    if getattr(stage_config, key) is not None:
                        result["crop"][key] = getattr(stage_config, key)
            elif isinstance(stage_config, BulgeCorrectionConfig):
                result["bulge"] = {
                    "horizontal_bulge": stage_config.horizontal_bulge,
                    "vertical_bulge": stage_config.vertical_bulge,
                    "horizontal_center_offset": stage_config.horizontal_center_offset,
                    "vertical_center_offset": stage_config.vertical_center_offset,
                }
            elif isinstance(stage_config, StretchCorrectionConfig):
                result["stretch"] = {
                    "horizontal_stretch": stage_config.horizontal_stretch,
                    "vertical_stretch": stage_config.vertical_stretch,
                    "horizontal_center_offset": stage_config.horizontal_center_offset,
                    "vertical_center_offset": stage_config.vertical_center_offset,
                }

        return result


@dataclass
class DriftCorrectionConfig:
    """Configuration for drift correction.

    Supports two modes for locating the reference region used for feature
    detection and alignment: auto-detecting a color checker (``mode =
    "colorchecker"``), or using a named ROI from the registry (``mode =
    "roi"``). Exactly one mode's field must be set.
    """

    mode: Literal["colorchecker", "roi"] = field(
        default="colorchecker",
        metadata={
            "name": "Reference mode",
            "help": (
                "How to locate the reference region: auto-detect a color "
                "checker ('colorchecker'), or use a named ROI ('roi')."
            ),
            "options": ["colorchecker", "roi"],
        },
    )
    """Reference mode: ``"colorchecker"`` (auto-detect) or ``"roi"`` (named ROI)."""
    colorchecker: (
        Literal["upper_left", "upper_right", "lower_left", "lower_right"] | None
    ) = field(
        default=None,
        metadata={
            "name": "Color checker position",
            "help": (
                "Position of color checker (upper/lower, left/right) "
                "(mode='colorchecker' only). Leave empty to disable drift "
                "correction."
            ),
            "options": ["upper_left", "upper_right", "lower_left", "lower_right"],
            "depends_on": {"field": "mode", "value": "colorchecker"},
        },
    )
    roi: str | None = field(
        default=None,
        metadata={
            "name": "ROI",
            "help": (
                "Named ROI (from the top-level [[roi]] registry) to use for "
                "feature detection and alignment (mode='roi' only)."
            ),
            "widget": "key_list",
            "key_list_sources": ROI_SOURCES,
            "max_rows": 1,
            "depends_on": {"field": "mode", "value": "roi"},
        },
    )
    """Named ROI registry key (mode='roi' only)."""

    def load(
        self, sec: dict, roi_registry: "RoiRegistry | None" = None
    ) -> "DriftCorrectionConfig":
        """Load drift correction configuration from a dictionary.

        Parameters
        ----------
        sec : dict
            Dictionary containing drift correction settings.
        roi_registry : RoiRegistry, optional
            ROI registry to resolve a named 'roi' key against.

        Returns
        -------
            Self with loaded configuration.

        Raises
        ------
        ValueError
            If mode is invalid, or if the required field for the mode is
            missing.
        """
        mode = sec.get("mode", self.mode)
        if mode not in ("colorchecker", "roi"):
            raise ValueError(
                f"[corrections.drift] mode must be 'colorchecker' or 'roi', got {mode!r}"
            )
        self.mode = mode

        self.colorchecker = sec.get("colorchecker")

        # Sanity check.
        if self.colorchecker is not None:
            assert self.colorchecker in [
                "upper_left",
                "upper_right",
                "lower_left",
                "lower_right",
            ], (
                """colorchecker must be one of 'upper_left', 'upper_right', """
                """'lower_left', 'lower_right'"""
            )

        roi_list = _load_roi_key_list(
            sec,
            "roi",
            context="corrections.drift.roi",
            roi_registry=roi_registry,
            allow_str=True,
            none_if_absent=True,
        )
        self.roi = roi_list[0] if isinstance(roi_list, list) and roi_list else roi_list

        if mode == "colorchecker" and self.colorchecker is None:
            raise ValueError(
                "[corrections.drift] mode='colorchecker' requires 'colorchecker' "
                "to be set."
            )
        if mode == "roi" and self.roi is None:
            raise ValueError("[corrections.drift] mode='roi' requires 'roi' to be set.")

        return self


@dataclass
class ColorCorrectionConfig:
    """Configuration for color correction.

    Supports two modes for locating the color checker: auto-detecting it
    (``mode = "colorchecker"``), or using a named ROI from the registry as
    its 4 landmark corners (``mode = "roi"``). Exactly one mode's field must
    be set.

    Attributes
    ----------
    colorchecker
        Position of color checker for color correction (mode='colorchecker').
    roi
        Named ROI registry key (mode='roi').
    """

    mode: Literal["colorchecker", "roi"] = field(
        default="colorchecker",
        metadata={
            "name": "Reference mode",
            "help": (
                "How to locate the color checker: auto-detect it "
                "('colorchecker'), or use a named ROI ('roi')."
            ),
            "options": ["colorchecker", "roi"],
        },
    )
    """Reference mode: ``"colorchecker"`` (auto-detect) or ``"roi"`` (named ROI)."""
    colorchecker: (
        Literal["upper_left", "upper_right", "lower_left", "lower_right"] | None
    ) = field(
        default=None,
        metadata={
            "name": "Color checker position",
            "help": (
                "Position of color checker (upper/lower, left/right) "
                "(mode='colorchecker' only). Leave empty to disable color "
                "correction."
            ),
            "options": ["upper_left", "upper_right", "lower_left", "lower_right"],
            "depends_on": {"field": "mode", "value": "colorchecker"},
        },
    )
    """Position of color checker for color correction."""
    roi: str | None = field(
        default=None,
        metadata={
            "name": "ROI",
            "help": (
                "Named ROI (from the top-level [[roi]] registry) to use as "
                "the 4 landmark corners of the color checker (mode='roi' "
                "only). Only correct if the ROI's top-left corner coincides "
                "with the color checker's reference (brown) swatch - best "
                "suited to axis-aligned calibration crops, not a substitute "
                "for real landmark detection."
            ),
            "widget": "key_list",
            "key_list_sources": ROI_SOURCES,
            "max_rows": 1,
            "depends_on": {"field": "mode", "value": "roi"},
        },
    )
    """Named ROI registry key (mode='roi' only)."""

    def load(
        self, sec: dict, roi_registry: "RoiRegistry | None" = None
    ) -> "ColorCorrectionConfig":
        """Load color correction configuration from a dictionary.

        Parameters
        ----------
        sec : dict
            Dictionary containing color correction settings.
        roi_registry : RoiRegistry, optional
            ROI registry to resolve a named 'roi' key against.

        Returns
        -------
            Self with loaded configuration.

        Raises
        ------
        ValueError
            If mode is invalid, or if the required field for the mode is
            missing.
        """
        mode = sec.get("mode", self.mode)
        if mode not in ("colorchecker", "roi"):
            raise ValueError(
                f"[corrections.color] mode must be 'colorchecker' or 'roi', got {mode!r}"
            )
        self.mode = mode

        self.colorchecker = sec.get("colorchecker")

        # Sanity check.
        if self.colorchecker is not None:
            assert self.colorchecker in [
                "upper_left",
                "upper_right",
                "lower_left",
                "lower_right",
            ], (
                """colorchecker must be one of 'upper_left', 'upper_right', """
                """'lower_left', 'lower_right'"""
            )

        roi_list = _load_roi_key_list(
            sec,
            "roi",
            context="corrections.color.roi",
            roi_registry=roi_registry,
            allow_str=True,
            none_if_absent=True,
        )
        self.roi = roi_list[0] if isinstance(roi_list, list) and roi_list else roi_list

        if mode == "colorchecker" and self.colorchecker is None:
            raise ValueError(
                "[corrections.color] mode='colorchecker' requires 'colorchecker' "
                "to be set."
            )
        if mode == "roi" and self.roi is None:
            raise ValueError("[corrections.color] mode='roi' requires 'roi' to be set.")

        return self


@dataclass
class RelativeColorCorrectionConfig:
    """Configuration for relative color correction.

    Relative color correction calibrates color-drift correction by comparing
    baseline and calibration images, optionally using user-selected color
    samples or tensorial calibration, then builds a polynomial/linear
    approximation over the image domain.
    """

    path: Path | None = field(
        default=None,
        metadata={
            "name": "Precomputed correction path",
            "help": "Path to a precomputed relative color correction file (.npz). "
            "If provided, interactive calibration is skipped.",
        },
    )
    """Path to a precomputed relative color correction file."""
    images: list[Path] = field(
        default_factory=list,
        metadata={
            "name": "Calibration images",
            "help": (
                "List of paths to calibration images used to calibrate "
                "relative color correction. Used only if 'path' is not provided; "
                "requires interactive=true."
            ),
            "widget": "multi_file",
        },
    )
    """Calibration images used to calibrate relative color correction."""
    interactive: bool = field(
        default=False,
        metadata={
            "name": "Interactive calibration",
            "help": "Enable interactive calibration mode using the GUI assistant. "
            "Required when calibrating from images (when 'path' is not provided).",
        },
    )
    """Whether interactive calibration is allowed."""
    mode: Literal["custom", "tensorial"] = field(
        default="custom",
        metadata={
            "name": "Calibration mode",
            "help": (
                "'custom': Manual selection of similar colors and reference colors via GUI. "
                "'tensorial': Automatic tensorial calibration without manual selection."
            ),
            "options": ["custom", "tensorial"],
        },
    )
    """Mode for color sample selection during interactive calibration."""
    method: Literal["polynomial"] = field(
        default="polynomial",
        metadata={
            "name": "Approximation method",
            "help": (
                "Method for spatial color-correction approximation "
                "(polynomial is currently the only supported method)."
            ),
            "options": ["polynomial"],
        },
    )
    """Approximation method for spatial color correction."""
    degree: int = field(
        default=2,
        metadata={
            "name": "Polynomial degree",
            "help": (
                "Degree of the polynomial approximation space "
                "(used with method='polynomial'). Higher degrees fit finer spatial "
                "variations but risk overfitting."
            ),
            "placeholder": "e.g., 1, 2, 3",
        },
    )
    """Degree of polynomial approximation."""
    sample_size: int = field(
        default=50,
        metadata={
            "name": "Sample box size",
            "help": (
                "Pixel width of the box-selection assistant during "
                "interactive calibration."
            ),
            "placeholder": "e.g., 30, 50, 100",
        },
    )
    """Pixel width of color-sample selection boxes."""
    debug: bool = field(
        default=False,
        metadata={
            "name": "Debug output",
            "help": "Enable debug-level output during interactive color-sample selection.",
        },
    )
    """Enable debug output during interactive calibration."""

    def load(self, sec: dict) -> "RelativeColorCorrectionConfig":
        """Load relative color correction configuration from a dictionary."""
        if not isinstance(sec, dict):
            raise ValueError(
                "corrections.relative_color must be a configuration table, not a boolean."
            )

        path = sec.get("path", self.path)
        self.path = Path(path) if path is not None else None
        self.images = [Path(p) for p in sec.get("images", self.images)]
        self.interactive = sec.get("interactive", self.interactive)
        if not isinstance(self.interactive, bool):
            raise ValueError(
                "corrections.relative_color.interactive must be a boolean."
            )

        self.mode = sec.get("mode", self.mode)
        self.method = sec.get("method", self.method)
        self.degree = sec.get("degree", self.degree)
        self.sample_size = sec.get("sample_size", self.sample_size)
        self.debug = sec.get("debug", self.debug)

        if self.path is None and len(self.images) == 0:
            raise ValueError(
                "corrections.relative_color must define either 'path' or 'images'."
            )

        return self

    def to_options_dict(self) -> dict:
        """Convert explicit config fields to the plain dict format expected by
        RelativeColorCorrection.

        Returns
        -------
        dict with keys
            Mode, method, degree, sample_size, debug.
        """
        return {
            "mode": self.mode,
            "method": self.method,
            "degree": self.degree,
            "sample_size": self.sample_size,
            "debug": self.debug,
        }


@dataclass
class IlluminationCorrectionConfig:
    """Configuration for illumination correction.

    Attributes
    ----------
    labels
        IDs of the regions (see `regions`) to draw sample squares from; empty: the
        whole image (default: []).
    regions
        Regions the IDs refer to: "labels", "facies" or "global" (ID 0 = the whole
        image; default: "labels").
    interpolation
        Interpolation method for scaling ("rbf", "quartic", "illumination";
        default: "illumination").
    colorspace
        Color space for interpolation ("rgb", "rgb-scalar", "lab", "lab-scalar",
        "hsl", "hsl-scalar", "gray"; default: "hsl-scalar").
    width
        Width of patches used for interpolation in pixels (default: 100).
    num_samples
        Number of sample patches to use (default: 30).
    seed
        Random seed for reproducible patch sampling (default: 42).
    sigma
        Sigma for Gaussian smoothing of the illumination map in pixels (default: 100.0).
    outliers
        Fraction of outliers [0.0–1.0] to discard (default: 0.1).
    bounds
        [min, max] bounds for illumination correction factors (default: [0.5, 2.0]).
    """

    labels: list[int] = field(
        default_factory=list,
        metadata={
            "name": "Labels",
            "help": (
                "IDs of the regions (see Regions) to draw sample squares from; "
                "empty: the whole image."
            ),
            "placeholder": "e.g., [4, 5, 6]",
        },
    )
    """IDs of the regions to draw sample squares from; empty: the whole image."""
    regions: RegionName = field(
        default="labels",
        metadata={
            "name": "Regions",
            "help": (
                "Regions the sample squares are drawn from, per ID in 'Labels': "
                "'labels' (segments; default), 'facies' (groups of labels of one sand "
                "type) or 'global' (ID 0 = the whole image)."
            ),
            "options": list(get_args(RegionName)),
        },
    )
    """Regions the IDs in `labels` refer to, one of `RegionName`."""
    interpolation: Literal["rbf", "quartic", "illumination"] = field(
        default="illumination",
        metadata={
            "name": "Interpolation method",
            "help": "Interpolation method to use for scaling.",
            "options": ["rbf", "quartic", "illumination"],
        },
    )
    """Interpolation method to use for scaling."""
    colorspace: Literal[
        "rgb", "rgb-scalar", "lab", "lab-scalar", "hsl", "hsl-scalar", "gray"
    ] = field(
        default="hsl-scalar",
        metadata={
            "name": "Color space",
            "help": "Color space to use for interpolation.",
            "options": [
                "rgb",
                "rgb-scalar",
                "lab",
                "lab-scalar",
                "hsl",
                "hsl-scalar",
                "gray",
            ],
        },
    )
    """Color space to use for interpolation."""
    width: int = field(
        default=100,
        metadata={
            "name": "Patch width",
            "help": "Width of patches to use for interpolation in pixels.",
        },
    )
    """Width of patches to use for interpolation."""
    num_samples: int = field(
        default=30,
        metadata={
            "name": "Number of samples",
            "help": "Number of sample patches to use for interpolation.",
        },
    )
    """Number of patches to use for interpolation."""
    seed: int = field(
        default=42,
        metadata={
            "name": "Random seed",
            "help": "Random seed for reproducible patch sampling.",
        },
    )
    """Random seed for patch sampling."""
    sigma: float = field(
        default=100.0,
        metadata={
            "name": "Gaussian sigma",
            "help": (
                "Sigma for Gaussian smoothing of the illumination "
                "correction map in pixels."
            ),
        },
    )
    """Sigma for Gaussian smoothing of the illumination correction map."""
    outliers: float = field(
        default=0.1,
        metadata={
            "name": "Outlier fraction",
            "help": (
                "Fraction of outliers [0.0–1.0] to discard when computing "
                "the correction map."
            ),
        },
    )
    """Fraction of outliers to discard when computing the illumination correction map."""
    bounds: tuple[float, float] = field(
        default=(0.5, 2.0),
        metadata={
            "name": "Correction bounds",
            "help": "Min and max bounds [min, max] for illumination correction factors.",
            "placeholder": "e.g., [0.5, 2.0]",
        },
    )
    """Bounds for the illumination correction factors."""
    mask: PorosityMask = field(
        default="none",
        metadata={
            "name": "Mask",
            "help": (
                "'none': fit on all pixels; 'boolean_porosity': only on pixels whose "
                "image porosity, detected on the current baseline with [image_porosity] "
                "(method, options), exceeds its boolean threshold."
            ),
            "options": list(get_args(PorosityMask)),
        },
    )
    """Pixels to fit on: all, or the boolean image porosity."""

    def load(self, sec: dict) -> "IlluminationCorrectionConfig":
        """Load illumination correction configuration from a dictionary.

        Parameters
        ----------
        sec : dict
            Dictionary containing illumination correction settings.

        Returns
        -------
            Self with loaded configuration.
        """

        _supported_colorspaces = (
            "rgb",
            "rgb-scalar",
            "lab",
            "lab-scalar",
            "hsl",
            "hsl-scalar",
            "gray",
        )
        self.labels = sec.get("labels", self.labels)
        self.regions = load_choice(
            sec, "regions", self.regions, RegionName, "[corrections.illumination]"
        )
        self.interpolation = sec.get("interpolation", self.interpolation)
        colorspace = sec.get("colorspace", self.colorspace)
        if colorspace not in _supported_colorspaces:
            raise ValueError(
                f"IlluminationCorrectionConfig.colorspace must be one of "
                f"{_supported_colorspaces}, got {colorspace!r}"
            )
        self.colorspace = colorspace
        self.width = sec.get("width", self.width)
        self.num_samples = sec.get("num_samples", self.num_samples)
        self.seed = sec.get("seed", self.seed)
        self.sigma = sec.get("sigma", self.sigma)
        self.bounds = sec.get("bounds", self.bounds)
        self.outliers = sec.get("outliers", self.outliers)
        self.mask = load_choice(
            sec, "mask", self.mask, PorosityMask, "[corrections.illumination]"
        )
        if not 0.0 <= self.outliers <= 1.0:
            raise ValueError(
                f"IlluminationCorrectionConfig.outliers must be between 0.0 and 1.0, "
                f"got {self.outliers!r}"
            )

        return self


@dataclass
class PatchwiseIlluminationCorrectionConfig:
    """Configuration for patchwise illumination correction.

    Attributes
    ----------
    baseline_paths
        Paths to baseline images (not yet GUI-editable; edit via TOML).
    nw
        Number of patches in the width direction (default: 1000).
    eps
        Small constant to avoid division by zero (default: 1e-6).
    """

    baseline_paths: list[Path] = field(
        default_factory=list,
        metadata={
            "name": "Baseline image paths",
            "help": (
                "List of paths to baseline images for patchwise illumination correction. "
                "Not yet GUI-editable (requires multi-file picker). "
                'Edit via TOML: baseline_paths = ["path1.jpg", "path2.jpg", ...]'
            ),
            "widget": "multi_file",
        },
    )
    """Paths to baseline images for patchwise illumination correction."""
    nw: int = field(
        default=1000,
        metadata={
            "name": "Number of patches (width)",
            "help": "Number of patches in the width direction.",
            "placeholder": "e.g., 1000",
            "group": "Options",
        },
    )
    """Number of patches in width direction for patchwise illumination correction."""
    eps: float = field(
        default=1e-6,
        metadata={
            "name": "Epsilon (division safety)",
            "help": "Small constant to avoid division by zero.",
            "placeholder": "e.g., 1e-6",
            "group": "Options",
        },
    )
    """Small constant to avoid division by zero in patchwise illumination correction."""

    def load(self, sec: dict) -> "PatchwiseIlluminationCorrectionConfig":
        """Load patchwise illumination correction configuration from a dictionary.

        Parameters
        ----------
        sec : dict
            Dictionary containing patchwise illumination correction settings.

            Returns:
            self with loaded configuration
        """
        _baseline_paths = sec.get("baseline_paths", self.baseline_paths)
        self.baseline_paths = [Path(p) for p in _baseline_paths]
        self.nw = sec.get("nw", self.nw)
        self.eps = sec.get("eps", self.eps)
        return self


QuantileWeights = Literal["equal", "normal"]
"""Weights of the quantile levels of the illumination fit: all alike, or by their
sampling noise under a normal distribution (`darsia.normal_quantile_weight`)."""


@dataclass
class ColorStatisticsIlluminationCorrectionConfig:
    """Illumination correction from colour statistics (gain per colour channel).

    Per patch of the shape-corrected baseline, quantiles of the colour of every region
    (per channel; by default the median) are measured; the colour of every region and
    level and the light of every patch are fitted together, and the inverse light is one
    smooth gain per colour channel that multiplies every image.

    Config section (TOML)::

        [corrections.color_statistics_illumination]
        regions = "facies"   # or "labels", "global"
        labels = [1, 2]      # region IDs to fit on; empty: all
        rois = []            # [[roi]] keys to fit inside; empty: everywhere
        no_rois = ["water"]  # [[roi]] keys never to fit on
        patches = [20, 20]
        min_cover = 0.02
        smoothing = 0.0      # in patches
        quantiles = [50]     # levels (percent) per channel; e.g. [10, 50, 90]
        quantile_weights = "equal"  # or "normal"
        # Numerical options; the defaults suit all usual rigs.
        min_median = 1e-3
        map_resolution = 0.125

    """

    regions: RegionName = field(
        default="facies",
        metadata={
            "name": "Regions",
            "help": (
                "Regions of one true colour each: 'facies' (groups of labels of one "
                "sand type; default; the labels if there is no facies file), 'labels' "
                "(segments) or 'global' (the whole image as one region, only for a "
                "uniform rig). Facies tie layers of the same sand together, which "
                "fixes the light between them; with labels, the light from layer to "
                "layer is only fixed through patches on their boundaries."
            ),
            "options": list(get_args(RegionName)),
        },
    )
    """Regions of one true colour each, one of `RegionName`."""
    labels: list[int] = field(
        default_factory=list,
        metadata={
            "name": "Labels",
            "help": (
                "IDs of the regions (see Regions) the light is fitted on, e.g. the sand "
                "layers without the air, frame or colour checker above the sand; "
                "empty: all. The gain applies to the whole image."
            ),
            "placeholder": "e.g., [1, 2]",
        },
    )
    """IDs of the regions the light is fitted on; empty: all."""
    rois: list[str] = field(
        default_factory=list,
        metadata={
            "name": "ROIs",
            "help": (
                "Box or polygon ROIs the light is fitted inside, e.g. the sand; empty: "
                "everywhere. Pixels outside count for no region. The gain applies to "
                "the whole image."
            ),
            "widget": "key_list",
            "key_list_sources": ROI_SOURCES,
        },
    )
    """Registry keys of the ROIs the light is fitted inside; empty: everywhere."""
    no_rois: list[str] = field(
        default_factory=list,
        metadata={
            "name": "No-ROIs (exclude)",
            "help": (
                "Box or polygon ROIs never fitted on, regardless of 'ROIs': areas of "
                "another material inside a region, e.g. the water above the sand or a "
                "colour checker that the segmentation merges with a sand layer."
            ),
            "widget": "key_list",
            "key_list_sources": ROI_SOURCES,
        },
    )
    """Registry keys of the ROIs never fitted on."""
    patches: tuple[int, int] = field(
        default=(20, 20),
        metadata={
            "name": "Patches",
            "help": (
                "Number of patches (rows, cols). The median colour per patch and region "
                "follows the illumination; the gain is interpolated smoothly between "
                "the patch centres."
            ),
        },
    )
    """Number of patches ``(rows, cols)``."""
    min_cover: float = field(
        default=MIN_COVER,
        metadata={
            "name": "Minimum cover",
            "help": (
                "Share of a patch (0-1) a region must cover to count for the gain; "
                "patches with less take the values of their neighbours."
            ),
        },
    )
    """Share of a patch a region must cover to count for the gain."""
    smoothing: float = field(
        default=0.0,
        metadata={
            "name": "Smoothing (patches)",
            "help": (
                "Gaussian smoothing of the patch medians, in patches, against noisy "
                "patches. 0 (default): the gain passes through the patch values."
            ),
        },
    )
    """Gaussian standard deviation on the patch grid, in patches."""
    quantiles: list[float] = field(
        default_factory=lambda: [50.0],
        metadata={
            "name": "Quantile levels (%)",
            "help": (
                "Levels (percent) of the colour distribution of each region, per "
                "channel, the light is fitted on: [50] is the median (default); "
                "[10, 50, 90] adds the dark and the bright grains, which see the same "
                "light. One row per region and level in illumination_regions.csv."
            ),
            "placeholder": "e.g., [10, 50, 90]",
        },
    )
    """Quantile levels (percent) per channel the light is fitted on; ``[50]``: median."""
    quantile_weights: QuantileWeights = field(
        default="equal",
        metadata={
            "name": "Quantile weights",
            "help": (
                "'equal' (default): all levels count alike; 'normal': levels away from "
                "the median count less, by their sampling noise (0.54 at 10 and 90 %, "
                "1 at the median)."
            ),
            "options": list(get_args(QuantileWeights)),
        },
    )
    """Weights of the quantile levels, one of `QuantileWeights`."""
    min_median: float = field(
        default=MIN_MEDIAN,
        metadata={
            "name": "Minimum median (numerical)",
            "help": (
                "Lower bound of the median colours (colours in [0, 1]), so that their "
                "log is finite; such medians get almost no weight. Numerical; the "
                "default suits all usual rigs."
            ),
        },
    )
    """Lower bound of the median colours."""
    map_resolution: float = field(
        default=MAP_RESOLUTION,
        metadata={
            "name": "Map resolution (numerical)",
            "help": (
                "Fraction of the image resolution the gain is evaluated on before "
                "it is interpolated bilinearly to every pixel (1: every pixel). "
                "Numerical; the default 0.125 suits all usual rigs."
            ),
        },
    )
    """Resolution of the raster the gain is evaluated on (fraction of the image)."""

    def load(
        self, sec: dict, roi_registry: "RoiRegistry | None" = None
    ) -> "ColorStatisticsIlluminationCorrectionConfig":
        """Populate from the TOML table.

        Parameters
        ----------
        sec : dict
            The table `[corrections.color_statistics_illumination]`.
        roi_registry : RoiRegistry, optional
            Registry the keys in `rois` and `no_rois` must resolve in.

        Returns
        -------
        ColorStatisticsIlluminationCorrectionConfig
            Self.

        Raises
        ------
        ValueError
            For unknown regions, invalid patches, negative smoothing, invalid
            quantile levels or weights, or non-positive numerical options.

        """
        context = "[corrections.color_statistics_illumination]"
        self.regions = load_choice(sec, "regions", self.regions, RegionName, context)
        self.labels = [int(k) for k in sec.get("labels", self.labels)]
        for key in ("rois", "no_rois"):
            keys = _load_roi_key_list(
                sec,
                key,
                context=f"corrections.color_statistics_illumination.{key}",
                roi_registry=roi_registry,
            )
            setattr(self, key, keys)
        patches = sec.get("patches", list(self.patches))
        if len(patches) != 2 or min(int(p) for p in patches) < 1:
            raise ValueError(
                f"{context} patches must be 2 positive integers, got {patches!r}"
            )
        self.patches = (int(patches[0]), int(patches[1]))
        self.min_cover = float(sec.get("min_cover", self.min_cover))
        if not 0 < self.min_cover <= 1:
            raise ValueError(
                f"{context} min_cover must be in (0, 1], got {self.min_cover}"
            )
        self.smoothing = float(sec.get("smoothing", self.smoothing))
        if self.smoothing < 0:
            raise ValueError(f"{context} smoothing must be >= 0, got {self.smoothing}")
        quantiles = sec.get("quantiles", self.quantiles)
        try:
            self.quantiles = list(check_levels(tuple(quantiles)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{context} quantiles: {error}") from error
        if not self.quantiles:
            raise ValueError(f"{context} quantiles must not be empty.")
        self.quantile_weights = load_choice(
            sec, "quantile_weights", self.quantile_weights, QuantileWeights, context
        )
        self.min_median = float(sec.get("min_median", self.min_median))
        if not self.min_median > 0:
            raise ValueError(
                f"{context} min_median must be positive, got {self.min_median}"
            )
        self.map_resolution = float(sec.get("map_resolution", self.map_resolution))
        if not 0 < self.map_resolution <= 1:
            raise ValueError(
                f"{context} map_resolution must be in (0, 1], "
                f"got {self.map_resolution}"
            )
        return self


@dataclass
class AxisIlluminationCorrectionConfig:
    """Illumination correction beyond a gain per channel: an affine map per patch.

    Per patch of the baseline (after the illumination correction, if one is active), the
    colours of every region are reduced to points along their main axis (levels of
    `AxisQuantiles`); an affine colour map per patch, ``c -> expm(Lambda) c + b``, moves
    them onto the points of the region over all its patches. Lambda and b are
    interpolated smoothly between the patch centres and applied to every image. It
    corrects what a gain per channel cannot: a light whose colour turns over the rig
    (e.g. two lamps of different spectra seen through overlapping camera channels).

    Config section (TOML)::

        [corrections.axis_illumination]
        regions = "facies"   # or "labels", "global"
        labels = [1, 2]      # region IDs to fit on; empty: all
        rois = []            # [[roi]] keys to fit inside; empty: everywhere
        no_rois = ["water"]  # [[roi]] keys never to fit on
        patches = [10, 20]
        min_cover = 0.02
        levels = [10, 50, 90]  # points along the axis (percent); at least two
        damping = 1.0        # larger: smoother and weaker
        # Numerical option; the default suits all usual rigs.
        map_resolution = 0.125

    """

    regions: RegionName = field(
        default="facies",
        metadata={
            "name": "Regions",
            "help": (
                "Regions of one true colour each: 'facies' (default; layers of one "
                "sand share their reference points), 'labels' or 'global'. With "
                "labels, light that differs between the layers stays in their own "
                "references and is not corrected."
            ),
            "options": list(get_args(RegionName)),
        },
    )
    """Regions of one true colour each, one of `RegionName`."""
    labels: list[int] = field(
        default_factory=list,
        metadata={
            "name": "Labels",
            "help": (
                "IDs of the regions (see Regions) the map is fitted on, e.g. the sand "
                "layers; empty: all. The map applies to the whole image."
            ),
            "placeholder": "e.g., [1, 2]",
        },
    )
    """IDs of the regions the map is fitted on; empty: all."""
    rois: list[str] = field(
        default_factory=list,
        metadata={
            "name": "ROIs",
            "help": (
                "Box or polygon ROIs the map is fitted inside, e.g. the sand without "
                "the frame edges; empty: everywhere. The map applies to the whole image."
            ),
            "widget": "key_list",
            "key_list_sources": ROI_SOURCES,
        },
    )
    """Registry keys of the ROIs the map is fitted inside; empty: everywhere."""
    no_rois: list[str] = field(
        default_factory=list,
        metadata={
            "name": "No-ROIs (exclude)",
            "help": (
                "Box or polygon ROIs never fitted on, regardless of 'ROIs', e.g. "
                "shadows at the frame or a colour checker inside a sand layer."
            ),
            "widget": "key_list",
            "key_list_sources": ROI_SOURCES,
        },
    )
    """Registry keys of the ROIs never fitted on."""
    patches: tuple[int, int] = field(
        default=(10, 20),
        metadata={
            "name": "Patches",
            "help": (
                "Number of patches (rows, cols). Coarser than for a gain per channel: "
                "the main axis of a colour cloud needs more pixels than a median."
            ),
        },
    )
    """Number of patches ``(rows, cols)``."""
    min_cover: float = field(
        default=MIN_COVER,
        metadata={
            "name": "Minimum cover",
            "help": (
                "Share of a patch (0-1) a region must cover to count; patches not "
                "covered enough by any region take the map of their neighbours."
            ),
        },
    )
    """Share of a patch a region must cover to count."""
    levels: list[float] = field(
        default_factory=lambda: [10.0, 50.0, 90.0],
        metadata={
            "name": "Levels along the axis (%)",
            "help": (
                "Points along the main axis of each region's colours (percentiles of "
                "the projection), at least two: [10, 50, 90] (default) are the dark "
                "end, the middle and the bright end."
            ),
            "placeholder": "e.g., [10, 50, 90]",
        },
    )
    """Levels (percent) of the points along the axis; at least two."""
    damping: float = field(
        default=DAMPING,
        metadata={
            "name": "Damping",
            "help": (
                "Pulls the map towards the identity, relative to the spread of a "
                "patch's points. Larger: smoother and weaker; smaller: follows the "
                "patches closer, also their noise. Default 1; raise it (up to about "
                "3) if tracer colours ripple."
            ),
        },
    )
    """Damping of the linear part, relative to the spread of a patch's points."""
    map_resolution: float = field(
        default=MAP_RESOLUTION,
        metadata={
            "name": "Map resolution (numerical)",
            "help": (
                "Fraction of the image resolution the map is evaluated on before "
                "it is interpolated bilinearly to every pixel (1: every pixel). "
                "Numerical; the default 0.125 suits all usual rigs."
            ),
        },
    )
    """Resolution of the raster the map is evaluated on (fraction of the image)."""

    def load(
        self, sec: dict, roi_registry: "RoiRegistry | None" = None
    ) -> "AxisIlluminationCorrectionConfig":
        """Populate from the TOML table.

        Parameters
        ----------
        sec : dict
            The table `[corrections.axis_illumination]`.
        roi_registry : RoiRegistry, optional
            Registry the keys in `rois` and `no_rois` must resolve in.

        Returns
        -------
        AxisIlluminationCorrectionConfig
            Self.

        Raises
        ------
        ValueError
            For unknown regions, invalid patches, fewer than two or invalid levels, or
            non-positive damping or coarse width.

        """
        context = "[corrections.axis_illumination]"
        self.regions = load_choice(sec, "regions", self.regions, RegionName, context)
        self.labels = [int(k) for k in sec.get("labels", self.labels)]
        for key in ("rois", "no_rois"):
            keys = _load_roi_key_list(
                sec,
                key,
                context=f"corrections.axis_illumination.{key}",
                roi_registry=roi_registry,
            )
            setattr(self, key, keys)
        patches = sec.get("patches", list(self.patches))
        if len(patches) != 2 or min(int(p) for p in patches) < 1:
            raise ValueError(
                f"{context} patches must be 2 positive integers, got {patches!r}"
            )
        self.patches = (int(patches[0]), int(patches[1]))
        self.min_cover = float(sec.get("min_cover", self.min_cover))
        if not 0 < self.min_cover <= 1:
            raise ValueError(
                f"{context} min_cover must be in (0, 1], got {self.min_cover}"
            )
        levels = sec.get("levels", self.levels)
        try:
            self.levels = list(check_levels(tuple(levels)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{context} levels: {error}") from error
        if len(self.levels) < 2:
            raise ValueError(f"{context} levels must hold at least two levels.")
        self.damping = float(sec.get("damping", self.damping))
        if not self.damping > 0:
            raise ValueError(f"{context} damping must be positive, got {self.damping}")
        self.map_resolution = float(sec.get("map_resolution", self.map_resolution))
        if not 0 < self.map_resolution <= 1:
            raise ValueError(
                f"{context} map_resolution must be in (0, 1], "
                f"got {self.map_resolution}"
            )
        return self


_ROI_SECTIONS = ("drift", "color", "color_statistics_illumination", "axis_illumination")
"""Correction sections whose `load` resolves ROI keys in the registry."""

_CORRECTION_CLASSES: dict[str, type] = {
    "type": TypeCorrectionConfig,
    "resize": ResizeConfig,
    "drift": DriftCorrectionConfig,
    "curvature": CurvatureCorrectionConfig,
    "color": ColorCorrectionConfig,
    "relative_color": RelativeColorCorrectionConfig,
    "illumination": IlluminationCorrectionConfig,
    "patchwise_illumination": PatchwiseIlluminationCorrectionConfig,
    "color_statistics_illumination": ColorStatisticsIlluminationCorrectionConfig,
    "axis_illumination": AxisIlluminationCorrectionConfig,
}

ILLUMINATION_SECTIONS = (
    "illumination",
    "patchwise_illumination",
    "color_statistics_illumination",
)
"""Correction sections of which at most one may be active (illumination corrections).
The axis-based correction (`axis_illumination`) is not one of them: it follows any of
them, or stands alone."""


@dataclass
class CorrectionsConfig:
    """Configuration for image corrections.

    This class manages configuration for various image corrections that can be applied
    during rig setup. Each correction type has its own configuration class that handles
    type-specific settings.

    Attributes
    ----------
    type
        TypeCorrectionConfig for type conversion correction (default: None).
        Converts image to a specified numpy floating-point type (e.g., float32, float64).
    resize
        ResizeConfig for resize correction (default: None).
        Resizes images to a target shape or scale.
    drift
        DriftCorrectionConfig for drift correction (default: None).
        Corrects color drift based on color checker position.
    curvature
        CurvatureCorrectionConfig for curvature correction (default: None).
        Corrects lens distortion based on laser grid configuration.
    color
        ColorCorrectionConfig for color correction (default: None).
        Applies color correction based on color checker position.
    relative_color
        Enable relative color correction based on color checker
        (default: False). Boolean flag for enabling/disabling.
    illumination
        Enable illumination correction.
    patchwise_illumination
        PatchwiseIlluminationCorrectionConfig for patchwise
        illumination correction (default: None). Corrects illumination variations
        across the image using patchwise interpolation.
    color_statistics_illumination
        ColorStatisticsIlluminationCorrectionConfig (default: None): gain per colour
        channel from quantiles (default: the median) of the colour of the regions per
        patch.
    axis_illumination
        AxisIlluminationCorrectionConfig (default: None): affine colour map per patch
        from points along the main axis of the colours of the regions, after the
        illumination correction (if any).
    """

    # Configuration objects for each correction type
    type: TypeCorrectionConfig | None = field(
        default=None, metadata={"name": "Type correction", "active_list_key": "active"}
    )
    resize: ResizeConfig | None = field(
        default=None,
        metadata={"name": "Resize correction", "active_list_key": "active"},
    )
    drift: DriftCorrectionConfig | None = field(
        default=None, metadata={"name": "Drift correction", "active_list_key": "active"}
    )
    curvature: CurvatureCorrectionConfig | None = field(
        default=None,
        metadata={
            "name": "Curvature correction",
            "active_list_key": "active",
            "loadable": "curvature",
        },
    )
    color: ColorCorrectionConfig | None = field(
        default=None, metadata={"name": "Color correction", "active_list_key": "active"}
    )
    relative_color: RelativeColorCorrectionConfig | None = field(
        default=None,
        metadata={"name": "Relative color correction", "active_list_key": "active"},
    )
    illumination: IlluminationCorrectionConfig | None = field(
        default=None,
        metadata={"name": "Illumination correction", "active_list_key": "active"},
    )
    patchwise_illumination: PatchwiseIlluminationCorrectionConfig | None = field(
        default=None,
        metadata={
            "name": "Patchwise illumination correction",
            "active_list_key": "active",
        },
    )
    color_statistics_illumination: (
        ColorStatisticsIlluminationCorrectionConfig | None
    ) = field(
        default=None,
        metadata={
            "name": "Illumination correction (colour statistics)",
            "active_list_key": "active",
        },
    )
    axis_illumination: AxisIlluminationCorrectionConfig | None = field(
        default=None,
        metadata={
            "name": "Illumination correction (axis, affine per patch)",
            "active_list_key": "active",
        },
    )

    inactive: dict[str, Any] = field(
        default_factory=dict, repr=False, metadata={"hidden": True}
    )
    """Parsed sub-configs for corrections present in the TOML but deactivated via
    `active`. Kept so tuned parameters survive toggling a correction off
    (not consumed by the correction pipeline — see `get_parsed`)."""

    def get_parsed(self, name: str) -> Any | None:
        """Return the parsed sub-config for `name`, active or not (GUI use)."""
        return getattr(self, name, None) or self.inactive.get(name)

    def load(
        self,
        path: Path | list[Path],
        roi_registry: "RoiRegistry | None" = None,
    ) -> "CorrectionsConfig":
        """Load correction configuration from TOML file.

        Parameters
        ----------
        path : Path | list[Path]
            Path to TOML config file.
        roi_registry : RoiRegistry, optional
            ROI registry to resolve named ROI keys against, for corrections that
            support them (`_ROI_SECTIONS`).

        Returns
        -------
            Self with loaded configuration.
        """
        sec = _get_section_from_toml(path, "corrections")

        # Parse all correction sub-tables; active list decides exposure
        active = sec.get("active")  # None => all present are active
        for name, cls in _CORRECTION_CLASSES.items():
            sub_sec = sec.get(name)
            if not sub_sec:
                continue
            if name in _ROI_SECTIONS:
                parsed = cls().load(sub_sec, roi_registry=roi_registry)
            elif name == "resize":
                parsed = cls().load(sub_sec, context="corrections.resize")
            else:
                parsed = cls().load(sub_sec)
            is_active = active is None or name in active
            if is_active:
                setattr(self, name, parsed)
            else:
                self.inactive[name] = parsed

        patchwise_illumination_sec = sec.get("patchwise_illumination")
        if patchwise_illumination_sec:
            self.patchwise_illumination = PatchwiseIlluminationCorrectionConfig().load(
                patchwise_illumination_sec
            )

        # Identify active corrections
        active_corrections = sec.get("active_corrections", None)
        if active_corrections is not None:
            raise NotImplementedError("active_corrections is not implemented yet.")

        return self
