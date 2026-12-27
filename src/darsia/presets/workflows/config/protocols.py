"""Protocol configuration for the setup.

DarSIA reads three protocols — imaging, injection and pressure/temperature — and
the rule for the start of the experiment; each one owns its own fields, defaults and
parsing here. :class:`ProtocolsConfig` gathers all four.

They are *mixed in* rather than nested, which keeps the TOML flat under a single
``[protocols]`` table. Nesting would collide with ``[protocols.imaging]``, which is
already the per-folder imaging-protocol table, and would break every existing run
config. Base classes are therefore listed in reverse order, since a dataclass
collects inherited fields in reverse-MRO order and the field order drives the GUI
layout.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .utils import _get_section_from_toml, _normalize_mode

logger = logging.getLogger(__name__)

_SUPPORTED_IMAGING_MODES = {"exif", "ctime", "interval", "Load from CSV"}
_SUPPORTED_START_REFERENCES = {"first_image", "baseline", "fixed", "image"}
_SUPPORTED_EXPERIMENT_STARTS = {
    "injection start",
    "first image",
    "baseline",
    "image",
    "date",
}
_SUPPORTED_PRESSURE_TEMPERATURE_MODES = {"constant", "Load from CSV"}
_SUPPORTED_INJECTION_MODES = {"constant", "Load from CSV", "none"}
_SUPPORTED_INJECTION_RATE_UNITS = {
    "kg/s",
    "g/s",
    "g/min",
    "g/hr",
    "mL/s",
    "mL/min",
    "mL/hr",
}


def _parse_protocol_value(
    value: str | Path | list[str] | tuple[str, str],
) -> Path | tuple[Path, str]:
    """Normalize a protocol entry to a path, or a (path, sheet) pair."""
    if isinstance(value, (list, tuple)):
        return (Path(value[0]), value[1])
    if isinstance(value, (str, Path)):
        return Path(value)
    raise ValueError(
        "Protocol value must be a string, Path, or a list of [path, sheet]."
    )


@dataclass
class ImagingProtocolConfig:
    """Which image was taken when: the imaging protocol and how to build it.

    Also owns the imaging anchor (`start_reference`), since that is a statement about
    the imaging timeline: interval-mode timestamps are anchored to it. The start of
    the experiment is chosen separately
    (:class:`ExperimentStartConfig`).
    """

    imaging: dict[Path, Path | tuple[Path, str]] | None = field(
        default=None,
        metadata={
            "name": "Imaging protocol",
            "help": (
                "Table mapping each data folder to its imaging-protocol file, "
                "or [file, sheet]. Always a table — one row per folder, even "
                "with a single folder. The folder column mirrors [data].folders "
                "and is not editable here; add or remove folders in the Data tab."
            ),
            "widget": "path_map",
            "key_source": "data.folders",
            "group": "Image registry",
        },
    )
    """Per-folder mapping from data folder to imaging protocol file, or (file, sheet)."""
    blacklist: Path | tuple[Path, str] | dict[Path, Path | tuple[Path, str]] | None = (
        field(
            default=None,
            metadata={
                "name": "Blacklist",
                "help": (
                    "Table mapping each data folder to its blacklist file (listing "
                    "images to exclude), or [file, sheet]. A folder with no entry "
                    "has no blacklist. The folder column mirrors [data].folders and "
                    "is not editable here; add or remove folders in the Data tab."
                ),
                "widget": "path_map",
                "key_source": "data.folders",
                "group": "Image registry",
            },
        )
    )
    """Per-folder mapping from data folder to blacklist file, or (file, sheet).
    A single bare value is also accepted for single-folder configs."""
    imaging_mode: str = field(
        default="exif",
        metadata={
            "name": "Imaging mode",
            "help": (
                "Datetime extraction mode for imaging protocol setup. 'exif'/"
                "'ctime' read each image's real timestamp (auto from metadata); "
                "'interval' computes timestamps from a prescribed cadence instead "
                "(see 'Imaging interval'); 'Load from CSV' leaves an existing "
                "imaging protocol file alone (author it by hand instead)."
            ),
            "options": ["exif", "ctime", "interval", "Load from CSV"],
            "group": "Image registry",
        },
    )
    """Datetime extraction mode for imaging protocol setup: 'exif', 'ctime',
    'interval' (prescribed time increments, no per-file reads), or 'Load from CSV'."""
    imaging_interval_seconds: dict[Path, float] | None = field(
        default=None,
        metadata={
            "name": "Imaging interval",
            "help": (
                "Table mapping each data folder to a fixed imaging interval in "
                "seconds, used when Imaging mode is 'interval'. One uniform "
                "interval per folder. The folder column mirrors [data].folders "
                "and is not editable here; add or remove folders in the Data tab."
            ),
            "widget": "number_map",
            "key_source": "data.folders",
            "group": "Image registry",
            "depends_on": {"field": "imaging_mode", "value": "interval"},
        },
    )
    """Per-folder fixed imaging interval in seconds (interval mode only)."""
    start_reference: str = field(
        default="first_image",
        metadata={
            "name": "Imaging anchor",
            "help": (
                "What anchors the timestamps of interval-mode imaging: the first "
                "image in each folder, the configured baseline image, a fixed "
                "datetime, or a specific reference image. Not the start of the "
                "experiment (time zero), which has its own setting."
            ),
            "options": ["first_image", "baseline", "fixed", "image"],
            "group": "Image registry",
        },
    )
    """What anchors interval-mode imaging: 'first_image', 'baseline', 'fixed', or
    'image'."""
    start_reference_fixed: str | None = field(
        default=None,
        metadata={
            "name": "Fixed anchor time",
            "help": "ISO-8601 datetime to use as the anchor (start_reference='fixed').",
            "placeholder": "e.g., 2023-10-31 11:08:28",
            "depends_on": {"field": "start_reference", "value": "fixed"},
            "group": "Image registry",
        },
    )
    """ISO-8601 datetime string used as the anchor when start_reference='fixed'."""
    start_reference_image: Path | None = field(
        default=None,
        metadata={
            "name": "Anchor image",
            "help": "Image file to use as the anchor (start_reference='image').",
            "widget": "file",
            "depends_on": {"field": "start_reference", "value": "image"},
            "group": "Image registry",
        },
    )
    """Reference image used as the anchor when start_reference='image'."""

    def load_imaging(self, sec: dict) -> None:
        """Read the imaging keys from a flat [protocols] section."""
        try:
            imaging_protocol = sec["imaging"]
            if not isinstance(imaging_protocol, dict):
                raise ValueError(
                    "[protocols].imaging must be a per-folder table:\n"
                    '[protocols.imaging]\n"<folder>" = "<path>" or ["<path>", "<sheet>"]\n'
                    "A bare scalar value is no longer supported."
                )
            self.imaging = {
                Path(folder): _parse_protocol_value(protocol)
                for folder, protocol in imaging_protocol.items()
            }
        except KeyError:
            self.imaging = None

        try:
            blacklist_protocol = sec["blacklist"]
            if isinstance(blacklist_protocol, dict):
                self.blacklist = {
                    Path(folder): _parse_protocol_value(protocol)
                    for folder, protocol in blacklist_protocol.items()
                }
            elif isinstance(blacklist_protocol, str) and not blacklist_protocol.strip():
                self.blacklist = None
            else:
                self.blacklist = _parse_protocol_value(blacklist_protocol)
        except KeyError:
            self.blacklist = None

        self.imaging_mode = _normalize_mode(
            sec.get("imaging_mode", sec.get("mode", "exif")),
            _SUPPORTED_IMAGING_MODES,
            key="[protocols].imaging_mode",
        )

        imaging_interval_seconds = sec.get("imaging_interval_seconds")
        if isinstance(imaging_interval_seconds, dict) and imaging_interval_seconds:
            self.imaging_interval_seconds = {
                Path(folder): float(value)
                for folder, value in imaging_interval_seconds.items()
            }
        else:
            self.imaging_interval_seconds = None

        self.start_reference = str(sec.get("start_reference", "first_image")).lower()
        if self.start_reference not in _SUPPORTED_START_REFERENCES:
            raise ValueError(
                "Start reference must be one of "
                f"{sorted(_SUPPORTED_START_REFERENCES)} via [protocols].start_reference."
            )

        start_reference_fixed = sec.get("start_reference_fixed")
        self.start_reference_fixed = (
            str(start_reference_fixed).strip()
            if start_reference_fixed and str(start_reference_fixed).strip()
            else None
        )

        start_reference_image = sec.get("start_reference_image")
        self.start_reference_image = (
            Path(start_reference_image)
            if start_reference_image and str(start_reference_image).strip()
            else None
        )


@dataclass
class InjectionProtocolConfig:
    """When injection ran, where, and at what rate."""

    injection_mode: str = field(
        default="none",
        metadata={
            "name": "Injection mode",
            "help": (
                "'none' (the default): no injection protocol, for an experiment "
                "without injection; the injected amounts and the rescaled products "
                "are then unavailable, and the calibration shows the detected amounts "
                "only. 'constant': a single row from the rate and coordinates below, "
                "from time zero (the start of the experiment) to the last image. "
                "'Load from CSV': the injection-protocol file below, input only; an "
                "empty (header-only) template is written if it does not exist yet. "
                "The protocol setup stores the protocol in "
                "<results>/setup/protocols, which the analyses use; run it again "
                "after changes here."
            ),
            "options": ["none", "constant", "Load from CSV"],
            "group": "Operating conditions",
        },
    )
    """Injection mode: 'none', 'constant' or 'Load from CSV'."""
    injection: Path | tuple[Path, str] | None = field(
        default=None,
        metadata={
            "name": "Injection protocol",
            "help": (
                "Path to the injection-protocol file, or [file, sheet] (mode 'Load "
                "from CSV' only)."
            ),
            "widget": "file",
            "depends_on": {"field": "injection_mode", "value": "Load from CSV"},
            "group": "Operating conditions",
            "table_viewer": "csv",
        },
    )
    """Path to the injection protocol file or (file, sheet)
    (injection_mode='Load from CSV' only)."""
    injection_rate_unit: str = field(
        default="kg/s",
        metadata={
            "name": "Injection rate unit",
            "help": (
                "Unit the rate below is entered in; picks the matching csv "
                "column of the constant protocol. mL/s, mL/min and mL/hr are "
                "volumetric: the protocol then provides the injected volume "
                "(for example for a tracer); a mass additionally needs the "
                "fluid density below. sccm is only accepted in a hand-authored "
                "'Load from CSV' protocol file, together with a density column."
            ),
            "options": sorted(_SUPPORTED_INJECTION_RATE_UNITS),
            "depends_on": {"field": "injection_mode", "value": "constant"},
            "group": "Operating conditions",
        },
    )
    """Unit injection_rate is entered in."""
    injection_rate: float = field(
        default=0.0,
        metadata={
            "name": "Injection rate",
            "help": (
                "Constant injection rate (a mass or a volume rate, depending on "
                "the unit selected above)."
            ),
            "depends_on": {"field": "injection_mode", "value": "constant"},
            "group": "Operating conditions",
        },
    )
    """Constant injection rate, in injection_rate_unit (injection_mode='constant' only)."""
    injection_density: float = field(
        default=0.0,
        metadata={
            "name": "Injection fluid density (kg/m3)",
            "help": (
                "Optional density of the injected fluid. With it, a volumetric "
                "injection rate (mL/s, mL/min or mL/hr) also gives an injected "
                "mass; leave it at 0 for a tracer, where the mass follows from "
                "the fluid model. Ignored for mass-based units (kg/s, g/s, "
                "g/min, g/hr)."
            ),
            "depends_on": {"field": "injection_mode", "value": "constant"},
            "group": "Operating conditions",
        },
    )
    """Injected fluid density in kg/m3 (optional; volumetric rate units only, 0 = none)."""
    injection_coordinates: tuple[float, float] = field(
        default=(0.0, 0.0),
        metadata={
            "name": "Injection coordinates (m)",
            "help": (
                "Constant injection location (x, y) in meters — Cartesian "
                "coordinates in the same physical frame as [rig].width/height, not "
                "pixels."
            ),
            "depends_on": {"field": "injection_mode", "value": "constant"},
            "group": "Operating conditions",
        },
    )
    """Constant injection (x, y) in meters (injection_mode='constant' only)."""

    def load_injection(self, sec: dict) -> None:
        """Read the injection keys from a flat [protocols] section."""
        try:
            injection_protocol = sec["injection"]
            if isinstance(injection_protocol, str) and not injection_protocol.strip():
                self.injection = None
            else:
                self.injection = _parse_protocol_value(injection_protocol)
        except KeyError:
            self.injection = None

        # A file without a mode would silently be no injection. With a mode, a file
        # is only read in mode 'Load from CSV' (the GUI keeps the values of hidden
        # fields)
        if "injection_mode" not in sec and self.injection is not None:
            raise ValueError(
                "[protocols].injection is set, but injection_mode is not: the default "
                "'none' means no injection protocol. Set injection_mode = 'Load from "
                "CSV' to use the file, and experiment_start = 'injection start' to "
                "count time from the injection; or remove [protocols].injection."
            )
        self.injection_mode = _normalize_mode(
            sec.get("injection_mode", "none"),
            _SUPPORTED_INJECTION_MODES,
            key="[protocols].injection_mode",
        )

        self.injection_rate_unit = _normalize_mode(
            sec.get("injection_rate_unit", "kg/s"),
            _SUPPORTED_INJECTION_RATE_UNITS,
            key="[protocols].injection_rate_unit",
        )
        self.injection_rate = float(sec.get("injection_rate", 0.0))
        self.injection_density = float(sec.get("injection_density", 0.0))

        injection_coordinates = sec.get("injection_coordinates", (0.0, 0.0))
        if len(injection_coordinates) != 2:
            raise ValueError(
                "[protocols].injection_coordinates must have exactly 2 entries "
                f"(x, y), got {injection_coordinates!r}."
            )
        self.injection_coordinates = tuple(
            float(value) for value in injection_coordinates
        )

    def injection_protocol(self) -> Path | tuple[Path, str] | None:
        """The injection protocol of the user, input of the protocol setup: the file
        in mode 'Load from CSV', None in the modes 'none' and 'constant'.

        Raises
        ------
        ValueError
            If the mode is 'Load from CSV' and no file is set.
        """
        if self.injection_mode != "Load from CSV":
            return None
        if self.injection is None:
            raise ValueError(
                "[protocols].injection_mode = 'Load from CSV' needs "
                "[protocols].injection: set the file, or choose injection_mode = "
                "'constant' or 'none' (no injection)."
            )
        return self.injection


def _parse_experiment_start_date(value: str | None) -> datetime:
    """The date of [protocols].experiment_start_date, without a time zone.

    Raises
    ------
    ValueError
        If the date is missing, cannot be read, or has a time zone (the dates of
        images have none).
    """
    example = "e.g. '2026-01-01 12:00:00'"
    if value is None:
        raise ValueError(
            "[protocols].experiment_start = 'date' requires "
            f"[protocols].experiment_start_date, {example}."
        )
    try:
        date = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            f"[protocols].experiment_start_date {value!r} is not a date: use {example}."
        ) from error
    if date.tzinfo is not None:
        raise ValueError(
            f"[protocols].experiment_start_date {value!r} has a time zone: give the "
            f"local date without one, like the dates of the images, {example}."
        )
    return date


@dataclass
class ExperimentStartConfig:
    """When time zero is: the start of the experiment, from which relative times
    count. The protocol setup stores it in `<results>/setup/protocols/experiment.json`.
    """

    experiment_start: str = field(
        default="baseline",
        metadata={
            "name": "Time zero",
            "help": (
                "What defines the start of the experiment, from which relative times "
                "count ([[data_interval]] and the time of the results): the baseline "
                "image (the default), the first image in the imaging protocols or a "
                "chosen image (their dates in the imaging protocols), the earliest "
                "start in the injection protocol (needs injection mode 'Load from "
                "CSV'; a constant injection starts at time zero), or a date given here. "
                "The protocol setup stores it in "
                "<results>/setup/protocols/experiment.json; after changing this, "
                "store it again (Preprocessing → Start of the experiment, or the "
                "wizard's last step)."
            ),
            "options": ["baseline", "first image", "image", "injection start", "date"],
            "group": "Experiment start",
        },
    )
    """Rule for the start of the experiment: 'baseline', 'first image', 'image',
    'injection start' or 'date'."""
    experiment_start_image: Path | None = field(
        default=None,
        metadata={
            "name": "Image at time zero",
            "help": (
                "Image whose date in the imaging protocols is the start of the "
                "experiment (experiment_start='image')."
            ),
            "widget": "file",
            "depends_on": {"field": "experiment_start", "value": "image"},
            "group": "Experiment start",
        },
    )
    """Image whose date is the start, when experiment_start='image'."""
    experiment_start_date: str | None = field(
        default=None,
        metadata={
            "name": "Date at time zero",
            "help": (
                "Date and time of the start of the experiment, without a time zone "
                "(experiment_start='date')."
            ),
            "placeholder": "e.g., 2026-01-01 12:00:00",
            "depends_on": {"field": "experiment_start", "value": "date"},
            "group": "Experiment start",
        },
    )
    """ISO date of the start, when experiment_start='date'."""

    def load_experiment_start(self, sec: dict) -> None:
        """Read the keys of the start of the experiment from a flat [protocols]
        section, and check those the chosen rule needs."""
        self.experiment_start = _normalize_mode(
            sec.get("experiment_start", "baseline"),
            _SUPPORTED_EXPERIMENT_STARTS,
            key="[protocols].experiment_start",
        )

        image = sec.get("experiment_start_image")
        self.experiment_start_image = (
            Path(image) if image and str(image).strip() else None
        )
        if self.experiment_start == "image" and self.experiment_start_image is None:
            raise ValueError(
                "[protocols].experiment_start = 'image' requires "
                "[protocols].experiment_start_image."
            )

        # A TOML date without quotes is read as a datetime; keep the text form
        date = sec.get("experiment_start_date")
        self.experiment_start_date = (
            str(date).strip() if date and str(date).strip() else None
        )
        if self.experiment_start == "date":
            _parse_experiment_start_date(self.experiment_start_date)


@dataclass
class PressureTemperatureProtocolConfig:
    """The pressure and temperature conditions over the run."""

    pressure_temperature_mode: str = field(
        default="constant",
        metadata={
            "name": "Pressure/Temperature mode",
            "help": (
                "'constant' uses the values below for the whole run; 'Load from CSV' "
                "reads the pressure-temperature protocol file below. The protocol setup "
                "stores the protocol in <results>/setup/protocols, which the analyses "
                "use; run it again after changes here."
            ),
            "options": ["constant", "Load from CSV"],
            "group": "Experimental conditions",
        },
    )
    """Pressure/temperature mode: 'constant' (the values below) or 'Load from CSV'."""
    pressure_temperature: Path | tuple[Path, str] | None = field(
        default=None,
        metadata={
            "name": "Pressure/Temperature protocol",
            "help": (
                "Path to the pressure-temperature protocol file, or [file, sheet] "
                "(mode 'Load from CSV' only). Used for all fluids: densities (and CO2 "
                "solubility) depend on pressure and temperature, including their "
                "gradients. Columns pressure_bar, temperature_celsius, "
                "pressure_gradient_bar, temperature_gradient_celsius, and one time "
                "column whose header names its format: datetime (dates), or the time "
                "since the start of the experiment as time_s, time_min, time_h, "
                "time_hh:mm, time_hh:mm:ss or time_dd:hh:mm:ss."
            ),
            "depends_on": {
                "field": "pressure_temperature_mode",
                "value": "Load from CSV",
            },
            "widget": "file",
            "group": "Experimental conditions",
            "table_viewer": "csv",
        },
    )
    """Path to the pressure-temperature protocol file or (file, sheet)
    (pressure_temperature_mode='Load from CSV' only)."""
    pressure_bar: float = field(
        default=1.013,
        metadata={
            "name": "Pressure (bar)",
            "help": "Pressure of the whole run.",
            "depends_on": {"field": "pressure_temperature_mode", "value": "constant"},
            "group": "Experimental conditions",
        },
    )
    """Constant pressure in bar (pressure_temperature_mode='constant' only)."""
    temperature_celsius: float = field(
        default=20.0,
        metadata={
            "name": "Temperature (C)",
            "help": "Temperature of the whole run.",
            "depends_on": {"field": "pressure_temperature_mode", "value": "constant"},
            "group": "Experimental conditions",
        },
    )
    """Constant temperature in Celsius (pressure_temperature_mode='constant' only)."""
    pressure_gradient_bar: float = field(
        default=0.0,
        metadata={
            "name": "Pressure gradient (bar/m)",
            "help": "Pressure gradient of the whole run, in bar per meter of height.",
            "depends_on": {"field": "pressure_temperature_mode", "value": "constant"},
            "group": "Experimental conditions",
        },
    )
    """Constant pressure gradient in bar per meter of height
    (pressure_temperature_mode='constant' only)."""
    temperature_gradient_celsius: float = field(
        default=0.0,
        metadata={
            "name": "Temperature gradient (C/m)",
            "help": "Temperature gradient of the whole run, in Celsius per meter of height.",
            "depends_on": {"field": "pressure_temperature_mode", "value": "constant"},
            "group": "Experimental conditions",
        },
    )
    """Constant temperature gradient in Celsius per meter of height
    (pressure_temperature_mode='constant' only)."""

    def load_pressure_temperature(self, sec: dict) -> None:
        """Read the pressure/temperature keys from a flat [protocols] section."""
        try:
            pressure_temperature_protocol = sec["pressure_temperature"]
            if (
                isinstance(pressure_temperature_protocol, str)
                and not pressure_temperature_protocol.strip()
            ):
                self.pressure_temperature = None
            else:
                self.pressure_temperature = _parse_protocol_value(
                    pressure_temperature_protocol
                )
        except KeyError:
            self.pressure_temperature = None

        self.pressure_temperature_mode = _normalize_mode(
            sec.get("pressure_temperature_mode", "constant"),
            _SUPPORTED_PRESSURE_TEMPERATURE_MODES,
            key="[protocols].pressure_temperature_mode",
        )

        self.pressure_bar = float(sec.get("pressure_bar", 1.013))
        self.temperature_celsius = float(sec.get("temperature_celsius", 20.0))
        self.pressure_gradient_bar = float(sec.get("pressure_gradient_bar", 0.0))
        self.temperature_gradient_celsius = float(
            sec.get("temperature_gradient_celsius", 0.0)
        )


@dataclass
class ProtocolsConfig(
    # Reverse order on purpose: dataclasses collect inherited fields in
    # reverse-MRO order, and that order is what the GUI renders top to bottom.
    PressureTemperatureProtocolConfig,
    InjectionProtocolConfig,
    ImagingProtocolConfig,
    ExperimentStartConfig,
):
    """All three protocols for a run and the start of the experiment, read from one
    flat [protocols] section."""

    def load(self, path: Path) -> "ProtocolsConfig":
        sec = _get_section_from_toml(path, "protocols")
        self.load_imaging(sec)
        self.load_injection(sec)
        self.load_experiment_start(sec)
        self.load_pressure_temperature(sec)
        return self

    def error(self):
        raise ValueError("Use [protocols] in the config file to load protocols.")
