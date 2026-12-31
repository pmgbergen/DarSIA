"""Setup utilities for protocol CSV files."""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
from natsort import natsorted, ns

import darsia
from darsia.experiment.protocols import (
    TIME_COLUMNS,
    _time_in_seconds,
    time_cells_as_text,
)
from darsia.presets.workflows.config.fluidflower_config import FluidFlowerConfig
from darsia.presets.workflows.config.protocols import _parse_experiment_start_date
from darsia.presets.workflows.config.sections import (
    list_required_sections,
    required_sections,
)
from darsia.presets.workflows.results_folder import (
    INJECTION,
    PRESSURE_TEMPERATURE,
    experiment_json,
    protocol_csv,
)

logger = logging.getLogger(__name__)

_SUPPORTED_MODES = {"exif", "ctime", "Uniform time steps", "Load from CSV"}

_UNIFORM_FORMATS = {
    1: TIME_COLUMNS["time_s"],
    2: TIME_COLUMNS["time_hh:mm"],
    3: TIME_COLUMNS["time_hh:mm:ss"],
}
"""Formats of the times of the mode 'Uniform time steps' by their number of parts:
S, HH:MM and HH:MM:SS."""


def get_modification_time(filepath: Path) -> datetime:
    """Get file modification time as datetime."""
    return datetime.fromtimestamp(filepath.stat().st_mtime)


def _extract_exif_datetime(path: Path) -> datetime | None:
    """Extract EXIF datetime from an image (as `darsia.imread` does)."""
    date = darsia.exif_date(path)
    if date is None:
        logger.warning("%s: No EXIF datetime found.", path.name)
    return date


def _protocol_path(protocol: Path | tuple[Path, str] | None) -> Path | None:
    """The file of a protocol entry of the config, a path or (file, sheet); None
    without an entry.

    Notes
    -----
    Only the file is needed here (to check it exists, or is a CSV); the protocols
    are read with their sheet.
    """
    if protocol is None:
        return None
    if isinstance(protocol, tuple):
        return Path(protocol[0])
    return Path(protocol)


def _imaging_protocol_paths(
    protocol: dict[Path, Path | tuple[Path, str]] | None,
    folders: list[Path],
) -> dict[Path, Path]:
    if protocol is None:
        return {}
    protocol_map = {
        Path(folder): _protocol_path(value) for folder, value in protocol.items()
    }
    missing = [folder for folder in folders if folder not in protocol_map]
    extra = [folder for folder in protocol_map if folder not in folders]
    if missing:
        raise ValueError(
            "Missing imaging protocol entries for folder(s): "
            + ", ".join(str(folder) for folder in missing)
        )
    if extra:
        raise ValueError(
            "Imaging protocol configured for unknown folder(s): "
            + ", ".join(str(folder) for folder in extra)
        )
    return {folder: path for folder, path in protocol_map.items() if path is not None}


def _assert_csv(path: Path, key: str) -> None:
    if path.suffix.lower() != ".csv":
        raise ValueError(
            f"Protocol '{key}' must be configured as CSV for setup generation: {path}"
        )


def _overwrite_conflicts(paths: Iterable[Path]) -> list[Path]:
    return [p for p in paths if p.exists()]


def _generation_targets(
    config: FluidFlowerConfig, imaging_targets: dict[Path, Path]
) -> list[Path]:
    """Files of the user that generation would overwrite, given the configured modes.

    Only generated imaging protocols: in mode 'Load from CSV' they are the user's and
    never written. The injection protocol of the user is never overwritten either (a
    missing one gets an empty template, which overwrites nothing); the stored
    protocols in <results>/setup/protocols are products of the setup, always
    rewritten.
    """
    if config.protocols.imaging_mode == "Load from CSV":
        return []
    return list(imaging_targets.values())


def preview_protocol_setup_conflicts(path: Path | list[Path]) -> list[Path]:
    """Return protocol target files that already exist."""
    config = FluidFlowerConfig(path, require_data=False, require_results=False)
    config.check("protocols")
    assert config.protocols is not None

    imaging_targets = _imaging_protocol_paths(
        config.protocols.imaging, config.data.folders
    )
    return _overwrite_conflicts(_generation_targets(config, imaging_targets))


def _extract_imaging_protocol_dataframe(
    files: list[Path], mode: str, root: Path
) -> pd.DataFrame:
    file_paths: list[str] = []
    date_times: list[datetime] = []

    for i, filename in enumerate(files):
        logger.info("Processing file %s / %s", i + 1, len(files))
        if mode == "exif":
            date_time = _extract_exif_datetime(filename)
        elif mode == "ctime":
            date_time = get_modification_time(filename)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'exif' or 'ctime'.")

        if date_time is None:
            logger.warning(
                "Skipping %s because no datetime could be extracted.", filename
            )
            continue
        file_paths.append(filename.relative_to(root).as_posix())
        date_times.append(date_time)

    if len(date_times) == 0:
        raise ValueError(
            "No datetimes could be extracted from images. "
            "Use [protocols].imaging_mode = 'ctime' or provide EXIF metadata."
        )

    return pd.DataFrame({"path": file_paths, "datetime": date_times})


def _seconds(value: str) -> float:
    """Seconds of a time in S, HH:MM or HH:MM:SS (`_UNIFORM_FORMATS`), negative with
    a leading minus; NaN for anything else.

    Notes
    -----
    The format follows from the number of colons; the parts are read as in the time
    columns of the protocols (`_time_in_seconds`): the last part may be fractional.
    """
    # TODO (time units): [[data_interval]] reads a bare number as hours
    # (`_convert_to_hours`), this reader as seconds; E2.10 brings the two together
    weights = _UNIFORM_FORMATS.get(value.count(":") + 1)
    if weights is None:
        return math.nan
    return _time_in_seconds(value, weights)


def _uniform_entry(table: dict[Path, str] | None, key: str, folder: Path) -> str:
    """The entry of a folder in a table of the mode 'Uniform time steps'.

    Raises
    ------
    ValueError
        If the folder has no entry.
    """
    if table is None or folder not in table:
        raise ValueError(
            f"[protocols.{key}] has no entry for the folder {folder}: the mode "
            "'Uniform time steps' needs the time of the first image and the time "
            "step of every folder."
        )
    return table[folder]


def _first_image_time(config: FluidFlowerConfig, folder: Path) -> float | datetime:
    """Time of the first image of a folder in the mode 'Uniform time steps': seconds
    since the start of the experiment, or a date.

    Raises
    ------
    ValueError
        If the folder has no entry, or its entry is neither a time since the start
        nor a date without a time zone.
    """
    key = "imaging_first_image_time"
    value = _uniform_entry(config.protocols.imaging_first_image_time, key, folder)
    seconds = _seconds(value)
    if math.isfinite(seconds):
        return seconds
    where = f"[protocols.{key}] of the folder {folder}"
    example = "e.g. '2026-01-01 12:00:00'"
    try:
        date = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            f"{where}: {value!r} is neither a time since the start of the experiment "
            "nor a date: give S, HH:MM or HH:MM:SS, e.g. '0' or '00:10', or a date, "
            f"{example}."
        ) from error
    if date.tzinfo is not None:
        raise ValueError(
            f"{where}: {value!r} has a time zone: give the local date without one, "
            f"like the dates of the images, {example}."
        )
    return date


def _time_step(config: FluidFlowerConfig, folder: Path) -> float:
    """Time step of a folder in the mode 'Uniform time steps', in seconds.

    Raises
    ------
    ValueError
        If the folder has no entry, or its entry is not a positive time in S, HH:MM
        or HH:MM:SS.
    """
    key = "imaging_time_step"
    value = _uniform_entry(config.protocols.imaging_time_step, key, folder)
    step = _seconds(value)
    if not (math.isfinite(step) and step > 0):
        raise ValueError(
            f"[protocols.{key}] of the folder {folder}: {value!r} is not a time step: "
            "give a positive time in S, HH:MM or HH:MM:SS, e.g. '600' or '00:10'."
        )
    return step


def _uniform_imaging_dataframe(
    files: list[Path], folder: Path, first: float | datetime, step: float
) -> pd.DataFrame:
    """Imaging protocol of a folder in the mode 'Uniform time steps': the image `i`
    (in the order of `files`) at the time of the first image plus `i` time steps,
    without reading the files.

    Parameters
    ----------
    files : list[Path]
        The images of the folder, in the order of their names.
    folder : Path
        The folder, to which the paths of the protocol are relative.
    first : float | datetime
        Time of the first image: seconds since the start of the experiment, or a date.
    step : float
        Time step in seconds.

    Returns
    -------
    pd.DataFrame
        The column `path` and one time column: `time_s` for a first image in time
        since the start, `datetime` for a dated first image.
    """
    paths = [file.relative_to(folder).as_posix() for file in files]
    if isinstance(first, datetime):
        dates = [first + timedelta(seconds=i * step) for i in range(len(files))]
        return pd.DataFrame({"path": paths, "datetime": dates})
    return pd.DataFrame(
        {"path": paths, "time_s": [first + i * step for i in range(len(files))]}
    )


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _store_user_table(source: Path | tuple[Path, str], path: Path) -> None:
    """Store a protocol of the user, a CSV or (file, sheet) of a spreadsheet, as CSV
    as given: a CSV with its text, a sheet with its time cells written in the format
    of their header (`time_cells_as_text`).

    Notes
    -----
    The analyses read one CSV in the format of the user, so a protocol from Excel is
    converted, with the times typed in Excel written as typed, and a CSV is kept as
    written, read as text.
    """
    if isinstance(source, tuple):
        df = pd.read_excel(source[0], sheet_name=source[1])
    else:
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    _write_csv(time_cells_as_text(df), path)


# Volumetric rate units. DarSIA's read side keeps the volume rate; a paired
# "density kg/m3" column is optional and only needed for a mass (see
# InjectionProtocol._load_protocol in experiment/protocols.py).
_VOLUMETRIC_INJECTION_RATE_UNITS = ("mL/s", "mL/min", "mL/hr")


def _write_constant_injection(
    path: Path,
    duration: float,
    rate: float,
    coordinates: tuple[float, float],
    rate_unit: str = "kg/s",
    density: float = 0.0,
) -> None:
    """Write a single-row injection protocol at a constant rate, in time since the
    start of the experiment: from time zero for `duration` seconds.

    `rate_unit` selects the csv column DarSIA's read side expects for that unit;
    the raw value is written as entered, unconverted. `density` (kg/m3) is only
    written when `rate_unit` is volumetric (mL/s, mL/min, mL/hr) and the density is
    positive: it lets DarSIA also derive an injected mass; without it the protocol
    only provides the injected volume.
    """
    rate_column = f"rate_{rate_unit}"
    columns = {
        "id": [1],
        "location_x": [coordinates[0]],
        "location_y": [coordinates[1]],
        "start_s": [0.0],
        "end_s": [duration],
        rate_column: [rate],
    }
    if rate_unit in _VOLUMETRIC_INJECTION_RATE_UNITS and density > 0:
        columns["density kg/m3"] = [density]
    df = pd.DataFrame(columns)
    _write_csv(df, path)


def _write_empty_injection_template(path: Path) -> None:
    """Write a header-only injection-protocol CSV, no guessed values.

    Used for injection_mode='Load from CSV' when no file exists yet: gives the user a
    correctly-shaped file to fill in by hand, rather than plausible-looking
    placeholder numbers (id=1, rate=0.0, etc.) that could be mistaken for real data.
    """
    df = pd.DataFrame(
        columns=["id", "location_x", "location_y", "start", "end", "rate_kg/s"]
    )
    _write_csv(df, path)


def _injection_start(config: FluidFlowerConfig) -> datetime:
    """Start of the first injection (`darsia.InjectionProtocol.injection_start`).

    Raises
    ------
    ValueError
        If the experiment has no injection protocol of the user (injection_mode
        'none' or 'constant'), the protocol file is missing, it has no injections,
        or their starts are not dates (times since the start cannot define it).
    """
    mode = config.protocols.injection_mode
    other_rule = "or choose another rule in [protocols].experiment_start"
    if mode == "none":
        raise ValueError(
            "The start of the experiment is the earliest injection start, but the "
            "experiment has no injection protocol ([protocols].injection_mode = "
            "'none'): choose another rule in [protocols].experiment_start."
        )
    if mode == "constant":
        raise ValueError(
            "The start of the experiment is the earliest injection start, but a "
            "constant injection ([protocols].injection_mode = 'constant') starts at "
            "the start of the experiment: choose the start itself in "
            "[protocols].experiment_start, for example the image or the date when "
            "the injection began."
        )
    injection = config.protocols.injection_protocol()
    assert injection is not None
    path = _protocol_path(injection)
    if not path.exists():
        raise ValueError(
            "The start of the experiment is the earliest injection start, but the "
            f"injection protocol {path} does not exist: run the protocol setup "
            f"(user_interface_preprocessing --protocol), {other_rule}."
        )
    try:
        start = darsia.InjectionProtocol.injection_start(injection)
    except ValueError as error:
        raise ValueError(
            f"The start of the experiment is the earliest injection start. {error} "
            "Or choose another rule in [protocols].experiment_start."
        ) from error
    if start is None:
        raise ValueError(
            "The start of the experiment is the earliest injection start, but the "
            f"injection protocol {path} has no injections: fill it in, {other_rule}."
        )
    return start


def _imaging_protocols(
    config: FluidFlowerConfig, start: datetime | None = None
) -> list[darsia.ImagingProtocol]:
    """The imaging protocols of all folders; a dated table has times since the start
    only if `start` is given.

    Raises
    ------
    FileNotFoundError
        If an imaging protocol does not exist yet.
    """
    values = list((config.protocols.imaging or {}).values())
    files = [_protocol_path(value) for value in values]
    missing = [str(file) for file in files if file is not None and not file.exists()]
    if missing:
        raise FileNotFoundError(
            "The start of the experiment is read from the imaging protocols, but "
            f"they do not exist yet ({', '.join(missing)}): run the protocol setup "
            "(user_interface_preprocessing --protocol)."
        )
    return [darsia.ImagingProtocol(value, start) for value in values]


_RULES_WITHOUT_IMAGE_DATES = (
    "choose a rule in [protocols].experiment_start that reads no dates of images: "
    "'date', or 'injection start' with dates in the injection protocol"
)
"""The rules for the start of the experiment with imaging protocols in time since
the start, for the messages."""


def _date_in_imaging_protocols(
    protocols: list[darsia.ImagingProtocol], image: Path, key: str
) -> datetime:
    """Date of an image in the first imaging protocol that lists it.

    Raises
    ------
    ValueError
        If no imaging protocol lists the image, or the one that lists it has times
        since the start, which cannot define the start.
    """
    for protocol in protocols:
        try:
            date = protocol.get_datetime(Path(image))
        except ValueError:
            continue
        if date is None:
            raise ValueError(
                f"The start of the experiment is the date of {key} {image}, but its "
                "imaging protocol has times since the start of the experiment, which "
                "cannot define the start: give dates (column 'datetime'), or "
                f"{_RULES_WITHOUT_IMAGE_DATES}."
            )
        return pd.Timestamp(date).to_pydatetime()
    raise ValueError(
        f"The start of the experiment is the date of {key} {image}, but no imaging "
        "protocol lists it."
    )


def experiment_start_by_rule(config: FluidFlowerConfig) -> tuple[datetime, str]:
    """Start of the experiment by the rule [protocols].experiment_start, and the rule.

    The rules are: the earliest start of the injection protocol ("injection start");
    the earliest date in the imaging protocols ("first image"); the date of the
    baseline or of [protocols].experiment_start_image in the imaging protocols
    ("baseline", "image"); [protocols].experiment_start_date ("date"). Dates of
    images come from the imaging protocols, which the protocol setup writes; the
    rules that read them need dated imaging protocols, since times since the start
    cannot define the start. The setup of the start stores it
    (`setup_experiment_start`); the experiment checks the stored start against it
    when it loads.

    Parameters
    ----------
    config : FluidFlowerConfig
        The config, with [data] and [protocols].

    Returns
    -------
    tuple[datetime, str]
        The start of the experiment and the rule that defines it.

    Raises
    ------
    ValueError
        If the rule finds no start, or reads the dates of images from an imaging
        protocol in time since the start.
    FileNotFoundError
        If the rule reads imaging protocols that do not exist yet.
    """
    rule = config.protocols.experiment_start
    if rule == "injection start":
        return _injection_start(config), rule
    if rule == "date":
        date = config.protocols.experiment_start_date
        return _parse_experiment_start_date(date), rule
    protocols = _imaging_protocols(config)
    if rule == "first image":
        try:
            starts = [
                start
                for start in (p.first_image for p in protocols)
                if start is not None
            ]
        except ValueError as error:
            raise ValueError(
                f"The start of the experiment is the first image. {error} Or "
                f"{_RULES_WITHOUT_IMAGE_DATES}."
            ) from error
        if not starts:
            raise ValueError(
                "The start of the experiment is the first image, but the imaging "
                "protocols list no images."
            )
        return min(starts), rule
    if rule == "baseline":
        baseline = config.data.baseline
        return _date_in_imaging_protocols(protocols, baseline, "the baseline"), rule
    if rule == "image":
        image = config.protocols.experiment_start_image
        return _date_in_imaging_protocols(protocols, image, "the image"), rule
    raise ValueError(f"Unknown rule for the start of the experiment: {rule!r}.")


def _store_experiment_start(
    config: FluidFlowerConfig, start: datetime, defined_by: str
) -> None:
    """Store the start of the experiment (`experiment_json`), from which relative
    times count. Always rewritten, like the stored protocols."""
    path = experiment_json(config.data.results)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"start": start.isoformat(), "defined_by": defined_by}, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Start of the experiment: %s (%s); relative times count from it. Saved to %s",
        start,
        defined_by,
        path,
    )


def _store_injection_protocol(config: FluidFlowerConfig, start: datetime) -> None:
    """Store the injection protocol the analyses use (`protocol_csv`).

    In mode 'constant' it is a single row of the values in [protocols], in time since
    the start: from time zero to the time of the last image in the imaging protocols
    (dated or in time since the start); in mode
    'Load from CSV' the user's table as given (`_store_user_table`), after it is
    checked; in mode 'none' no protocol, and a stored one is removed. Always
    rewritten: the stored protocol is a product of the setup, not input.

    Raises
    ------
    ValueError
        If the last image is before the start (mode 'constant'), or the user's file
        does not exist (mode 'Load from CSV').
    FileNotFoundError
        If the imaging protocols do not exist yet (mode 'constant').
    """
    assert config.data is not None
    assert config.protocols is not None
    protocols = config.protocols
    path = protocol_csv(config.data.results, INJECTION)
    mode = protocols.injection_mode
    if mode == "none":
        path.unlink(missing_ok=True)
        return
    if mode == "constant":
        duration = float(
            max(p.df["time_s"].max() for p in _imaging_protocols(config, start))
        )
        if duration < 0:
            raise ValueError(
                f"A constant injection runs from the start of the experiment ({start}) "
                f"to the last image ({duration:g} s since the start), but the last "
                "image is before the start: check [protocols].experiment_start."
            )
        _write_constant_injection(
            path,
            duration,
            protocols.injection_rate,
            protocols.injection_coordinates,
            protocols.injection_rate_unit,
            protocols.injection_density,
        )
    else:
        injection = protocols.injection_protocol()
        user_file = _protocol_path(injection)
        assert injection is not None and user_file is not None
        if not user_file.exists():
            raise ValueError(
                f"The injection protocol {user_file} does not exist: run the protocol "
                "setup (user_interface_preprocessing --protocol)."
            )
        # Checked, then kept in the format of the user
        darsia.InjectionProtocol(injection, start)
        _store_user_table(injection, path)
    logger.info("Saved injection protocol to %s", path)


@required_sections("data", "protocols")
def setup_experiment_start(path: Path | list[Path]) -> datetime:
    """Store the start of the experiment, and the injection protocol.

    The start follows the rule [protocols].experiment_start, worked out from the
    protocols that the protocol setup generated or the user gave, and is stored in
    `experiment_json`; relative times count from it. The injection protocol the
    analyses use is stored with it (`_store_injection_protocol`): a constant
    injection starts at the start. The step only reads the protocol files and
    rewrites products of the setup, so it needs no --force. `setup_imaging_protocol`
    runs it at its end; it also runs on its own (user_interface_preprocessing
    --experiment-start).

    Parameters
    ----------
    path : Path | list[Path]
        Path(s) to the config file(s).

    Returns
    -------
    datetime
        The start of the experiment.

    Raises
    ------
    ValueError
        If the rule finds no start, or the injection protocol cannot be stored.
    FileNotFoundError
        If the rule or a constant injection reads imaging protocols that do not
        exist yet.
    """
    logger.info("\033[92mStoring the start of the experiment...\033[0m")

    config = FluidFlowerConfig(path, require_data=False, require_results=False)
    config.check(*list_required_sections(setup_experiment_start))
    assert config.data is not None
    assert config.protocols is not None

    start, defined_by = experiment_start_by_rule(config)
    _store_injection_protocol(config, start)
    _store_experiment_start(config, start, defined_by)
    return start


def _store_pressure_temperature_protocol(
    config: FluidFlowerConfig, start: datetime
) -> None:
    """Store the pressure-temperature protocol the analyses use (`protocol_csv`).

    In mode 'constant' it is a single row of the values in [protocols], at time zero;
    in mode 'Load from CSV' the user's table as given (`_store_user_table`), after it
    is checked. The experiment converts its times when it loads, so a dated protocol
    follows a start stored again. Always rewritten: the stored protocol is a product
    of the setup, not input.

    Raises
    ------
    ValueError
        If the mode is unknown, or the user's table is not a pressure-temperature
        protocol.
    """
    assert config.data is not None
    assert config.protocols is not None
    protocols = config.protocols
    path = protocol_csv(config.data.results, PRESSURE_TEMPERATURE)
    mode = protocols.pressure_temperature_mode
    if mode == "constant":
        df = pd.DataFrame(
            {
                "time_s": [0.0],
                "pressure_bar": [protocols.pressure_bar],
                "temperature_celsius": [protocols.temperature_celsius],
                "pressure_gradient_bar": [protocols.pressure_gradient_bar],
                "temperature_gradient_celsius": [
                    protocols.temperature_gradient_celsius
                ],
            }
        )
        _write_csv(df, path)
    elif mode == "Load from CSV":
        source = protocols.pressure_temperature
        assert source is not None
        # Checked, then kept in the format of the user
        darsia.PressureTemperatureProtocol(source, start)
        _store_user_table(source, path)
    else:
        raise ValueError(f"Unknown pressure-temperature mode: {mode!r}.")
    logger.info("Saved pressure-temperature protocol to %s", path)


@required_sections("data", "protocols")
def setup_imaging_protocol(
    path: Path | list[Path],
    *,
    force: bool = False,
    show: bool = False,
) -> None:
    """Generate the imaging protocols and an empty injection-protocol template, and
    store the start of the experiment and the protocols the analyses use.

    The imaging protocols are written at the paths in [protocols.imaging] (not in mode
    'Load from CSV'); with injection mode 'Load from CSV', a missing file of the user
    gets an empty template to fill in. The start, the injection and the
    pressure-temperature protocols are stored in `<results>/setup/protocols`. The
    start and the injection protocol are stored by `setup_experiment_start`, which
    also runs on its own (user_interface_preprocessing --experiment-start) to store
    them again without regenerating the imaging protocols. The pressure-temperature
    protocol (`protocol_csv`) comes from the values in [protocols] (mode 'constant')
    or from the user's file (mode 'Load from CSV'), which is input only.
    """
    logger.info("\033[92mSetting up protocol CSV templates...\033[0m")
    del show

    config = FluidFlowerConfig(path, require_data=False, require_results=False)
    config.check(*list_required_sections(setup_imaging_protocol))
    assert config.data is not None
    assert config.protocols is not None
    assert config.protocols.imaging is not None
    if (
        config.protocols.pressure_temperature_mode == "Load from CSV"
        and config.protocols.pressure_temperature is None
    ):
        raise ValueError(
            "[protocols].pressure_temperature_mode = 'Load from CSV' requires "
            "[protocols].pressure_temperature."
        )

    imaging_targets = _imaging_protocol_paths(
        config.protocols.imaging, config.data.folders
    )
    injection_path = _protocol_path(config.protocols.injection_protocol())

    for imaging_path in imaging_targets.values():
        _assert_csv(imaging_path, "imaging")
    if injection_path is not None:
        _assert_csv(injection_path, "injection")

    conflicts = _overwrite_conflicts(_generation_targets(config, imaging_targets))
    if conflicts and not force:
        conflict_text = ", ".join(str(path) for path in conflicts)
        raise FileExistsError(
            f"Protocol file(s) already exist: {conflict_text}. Use --force to overwrite."
        )

    mode = config.protocols.imaging_mode
    if mode not in _SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported [protocols].imaging_mode '{mode}'. "
            f"Supported values are: {sorted(_SUPPORTED_MODES)}."
        )

    suffix = config.data.baseline.suffix
    for folder, imaging_path in imaging_targets.items():
        files = natsorted(
            (folder / name for name in os.listdir(folder) if name.endswith(suffix)),
            alg=ns.IGNORECASE,
        )
        if len(files) == 0:
            raise FileNotFoundError(
                f"No image files with suffix {suffix} found in {folder}."
            )

        if mode == "Load from CSV":
            if not imaging_path.exists():
                raise FileNotFoundError(
                    f"imaging_mode='Load from CSV' but {imaging_path} does not "
                    "exist. "
                    "Author it by hand, or choose 'exif', 'ctime' or 'Uniform time "
                    "steps' to generate it instead."
                )
            continue
        if mode == "Uniform time steps":
            imaging_df = _uniform_imaging_dataframe(
                files,
                folder,
                _first_image_time(config, folder),
                _time_step(config, folder),
            )
        else:
            imaging_df = _extract_imaging_protocol_dataframe(files, mode, folder)
        _write_csv(imaging_df, imaging_path)
        logger.info("Saved imaging protocol CSV to %s", imaging_path)

    if injection_path is not None and not injection_path.exists():
        _write_empty_injection_template(injection_path)
        logger.info("Saved empty injection protocol CSV template to %s", injection_path)
    start = setup_experiment_start(path)
    _store_pressure_temperature_protocol(config, start)
