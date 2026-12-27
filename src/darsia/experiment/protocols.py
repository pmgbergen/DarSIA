"""Module for organizing data with equi-distant time intervals."""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from datetime import time as time_of_day
from datetime import timedelta
from pathlib import Path
from typing import Optional
from warnings import warn

import numpy as np
import pandas as pd

import darsia

logger = logging.getLogger(__name__)


_FORMATS: dict[str, tuple[float, ...]] = {
    "s": (1.0,),
    "min": (60.0,),
    "h": (3600.0,),
    "hh:mm": (3600.0, 60.0),
    "hh:mm:ss": (3600.0, 60.0, 1.0),
    "dd:hh:mm:ss": (86400.0, 3600.0, 60.0, 1.0),
}
"""Formats of times since the start of the experiment: the seconds of each part of a
value, separated by colons."""

_UNITS = {1.0: "seconds", 60.0: "minutes", 3600.0: "hours"}
"""Units of the formats of a single number (`_FORMATS`)."""


def time_columns(
    name: str = "time", dated: str = "datetime"
) -> dict[str, tuple[float, ...] | None]:
    """Headers of a time column of a protocol, which name the format of its values.

    Dates are under the header `dated`; times since the start of the experiment under
    `<name>_<format>`, e.g. `time_h` or `start_hh:mm:ss` (formats: `s`, `min`, `h`,
    `hh:mm`, `hh:mm:ss`, `dd:hh:mm:ss`).

    Parameters
    ----------
    name : str
        Name of the time column, e.g. "time", or "start" and "end" of an injection.
    dated : str
        Header of the column with dates.

    Returns
    -------
    dict[str, tuple[float, ...] | None]
        Each header with the seconds of each part of its values, separated by colons;
        None for dates.
    """
    relative = {f"{name}_{form}": weights for form, weights in _FORMATS.items()}
    return {dated: None, **relative}


TIME_COLUMNS = time_columns()
"""Headers of the time column of a protocol with one time column, such as the
pressure/temperature protocol (`time_columns`)."""

_RELATIVE_COLUMNS = {
    header: weights
    for name in ("time", "start", "end")
    for header, weights in time_columns(name).items()
    if weights is not None
}
"""Headers of times since the start in all protocols: `time` of a protocol with one
time column, `start` and `end` of an injection (`time_cells_as_text`)."""

_SHOWN_BAD_ROWS = 10
"""Bad rows listed by name in the message of `protocol_times`."""


def _time_column(
    df: pd.DataFrame, protocol: str, columns: dict[str, tuple[float, ...] | None]
) -> str:
    """Header of the one time column of `columns` in the protocol.

    Raises
    ------
    ValueError
        If the protocol has none of the headers, or more than one.
    """
    found = [column for column in df.columns if column in columns]
    if len(found) != 1:
        raise ValueError(
            f"The {protocol} needs exactly one time column, one of "
            f"{', '.join(columns)}; found {', '.join(found) if found else 'none'}."
        )
    return found[0]


def protocol_times(
    df: pd.DataFrame,
    start: datetime | None,
    protocol: str,
    columns: dict[str, tuple[float, ...] | None] = TIME_COLUMNS,
) -> np.ndarray:
    """Seconds since the start of the experiment, from a time column of a protocol.

    The header of the column names the format of its values (`time_columns`): dates
    (`datetime`), a number of seconds, minutes or hours (`time_s`, `time_min`,
    `time_h`), or parts separated by colons (`time_hh:mm`, `time_hh:mm:ss`,
    `time_dd:hh:mm:ss`; the last part may be fractional, a leading minus counts
    before the start). Time cells of a spreadsheet (`datetime.time`, `timedelta`) are
    durations in every relative format. Relative times count from the start of the
    experiment; dates are converted with it. A value with fewer parts than its
    header names is refused, not guessed: `01:30` in `time_hh:mm:ss` may lack the
    hours or the seconds.

    Parameters
    ----------
    df : pd.DataFrame
        The protocol, with lowercase headers.
    start : datetime, optional
        Start of the experiment; needed for dates only.
    protocol : str
        Name of the protocol, for the messages.
    columns : dict[str, tuple[float, ...] | None]
        Headers of the time column (`time_columns`), by default `time` with dates
        under `datetime`.

    Returns
    -------
    np.ndarray
        Seconds since the start of the experiment, one per row.

    Raises
    ------
    ValueError
        If the protocol has no time column or more than one, or dates without a
        start; if times are missing or do not match the format of the header, listing
        their rows.
    """
    column = _time_column(df, protocol, columns)
    weights = columns[column]
    if weights is None:
        if start is None:
            raise ValueError(
                f"The {protocol} has dated times (column {column!r}), which need a "
                "dated start of the experiment."
            )
        dates = protocol_dates(df, protocol, columns)
        return (dates - pd.Timestamp(start)).dt.total_seconds().to_numpy(float)
    values = df[column]
    seconds = np.array([_time_in_seconds(v, weights) for v in values], dtype=float)
    bad = np.flatnonzero(~np.isfinite(seconds))
    if bad.size:
        raise ValueError(_bad_times_message(values, bad, column, weights, protocol))
    return seconds


def protocol_dates(
    df: pd.DataFrame,
    protocol: str,
    columns: dict[str, tuple[float, ...] | None] = TIME_COLUMNS,
) -> pd.Series:
    """Dates of a time column of a protocol, e.g. to define the start of the
    experiment from it.

    Parameters
    ----------
    df : pd.DataFrame
        The protocol, with lowercase headers.
    protocol : str
        Name of the protocol, for the messages.
    columns : dict[str, tuple[float, ...] | None]
        Headers of the time column (`time_columns`), by default `time` with dates
        under `datetime`.

    Returns
    -------
    pd.Series
        The dates, one per row.

    Raises
    ------
    ValueError
        If the protocol has no time column or more than one, or times since the start
        of the experiment, which count from the start and cannot define it; if dates
        are missing or cannot be read, listing their rows.
    """
    column = _time_column(df, protocol, columns)
    if columns[column] is not None:
        dated = next(header for header, weights in columns.items() if weights is None)
        raise ValueError(
            f"The {protocol} has times since the start of the experiment (column "
            f"{column!r}), which cannot define the start: give dates (column "
            f"{dated!r})."
        )
    values = df[column]
    dates = pd.to_datetime(values, errors="coerce")
    bad = np.flatnonzero(dates.isna().to_numpy())
    if bad.size:
        raise ValueError(_bad_times_message(values, bad, column, None, protocol))
    return dates


def _time_in_seconds(value: object, weights: tuple[float, ...]) -> float:
    """Seconds of one value of a relative time column (see `protocol_times`); NaN if
    it is missing or does not have the parts of the format."""
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, time_of_day):
        return (
            3600.0 * value.hour
            + 60.0 * value.minute
            + value.second
            + value.microsecond / 1e6
        )
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    sign = -1.0 if text.startswith("-") else 1.0
    parts = text.lstrip("+-").split(":")
    if len(parts) != len(weights):
        return np.nan
    try:
        return sign * sum(float(part) * weight for part, weight in zip(parts, weights))
    except ValueError:
        return np.nan


def _time_text(seconds: float, weights: tuple[float, ...]) -> str:
    """Text of a time in a relative format, the inverse of `_time_in_seconds`: parts
    of at least two digits, the last part fractional if needed (to 9 decimals), a
    minus before the start.

    Notes
    -----
    Excel turns a typed time such as 1:30 into a time cell, so a protocol from Excel
    gets its times back as text here, with exactly the parts the header names, as
    the reader requires (`protocol_times`).
    """
    sign = "-" if seconds < 0 else ""
    rest = abs(seconds)
    parts = []
    for weight in weights[:-1]:
        parts.append(f"{int(rest // weight):02d}")
        rest %= weight
    last = f"{rest / weights[-1]:.9f}".rstrip("0").rstrip(".")
    if parts and len(last.partition(".")[0]) < 2:
        last = "0" + last
    return sign + ":".join(parts + [last])


def time_cells_as_text(df: pd.DataFrame) -> pd.DataFrame:
    """The protocol with the time cells of a spreadsheet written as text.

    A spreadsheet turns a typed time such as 1:30 into a time cell (`datetime.time`,
    or `timedelta` for a duration), which a CSV holds as 01:30:00. In each column of
    times since the start (`time_*`, and `start_*` and `end_*` of an injection;
    `time_columns`), these cells are written in the format of the header (01:30 under
    `time_hh:mm`), so the CSV reads back to the same times. Other cells and columns
    are kept.

    Parameters
    ----------
    df : pd.DataFrame
        The protocol as read from the file, with the headers of the user.

    Returns
    -------
    pd.DataFrame
        A copy with the time cells as text.

    Notes
    -----
    Excel turns a typed 1:30 into a time cell, which a CSV would hold as 01:30:00
    whatever the header, so a protocol from Excel that the setup accepts would be
    refused when the analyses load it under `time_hh:mm`.
    """
    df = df.copy()
    for column in df.columns:
        weights = _RELATIVE_COLUMNS.get(str(column).lower())
        if weights is not None:
            df[column] = [
                (
                    _time_text(_time_in_seconds(value, weights), weights)
                    if isinstance(value, (time_of_day, timedelta))
                    else value
                )
                for value in df[column]
            ]
    return df


def _bad_times_message(
    values: pd.Series,
    bad: np.ndarray,
    column: str,
    weights: tuple[float, ...] | None,
    protocol: str,
) -> str:
    """Message of `protocol_times` for times that are missing or out of format: the
    rows of the file (the header is row 1) with their values, and the right form."""
    if weights is None:
        form = "a date, e.g. 2026-01-01 13:30:00"
    elif len(weights) == 1:
        form = f"a number of {_UNITS[weights[0]]}, e.g. {_time_text(5400, weights)}"
        form += " for 1 h 30 min"
    else:
        name = next(key for key, parts in _FORMATS.items() if parts == weights)
        form = f"of the form {name} with all parts, e.g. "
        form += f"{_time_text(5400, weights)} for 1 h 30 min"

    def shown(index: int) -> str:
        value = values.iloc[index]
        return f"{index + 2} ({'empty' if pd.isna(value) else repr(str(value))})"

    more = (
        f" and {bad.size - _SHOWN_BAD_ROWS} more" if bad.size > _SHOWN_BAD_ROWS else ""
    )
    rows = "row" if bad.size == 1 else "rows"
    return (
        f"The {protocol} has times in the column {column!r} that are not {form}: "
        f"{rows} {', '.join(shown(index) for index in bad[:_SHOWN_BAD_ROWS])}{more} "
        "(the header is row 1)."
    )


def _read_table(path: Path | tuple[Path, str]) -> pd.DataFrame:
    """Table of a protocol, from a CSV or (file, sheet) of a spreadsheet, with
    lowercase headers.

    Raises
    ------
    ValueError
        If the file is neither a CSV nor an Excel file.
    """
    if isinstance(path, (list, tuple)):
        protocol_path, sheet = Path(path[0]), path[1]
    else:
        protocol_path, sheet = Path(path), None
    if protocol_path.suffix == ".csv":
        assert sheet is None, "Sheet name should not be provided for CSV files."
        df = pd.read_csv(protocol_path)
    elif protocol_path.suffix in [".xls", ".xlsx"]:
        df = pd.read_excel(protocol_path, sheet_name=sheet)
    else:
        raise ValueError("Unsupported file format. Use CSV or Excel files.")
    df.columns = [str(column).lower() for column in df.columns]
    return df


@dataclass
class ImagingInterval:
    """Right-open imaging interval."""

    start_date: datetime
    """Start date of the imaging interval."""
    start_id: int
    """Start id of the imaging interval."""
    time_interval: timedelta
    """Time interval between images in the interval."""

    def contains(self, image_id: int) -> bool:
        """Check if the image id is contained in the interval.

        Parameters
        ----------
        image_id : int
            Image id to check.

        Returns
        -------
        bool
            True if the image id is contained in the interval, False otherwise.
        """
        return self.start_id <= image_id

    def get_datetime(self, image_id: int) -> datetime:
        """Get the datetime of the image based on its id.

        Parameters
        ----------
        image_id : int
            Image id to get the datetime for.

        Returns
        -------
        datetime
            The datetime of the image.
        """
        return self.start_date + (image_id - self.start_id) * self.time_interval


class ImagingProtocolOld:
    """Collection of ImagingInterval objects.

    Provides methods to get the datetime of an image based on its file name.

    """

    def __init__(
        self, intervals: Optional[list[ImagingInterval]] = None, pad: int = 5
    ) -> None:
        # NOTE: Assume intervals are provided in chronologically increasing order
        self.intervals = intervals
        """List of imaging intervals."""
        self.pad = pad
        """Number of digits in the image id in the file name."""

    def get_datetime(self, file_name: Path) -> Optional[datetime]:
        """Get the datetime of the image based on the file name.

        Parameters
        ----------
        file_name : Path
            Path to the image file. The file name should end
            with a number. If contained in a considered imaging interval,
            the id can be correlated to a datetime.

        Returns
        -------
        Optional[datetime]
            The datetime of the image. None, if the file name
            is not contained in any of the imaging intervals.
        """
        # Fetch id from input file
        current_id = int(file_name.stem[-self.pad :])

        # Find correct interval based on id
        interval: Optional[ImagingInterval] = None
        for _interval in self.intervals:
            if _interval.contains(current_id):
                interval = _interval
            else:
                # Stop searching. Recall assumption of ordered intervals.
                break

        return interval.get_datetime(current_id) if interval else None

    # ! ---- I/O ----

    def save(self, file_name: Path) -> None:
        """Dump the protocol to a json file allowing to recreate via a load method."""
        data = {
            "pad": self.pad,
            "intervals": [
                {
                    "start_date": i.start_date.isoformat(),
                    "start_id": i.start_id,
                    "time_interval": i.time_interval.total_seconds(),
                }
                for i in self.intervals
            ],
        }
        # Dump to json file
        with open(file_name, "w") as f:
            json.dump(data, f)

    def load(self, file_name: Path) -> None:
        """Load a protocol from a json file."""
        with open(file_name, "r") as f:
            data = json.load(f)

        self.pad = data["pad"]
        self.intervals = [
            ImagingInterval(
                start_date=datetime.fromisoformat(_interval["start_date"]),
                start_id=_interval["start_id"],
                time_interval=timedelta(seconds=_interval["time_interval"]),
            )
            for _interval in data["intervals"]
        ]


class ImagingProtocol:
    """Imaging protocol mapping image file names to acquisition times."""

    def __init__(
        self,
        path: Path | tuple[Path, str],
        blacklist: Optional[Path | tuple[Path, str]] = None,
    ) -> None:
        self.df = self._load_protocol(path)
        """DataFrame containing the protocol."""

        if blacklist is not None:
            self.blacklist_df = self._load_blacklist(blacklist)
        else:
            self.blacklist_df = pd.DataFrame(columns=["path"])

        self.blacklisted_paths: set[str] = {
            self._normalize_protocol_path(str(p))
            for p in self.blacklist_df["path"]
            if p is not None and not pd.isna(p)
        }

        self.datetime_by_path_key: dict[str, datetime] = {}
        for protocol_path, dt in zip(self.df["path"], self.df["datetime"]):
            if protocol_path is None or pd.isna(protocol_path):
                logger.warning("Skipping protocol row with no path: datetime %s.", dt)
                continue
            key = self._normalize_protocol_path(str(protocol_path))
            if key.lower() in {"nan", "none", ""}:
                logger.warning("Skipping protocol row with no path: datetime %s.", dt)
                continue
            if key not in self.datetime_by_path_key:
                self.datetime_by_path_key[key] = dt

    @property
    def start(self) -> datetime | None:
        """Earliest date of the images; None without images."""
        if len(self.df) == 0:
            return None
        return self.df["datetime"].min().to_pydatetime()

    def is_blacklisted(self, file_name: Path) -> bool:
        """Check if the image is blacklisted based on its path.

        Parameters
        ----------
        file_name : Path
            Path to the image file. The file name should end
            with a number. If contained in a considered imaging interval,
            the id can be correlated to a datetime.

        Returns
        -------
        bool
            True if the image is blacklisted, False otherwise.
        """
        if not self.blacklisted_paths:
            return False

        return any(
            key in self.blacklisted_paths
            for key in self._candidate_protocol_paths(file_name)
        )

    def get_datetime(self, file_name: Path) -> Optional[datetime]:
        """Get the datetime of the image based on its path.

        Parameters
        ----------
        file_name : Path
            Path to the image file. The file name should end
            with a number. If contained in a considered imaging interval,
            the id can be correlated to a datetime.

        Returns
        -------
        Optional[datetime]
            The datetime of the image. None, if the file name
            is not contained in any of the imaging intervals.
        """
        for key in self._candidate_protocol_paths(file_name):
            dt = self.datetime_by_path_key.get(key)
            if dt is not None:
                return dt

        raise ValueError(f"Path {file_name} not found in protocol.")

    @staticmethod
    def _normalize_protocol_path(path: str) -> str:
        return str(path).replace("\\", "/").lstrip("./")

    def _candidate_protocol_paths(self, file_name: Path) -> tuple[str, ...]:
        two_level = (
            "/".join(file_name.parts[-2:])
            if len(file_name.parts) >= 2
            else file_name.name
        )
        return (
            self._normalize_protocol_path(file_name.name),
            self._normalize_protocol_path(file_name.as_posix()),
            self._normalize_protocol_path(two_level),
        )

    def _load_protocol(self, path: Path | tuple[Path, str]) -> pd.DataFrame:
        df = _read_table(path)

        # Associate path and time
        assert "path" in df.columns, "Column 'Path' not found in the protocol file."
        assert (
            "datetime" in df.columns
        ), "Column 'Datetime' not found in the protocol file."
        paths = (
            df["path"].astype(str).str.replace(r"\\", "/", regex=False).str.lstrip("./")
        )
        datetimes = df["datetime"]

        # Convert datetimes to pandas datetime objects
        datetimes = pd.to_datetime(datetimes)

        # Make a new dataframe object and return
        return pd.DataFrame({"path": paths, "datetime": datetimes})

    def _load_blacklist(self, path: Path | tuple[Path, str]) -> pd.DataFrame:
        df = _read_table(path)

        # Expect only one column without any header, listing image paths
        assert (
            df.shape[1] == 1
        ), "Blacklist protocol file should contain only one column."
        df.columns = ["path"]
        paths = df["path"]
        return pd.DataFrame({"path": paths})

    def find_images_for_paths(self, paths: list[Path]) -> list[Path]:
        """Find image paths for given paths.

        Parameters
        ----------
        paths : list[Path]
            Paths to search for.

        Returns
        -------
        list[Path]
            Image paths found for the given paths skipping blacklisted.
        """
        available_paths = [p for p in paths if not self.is_blacklisted(p)]
        num_skipped = len(paths) - len(available_paths)
        if num_skipped > 0:
            logger.info(f"Skipping {num_skipped} blacklisted paths.")
        return available_paths

    def find_images_for_datetimes(
        self,
        paths: Path | list[Path],
        datetimes: list[datetime],
        tol: float | None = None,
    ) -> list[Path]:
        """Find images in the folder that are closest to the specified times.

        Parameters
        ----------
        paths : Path | list[Path]
            Path to the folder containing images.
        datetimes : list of datetime
            List of datetimes to find corresponding images for.
        tol : float | None
            Tolerance (in seconds) for finding closest images.

        Returns
        -------
        list[Path]
            List of image paths corresponding to the specified datetimes.
        """
        # Restrict df from imaging_interval to available image ids
        if isinstance(paths, list):
            all_paths = paths
        else:
            all_paths = list(paths.glob("*"))

        # Remove blacklisted paths
        available_paths = self.find_images_for_paths(all_paths)

        # Convert to normalized protocol path keys.
        available_paths_by_key: dict[str, Path] = {}
        for p in available_paths:
            for key in self._candidate_protocol_paths(p):
                if key in self.datetime_by_path_key:
                    available_paths_by_key[key] = p
                    break

        df = self.df[self.df["path"].isin(available_paths_by_key.keys())]

        # Safety check.
        if df.empty:
            raise ValueError("No available images found in the specified paths.")

        # Collect the closest images
        closest_available_image_paths = []
        for dt in datetimes:
            closest_available_time = min(
                df["datetime"], key=lambda t: abs((t - dt).total_seconds())
            )
            time_distance = abs((df["datetime"] - dt).dt.total_seconds())
            if tol is None:
                closest_available_image_path = available_paths_by_key[
                    df[df["datetime"] == closest_available_time]["path"].values[0]
                ]
                closest_available_image_paths.append(closest_available_image_path)
            elif time_distance.min() < tol:
                closest_available_image_path = available_paths_by_key[
                    df[df["datetime"] == closest_available_time]["path"].values[0]
                ]
                closest_available_image_paths.append(closest_available_image_path)

        # Return unique paths only but keep order
        return_paths = list(dict.fromkeys(closest_available_image_paths))
        if len(return_paths) < len(datetimes):
            warn(
                f"Only found {len(return_paths)} images for {len(datetimes)} requested times."
            )
        return return_paths

    def find_ideal_images_for_datetimes(
        self,
        datetimes: list[datetime],
    ) -> list:
        """Find images in the folder that are closest to the specified times.

        Parameters
        ----------
        datetimes : list of datetime
            List of datetimes to find corresponding images for.

        Returns
        -------
        list
            List of image ids corresponding to the specified datetimes.
        """
        # Collect the closest images
        image_paths = []

        for dt in datetimes:
            closest_available_time = min(
                self.df["datetime"], key=lambda t: abs((t - dt).total_seconds())
            )
            image_path = self.df[self.df["datetime"] == closest_available_time]["path"]
            image_paths.append(image_path.values[0])

        # Return unique paths only but keep order
        return list(dict.fromkeys(image_paths))


class InjectionProtocol:
    """Injection protocol: the injections, each from a start to an end at a rate.

    The rates are mass rates (kg/s) and/or volume rates (m3/s), depending on the
    columns of the protocol file. The start and the end of the injections are dates,
    or times since the start of the experiment, in a format named by their headers
    (`START_COLUMNS`, `END_COLUMNS`: `start` for dates, `start_s`, `start_h`,
    `start_hh:mm:ss`, ...; the same for `end`). They are converted to seconds since
    the start when the protocol is read.

    Parameters
    ----------
    path : Path | tuple[Path, str]
        Protocol file (CSV or Excel), or (file, sheet).
    start : datetime, optional
        Start of the experiment; needed for a protocol with dates.
    """

    START_COLUMNS = time_columns("start", dated="start")
    """Headers of the start of the injections (`time_columns`)."""

    END_COLUMNS = time_columns("end", dated="end")
    """Headers of the end of the injections (`time_columns`)."""

    def __init__(
        self, path: Path | tuple[Path, str], start: datetime | None = None
    ) -> None:
        self.df = self._load_protocol(path, start)
        """The protocol: `start_s` and `end_s` (seconds since the start of the
        experiment), the location and the rates of each injection."""

        self.num_injections = len(self.df)
        """Number of injections in the protocol."""

    @classmethod
    def injection_start(cls, path: Path | tuple[Path, str]) -> datetime | None:
        """Start of the first injection, a date.

        Read without the start of the experiment, which it may define (the rule
        "injection start").

        Parameters
        ----------
        path : Path | tuple[Path, str]
            Protocol file (CSV or Excel), or (file, sheet).

        Returns
        -------
        datetime or None
            Earliest start of the injections; None without injections.

        Raises
        ------
        ValueError
            If the starts are times since the start of the experiment, not dates.
        """
        protocol_path = Path(path[0] if isinstance(path, (list, tuple)) else path)
        starts = protocol_dates(
            _read_table(path), f"injection protocol {protocol_path}", cls.START_COLUMNS
        )
        return None if starts.empty else starts.min().to_pydatetime()

    @property
    def has_mass(self) -> bool:
        """Whether the protocol defines a mass rate for every injection."""
        return bool(self.df["rate_kg_s"].notna().all())

    @property
    def has_volume(self) -> bool:
        """Whether the protocol defines a volume rate for every injection."""
        return bool(self.df["rate_m3_s"].notna().all())

    def injected_mass(
        self,
        time: float | None,
        roi: Optional[darsia.Image | darsia.CoordinateArray] = None,
    ) -> float:
        """Cumulative injected mass until a time.

        Parameters
        ----------
        time : float
            Time in seconds since the start of the experiment, e.g. of an image.
        roi : darsia.Image or darsia.CoordinateArray, optional
            Region of interest; only injections located inside are counted.

        Returns
        -------
        float
            Cumulative injected mass [kg] until the time.

        Raises
        ------
        ValueError
            If the protocol has no mass rate, or no time is given.
        """
        if not self.has_mass:
            raise ValueError(
                "The injection protocol has no mass rate: volumetric rates need a "
                "column 'density kg/m3' to give a mass. Use injected_volume or add "
                "the density column."
            )
        return self._injected("rate_kg_s", time, roi)

    def injected_volume(
        self,
        time: float | None,
        roi: Optional[darsia.Image | darsia.CoordinateArray] = None,
    ) -> float:
        """Cumulative injected volume until a time.

        Parameters
        ----------
        time : float
            Time in seconds since the start of the experiment, e.g. of an image.
        roi : darsia.Image or darsia.CoordinateArray, optional
            Region of interest; only injections located inside are counted.

        Returns
        -------
        float
            Cumulative injected volume [m3] until the time.

        Raises
        ------
        ValueError
            If the protocol has no volume rate, or no time is given.
        """
        if not self.has_volume:
            raise ValueError(
                "The injection protocol has no volume rate: use a volumetric rate "
                "column (rate_mL/s, rate_mL/min or rate_mL/hr) to get a volume."
            )
        return self._injected("rate_m3_s", time, roi)

    def _injected(
        self,
        rate_column: str,
        time: float | None,
        roi: Optional[darsia.Image | darsia.CoordinateArray] = None,
    ) -> float:
        """Cumulative injected quantity of a rate column until a time: each injection
        counts over the part of its interval up to the time, also before time zero.

        Parameters
        ----------
        rate_column : str
            Column of the protocol with the rate per second.
        time : float
            Time in seconds since the start of the experiment.
        roi : darsia.Image or darsia.CoordinateArray, optional
            Region of interest; only injections located inside are counted.

        Returns
        -------
        float
            Cumulative injected quantity until the time.

        Raises
        ------
        ValueError
            If no time is given.
        """
        if time is None:
            raise ValueError(
                "The injected amount needs a time since the start of the experiment, "
                "but none is given. For images: read them with a loaded experiment "
                "(Rig.load_experiment), which gives each image its time since the "
                "start of the experiment."
            )

        # Loop over all injection intervals and sum up the contributions
        total = 0.0
        for _, row in self.df.iterrows():
            location_x = row["location_x"]
            location_y = row["location_y"]
            start = row["start_s"]
            end = row["end_s"]
            rate = row[rate_column]

            # Check if the injection location is within the ROI
            if isinstance(roi, darsia.Image):
                if not roi.coordinate_system.contains_point(
                    darsia.Coordinate([location_x, location_y])
                ):
                    continue
            elif isinstance(roi, darsia.CoordinateArray):
                min_coordinate = roi.min(axis=0)
                max_coordinate = roi.max(axis=0)
                if not (
                    min_coordinate[0] <= location_x <= max_coordinate[0]
                    and min_coordinate[1] <= location_y <= max_coordinate[1]
                ):
                    continue
            elif roi:
                raise ValueError(
                    "ROI must be either a darsia.Image or darsia.CoordinateArray."
                )

            # Time passed in the interval of the injection, between none and all of it
            time_passed = np.clip(time - start, 0.0, end - start)

            total += time_passed * rate

        return total

    def _load_protocol(
        self, path: Path | tuple[Path, str], start: datetime | None
    ) -> pd.DataFrame:
        df = _read_table(path)

        # Expect columns 'id', 'location_x', 'location_y' and a rate; the start and the
        # end are checked when they are read
        assert "id" in df.columns, "Column 'ID' not found in the protocol file."
        assert (
            "location_x" in df.columns
        ), "Column 'Location_X' not found in the protocol file."
        assert (
            "location_y" in df.columns
        ), "Column 'Location_Y' not found in the protocol file."
        # Mass rate in kg/s and volume rate in m3/s. Volumetric rates give a mass rate
        # only if the density is provided (column 'density kg/m3'); mass rates give no
        # volume rate. Missing rates are NaN.
        nan_rate = pd.Series(np.nan, index=df.index)
        mass_rate_kg_s = nan_rate
        volume_rate_m3_s = nan_rate
        density = (
            df["density kg/m3"].astype(float) if "density kg/m3" in df.columns else None
        )
        if "rate_sccm" in df.columns:
            # Standard cubic centimeters: the volume depends on the reference state,
            # hence only a mass rate is defined, and it needs the density.
            assert (
                density is not None
            ), "Column 'Density kg/m3' not found in the protocol file."
            rate = df["rate_sccm"].astype(float)
            mass_rate_kg_s = rate * density * 1e-6 / 60.0  # kg/s
        elif "rate_ml/min" in df.columns:
            rate = df["rate_ml/min"].astype(float)
            volume_rate_m3_s = rate * 1e-6 / 60.0  # m3/s
            if density is not None:
                mass_rate_kg_s = rate * density * 1e-6 / 60.0  # kg/s
        elif "rate_ml/s" in df.columns:
            rate = df["rate_ml/s"].astype(float)
            volume_rate_m3_s = rate * 1e-6  # m3/s
            if density is not None:
                mass_rate_kg_s = rate * density * 1e-6  # kg/s
        elif "rate_ml/hr" in df.columns:
            rate = df["rate_ml/hr"].astype(float)
            volume_rate_m3_s = rate * 1e-6 / 3600.0  # m3/s
            if density is not None:
                mass_rate_kg_s = rate * density * 1e-6 / 3600.0  # kg/s
        elif "rate_g/min" in df.columns:
            rate = df["rate_g/min"].astype(float)
            mass_rate_kg_s = rate * 1e-3 / 60.0  # kg/s
        elif "rate_g/s" in df.columns:
            mass_rate_kg_s = df["rate_g/s"].astype(float) * 1e-3  # kg/s
        elif "rate_g/hr" in df.columns:
            mass_rate_kg_s = df["rate_g/hr"].astype(float) * 1e-3 / 3600.0  # kg/s
        else:
            assert (
                "rate_kg/s" in df.columns
            ), "Column 'Rate kg/s' not found in the protocol file."
            mass_rate_kg_s = df["rate_kg/s"].astype(float)

        # Generate a new dataframe with correct types
        ids = df["id"].astype(int)
        location_x = df["location_x"].astype(float)
        location_y = df["location_y"].astype(float)
        starts = protocol_times(df, start, "injection protocol", self.START_COLUMNS)
        ends = protocol_times(df, start, "injection protocol", self.END_COLUMNS)

        return pd.DataFrame(
            {
                "id": ids,
                "location_x": location_x,
                "location_y": location_y,
                "start_s": starts,
                "end_s": ends,
                "rate_kg_s": mass_rate_kg_s,
                "rate_m3_s": volume_rate_m3_s,
            }
        )


class ThermodynamicState(ABC):
    """Pressure and temperature conditions of an experiment, at the current time.

    The current values are attributes; `update` sets them for a time in seconds since
    the start of the experiment. Fluid models hold a state and are updated with the
    time of each analyzed image.

    Parameters
    ----------
    pressure : float
        Atmospheric pressure in bar.
    temperature : float
        Temperature in Celsius.
    pressure_gradient : float
        Pressure gradient in bar per meter of height.
    temperature_gradient : float
        Temperature gradient in Celsius per meter of height.
    """

    def __init__(
        self,
        pressure: float,
        temperature: float,
        pressure_gradient: float = 0.0,
        temperature_gradient: float = 0.0,
    ) -> None:
        self.pressure = pressure
        """Atmospheric pressure in bar."""
        self.temperature = temperature
        """Temperature in Celsius."""
        self.pressure_gradient = pressure_gradient
        """Pressure gradient in bar per meter of height."""
        self.temperature_gradient = temperature_gradient
        """Temperature gradient in Celsius per meter of height."""

    @property
    def key(self) -> tuple[float, float, float, float]:
        """The current values: pressure, temperature and their gradients."""
        return (
            self.pressure,
            self.temperature,
            self.pressure_gradient,
            self.temperature_gradient,
        )

    @property
    @abstractmethod
    def is_constant(self) -> bool:
        """Whether the state is the same at every time."""

    @abstractmethod
    def update(self, time: float | None = None) -> None:
        """Set the state for a time.

        Parameters
        ----------
        time : float, optional
            Time of the state in seconds since the start of the experiment; not needed
            for a constant state.
        """


class ConstantThermodynamicState(ThermodynamicState):
    """Pressure and temperature conditions that do not change over time.

    Constructed with the values of `ThermodynamicState`: pressure [bar], temperature
    [Celsius], and the optional gradients per meter of height (default 0), e.g.
    ``ConstantThermodynamicState(pressure=1.013, temperature=20.0)``.
    """

    @property
    def is_constant(self) -> bool:
        """Always true."""
        return True

    def update(self, time: float | None = None) -> None:
        """Nothing to do: the state is the same at every time.

        Parameters
        ----------
        time : float, optional
            Ignored.
        """


class ProtocolledThermodynamicState(ThermodynamicState):
    """Pressure and temperature conditions following a protocol over time.

    Parameters
    ----------
    protocol : PressureTemperatureProtocol
        Protocol of the conditions.
    time : float, optional
        Time of the initial state in seconds since the start of the experiment; not
        needed for a constant protocol.
    """

    def __init__(
        self, protocol: "PressureTemperatureProtocol", time: float | None = None
    ) -> None:
        self.protocol = protocol
        """Protocol of the conditions."""
        super().__init__(*self._state(time).key)

    @property
    def is_constant(self) -> bool:
        """Whether the protocol is constant (a single row)."""
        return self.protocol.is_constant

    def update(self, time: float | None = None) -> None:
        """Set the state of the protocol at a time.

        Parameters
        ----------
        time : float, optional
            Time of the state in seconds since the start of the experiment; not needed
            for a constant protocol.

        Raises
        ------
        ValueError
            If the protocol is not constant and no time is given.
        """
        (
            self.pressure,
            self.temperature,
            self.pressure_gradient,
            self.temperature_gradient,
        ) = self._state(time).key

    def _state(self, time: float | None) -> "ConstantThermodynamicState":
        if time is None and not self.is_constant:
            raise ValueError(
                "The thermodynamic state follows a pressure and temperature protocol, "
                "but no time is given. For images: read them with a loaded experiment "
                "(Rig.load_experiment), which gives each image its time since the "
                "start of the experiment."
            )
        return self.protocol.state(time)


class PressureTemperatureProtocol:
    """Pressure/temperature protocol over the time of the experiment, queried for a
    :class:`ThermodynamicState`.

    The protocol has the columns of the state (`_COLUMNS`) and one time column, in a
    format named by its header (`TIME_COLUMNS`: dates, or times since the start of the
    experiment). It is converted to seconds since the start when it is read. A
    protocol of a single row is constant: it gives the same state at every time, and
    no time is needed.

    Parameters
    ----------
    path : Path | tuple[Path, str]
        Protocol file (CSV or Excel), or (file, sheet).
    start : datetime, optional
        Start of the experiment; needed for a protocol with dates.
    """

    _COLUMNS = (
        "pressure_bar",
        "temperature_celsius",
        "pressure_gradient_bar",
        "temperature_gradient_celsius",
    )
    """Columns of the state, in the order of `ThermodynamicState.key`."""

    def __init__(
        self, path: Path | tuple[Path, str], start: datetime | None = None
    ) -> None:
        self.df = self._load_protocol(path, start)
        """The protocol: `time_s` (seconds since the start of the experiment, in
        increasing order) and the columns of the state."""

    @property
    def is_constant(self) -> bool:
        """Whether the state is the same at every time (a single row)."""
        return len(self.df) == 1

    def state(self, time: float | None = None) -> ConstantThermodynamicState:
        """Pressure, temperature and their gradients at a time.

        Between two rows the values are interpolated linearly; before the first and
        after the last row, the values of that row hold.

        Parameters
        ----------
        time : float, optional
            Time in seconds since the start of the experiment; not needed for a
            constant protocol.

        Returns
        -------
        ConstantThermodynamicState
            The state at the time.

        Raises
        ------
        ValueError
            If the protocol is not constant and no time is given.
        """
        if self.is_constant:
            values = self.df.iloc[0]
        elif time is None:
            raise ValueError("The pressure/temperature protocol needs a time.")
        else:
            values = self._interpolate(time)
        return ConstantThermodynamicState(*(float(values[c]) for c in self._COLUMNS))

    def _interpolate(self, time: float) -> pd.Series:
        """Values of the state at a time, from the two rows surrounding it."""
        earlier = self.df[self.df["time_s"] <= time]
        later = self.df[self.df["time_s"] >= time]
        if earlier.empty:
            return later.iloc[0]
        if later.empty:
            return earlier.iloc[-1]
        before = earlier.iloc[-1]
        after = later.iloc[0]
        if before["time_s"] == after["time_s"]:
            return before
        # Linear interpolation
        weight = (time - before["time_s"]) / (after["time_s"] - before["time_s"])
        return pd.Series(
            {
                column: before[column] + weight * (after[column] - before[column])
                for column in self._COLUMNS
            }
        )

    def _load_protocol(
        self, path: Path | tuple[Path, str], start: datetime | None
    ) -> pd.DataFrame:
        protocol_path = Path(path[0] if isinstance(path, (list, tuple)) else path)
        df = _read_table(path)
        missing = [column for column in self._COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(
                f"The pressure/temperature protocol {protocol_path} lacks the columns "
                f"{missing}."
            )
        if df.empty:
            raise ValueError(
                f"The pressure/temperature protocol {protocol_path} has no rows."
            )

        times = protocol_times(df, start, "pressure/temperature protocol")
        protocol = pd.DataFrame(
            {
                "time_s": times,
                **{column: df[column].astype(float) for column in self._COLUMNS},
            }
        )
        return protocol.sort_values("time_s", kind="stable", ignore_index=True)
