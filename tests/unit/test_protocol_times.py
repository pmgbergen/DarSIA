"""The time column of a protocol, in the format its header names, as seconds since the
start of the experiment."""

from __future__ import annotations

import io
from datetime import datetime
from datetime import time as time_of_day
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from darsia.experiment.protocols import (
    TIME_COLUMNS,
    protocol_dates,
    protocol_times,
    time_cells_as_text,
    time_columns,
)

START = datetime(2026, 1, 1, 12, 0, 0)
"""Start of the experiment."""


def _table(text: str) -> pd.DataFrame:
    """A protocol as read from a CSV file."""
    return pd.read_csv(io.StringIO(text))


@pytest.mark.parametrize(
    "header, values",
    [
        ("datetime", [START.isoformat(), (START + timedelta(hours=1.5)).isoformat()]),
        ("time_s", ["0", "5400"]),
        ("time_min", ["0", "90"]),
        ("time_h", ["0", "1.5"]),
        ("time_hh:mm", ["00:00", "01:30"]),
        ("time_hh:mm:ss", ["00:00:00", "01:30:00"]),
        ("time_dd:hh:mm:ss", ["00:00:00:00", "00:01:30:00"]),
    ],
)
def test_every_format_gives_the_same_seconds(header: str, values: list[str]) -> None:
    df = _table(f"{header},pressure_bar\n{values[0]},1.0\n{values[1]},1.2\n")
    assert np.allclose(protocol_times(df, START, "protocol"), [0.0, 5400.0])


def test_relative_times_need_no_start() -> None:
    df = _table("time_h,pressure_bar\n2,1.0\n")
    assert protocol_times(df, None, "protocol").tolist() == [7200.0]


def test_times_before_the_start_and_fractional_seconds() -> None:
    df = _table("time_hh:mm:ss,pressure_bar\n-00:10:00,1.0\n00:00:01.5,1.2\n")
    assert protocol_times(df, START, "protocol").tolist() == [-600.0, 1.5]


def test_days_count_in_the_longest_format() -> None:
    df = _table("time_dd:hh:mm:ss,pressure_bar\n01:02:03:04,1.0\n")
    seconds = 86400 + 2 * 3600 + 3 * 60 + 4
    assert protocol_times(df, START, "protocol").tolist() == [seconds]


@pytest.mark.parametrize(
    "text, match",
    [
        ("pressure_bar\n1.0\n", "exactly one time column.*found none"),
        ("time_s,time_h,pressure_bar\n0,0,1.0\n", "found time_s, time_h"),
        ("time,pressure_bar\n00:00:00,1.0\n", "found none"),
        (
            "time_hh:mm:ss,pressure_bar\n01:30,1.0\n",
            "not of the form hh:mm:ss with all parts, e.g. 01:30:00 for 1 h 30 min: "
            "row 2 \\('01:30'\\)",
        ),
        (
            "time_hh:mm,pressure_bar\n01:30:00,1.0\n",
            "hh:mm with all parts, e.g. 01:30 ",
        ),
        ("time_dd:hh:mm:ss,pressure_bar\n01:30,1.0\n", "e.g. 00:01:30:00 for"),
        ("time_h,pressure_bar\nsoon,1.0\n", "a number of hours, e.g. 1.5 for 1 h 30"),
        (
            "time_s,pressure_bar\n0,1.0\n,1.2\n",
            "a number of seconds.*row 3 \\(empty\\)",
        ),
        ("datetime,pressure_bar\nsoon,1.0\n", "not a date, e.g.*row 2 \\('soon'\\)"),
    ],
)
def test_time_columns_out_of_format_are_refused(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        protocol_times(_table(text), START, "protocol")


def test_all_rows_out_of_format_are_listed_at_once() -> None:
    """Rows of the file, the header being row 1."""
    df = _table(
        "time_hh:mm:ss,pressure_bar\n"
        "00:00:00,1.0\n01:30,1.1\n02:00:00,1.2\n02:15,1.3\n,1.4\n"
    )
    with pytest.raises(ValueError) as error:
        protocol_times(df, START, "protocol")
    assert "rows 3 ('01:30'), 5 ('02:15'), 6 (empty) (the header" in str(error.value)


def test_many_rows_out_of_format_are_counted() -> None:
    df = pd.DataFrame({"time_hh:mm:ss": ["01:30"] * 12, "pressure_bar": [1.0] * 12})
    with pytest.raises(ValueError, match=r"rows 2 .*, 11 \('01:30'\) and 2 more"):
        protocol_times(df, START, "protocol")


@pytest.mark.parametrize("header", ["time_hh:mm", "time_hh:mm:ss", "time_h"])
def test_time_cells_of_a_spreadsheet_are_durations(header: str) -> None:
    """Excel gives a typed 01:30 as a time of day, pandas a duration as a timedelta."""
    df = pd.DataFrame(
        {
            header: [time_of_day(1, 30), timedelta(minutes=90)],
            "pressure_bar": [1.0, 1.2],
        }
    )
    assert protocol_times(df, START, "protocol").tolist() == [5400.0, 5400.0]


@pytest.mark.parametrize(
    "header, cells, text",
    [
        ("time_h", [time_of_day(1, 30), timedelta(minutes=-90)], ["1.5", "-1.5"]),
        ("time_s", [time_of_day(1, 30), timedelta(0)], ["5400", "0"]),
        (
            "Time_hh:mm",
            [time_of_day(1, 30), timedelta(minutes=-90)],
            ["01:30", "-01:30"],
        ),
        (
            "time_hh:mm:ss",
            [time_of_day(1, 30, 0, 500000), timedelta(hours=25)],
            ["01:30:00.5", "25:00:00"],
        ),
        (
            "time_dd:hh:mm:ss",
            [time_of_day(1, 30), timedelta(days=1, seconds=4)],
            ["00:01:30:00", "01:00:00:04"],
        ),
    ],
)
def test_time_cells_are_written_in_the_format_of_the_header(
    header: str, cells: list, text: list[str]
) -> None:
    """A CSV of the sheet reads back to the same times."""
    sheet = pd.DataFrame({header: cells, "pressure_bar": [1.0, 1.2]})
    stored = time_cells_as_text(sheet)
    assert stored[header].tolist() == text
    read = _table(stored.to_csv(index=False))
    read.columns = [column.lower() for column in read.columns]
    expected = protocol_times(sheet.rename(columns=str.lower), START, "protocol")
    assert protocol_times(read, START, "protocol").tolist() == pytest.approx(expected)


def test_other_cells_and_columns_are_kept() -> None:
    sheet = pd.DataFrame(
        {
            "time_hh:mm": ["01:30", time_of_day(2, 0)],
            "datetime": [START, START],
            "note": [time_of_day(1, 30), "x"],
        }
    )
    stored = time_cells_as_text(sheet)
    assert stored["time_hh:mm"].tolist() == ["01:30", "02:00"]
    assert stored[["datetime", "note"]].equals(sheet[["datetime", "note"]])
    assert sheet["time_hh:mm"].tolist() == ["01:30", time_of_day(2, 0)]


def test_dates_need_a_start() -> None:
    df = _table(f"datetime,pressure_bar\n{START.isoformat()},1.0\n")
    with pytest.raises(ValueError, match="dated start of the experiment"):
        protocol_times(df, None, "protocol")


def test_the_message_names_the_protocol() -> None:
    with pytest.raises(ValueError, match="The pressure/temperature protocol needs"):
        protocol_times(_table("x\n1\n"), START, "pressure/temperature protocol")


def test_headers_of_a_time_column() -> None:
    """Dates under one header, times since the start under `<name>_<format>`."""
    formats = ["s", "min", "h", "hh:mm", "hh:mm:ss", "dd:hh:mm:ss"]
    assert list(TIME_COLUMNS) == ["datetime"] + [f"time_{f}" for f in formats]
    assert list(time_columns("start", dated="start")) == ["start"] + [
        f"start_{f}" for f in formats
    ]


@pytest.mark.parametrize("name", ["start", "end"])
def test_the_start_and_end_of_an_injection_name_their_format(name: str) -> None:
    columns = time_columns(name, dated=name)
    later = (START + timedelta(hours=1.5)).isoformat()
    dated = _table(f"{name},rate_g/min\n{later},1.0\n")
    relative = _table(f"{name}_hh:mm,rate_g/min\n01:30,1.0\n")
    assert protocol_times(dated, START, "protocol", columns).tolist() == [5400.0]
    assert protocol_times(relative, None, "protocol", columns).tolist() == [5400.0]


def test_the_message_names_the_column_of_an_injection() -> None:
    columns = time_columns("end", dated="end")
    with pytest.raises(ValueError, match="one of end, end_s, .*; found none"):
        protocol_times(_table("start,rate_g/min\n0,1.0\n"), START, "protocol", columns)
    with pytest.raises(
        ValueError, match="column 'end_hh:mm:ss' that are not of the form hh:mm:ss"
    ):
        protocol_times(_table("end_hh:mm:ss\n01:30\n"), START, "protocol", columns)


def test_time_cells_of_an_injection_are_written_as_typed() -> None:
    sheet = pd.DataFrame(
        {
            "start_hh:mm": [time_of_day(1, 30)],
            "end_hh:mm": [timedelta(hours=2)],
            "rate_g/min": [1.0],
        }
    )
    stored = time_cells_as_text(sheet)
    assert stored["start_hh:mm"].tolist() == ["01:30"]
    assert stored["end_hh:mm"].tolist() == ["02:00"]


def test_dates_of_a_time_column() -> None:
    later = START + timedelta(hours=1.5)
    df = _table(
        f"datetime,pressure_bar\n{START.isoformat()},1.0\n{later.isoformat()},1.2\n"
    )
    assert protocol_dates(df, "protocol").tolist() == [START, later]


def test_unreadable_dates_are_listed() -> None:
    df = _table(f"datetime,pressure_bar\n{START.isoformat()},1.0\nsoon,1.2\n")
    with pytest.raises(ValueError, match=r"not a date, e\.g\..*row 3 \('soon'\)"):
        protocol_dates(df, "protocol")


def test_times_since_the_start_cannot_define_it() -> None:
    columns = time_columns("start", dated="start")
    with pytest.raises(
        ValueError,
        match=r"column 'start_h'\), which cannot define the start: give dates "
        r"\(column 'start'\)",
    ):
        protocol_dates(_table("start_h,rate_g/min\n1.5,1.0\n"), "protocol", columns)
