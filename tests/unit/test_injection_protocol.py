"""The injection protocol: injected amounts until a time since the start of the
experiment, from injections given as dates or as times since the start."""

from datetime import datetime
from pathlib import Path

import pytest

import darsia

START = datetime(2026, 1, 1, 12, 0, 0)
"""Start of the experiment."""

HEADER = "id,location_x,location_y,{start},{end},rate_g/s\n"
"""Columns of an injection protocol with a mass rate in g/s."""


def _protocol(tmp_path: Path, start: str, end: str, rows: list[str]) -> Path:
    """Protocol file with the given headers of the start and end, and rows of
    'location_x,location_y,start,end,rate'."""
    path = tmp_path / "injection.csv"
    path.write_text(
        HEADER.format(start=start, end=end)
        + "".join(f"{i},{row}\n" for i, row in enumerate(rows))
    )
    return path


def test_dates_and_times_since_the_start_give_the_same_amounts(
    tmp_path: Path,
) -> None:
    dated = darsia.InjectionProtocol(
        _protocol(
            tmp_path,
            "start",
            "end",
            [
                "0.5,0.5,2026-01-01T12:30:00,2026-01-01T13:30:00,1",
                "0.5,0.5,2026-01-01T14:00:00,2026-01-01T14:15:00,2",
            ],
        ),
        START,
    )
    relative = darsia.InjectionProtocol(
        _protocol(
            tmp_path,
            "start_hh:mm",
            "end_hh:mm",
            ["0.5,0.5,00:30,01:30,1", "0.5,0.5,02:00,02:15,2"],
        )
    )
    assert relative.df["start_s"].tolist() == [1800.0, 7200.0]
    assert relative.df["end_s"].tolist() == [5400.0, 8100.0]
    for time in [0.0, 1800.0, 2700.0, 5400.0, 6000.0, 7200.0, 7650.0, 9000.0]:
        assert dated.injected_mass(time) == relative.injected_mass(time)
    assert relative.injected_mass(9000.0) == pytest.approx(3.6 + 1.8)


@pytest.mark.parametrize(
    "time, seconds",
    [
        (0.0, 0.0),
        (1800.0, 1800.0),
        (3600.0, 3600.0),
        (5400.0, 3600.0),
        (9000.0, 5400.0),
        (20000.0, 7200.0),
    ],
)
def test_each_injection_counts_over_its_own_interval(
    tmp_path: Path, time: float, seconds: float
) -> None:
    """Two injections of one hour, two hours apart: before, during and after each."""
    protocol = darsia.InjectionProtocol(
        _protocol(
            tmp_path,
            "start_s",
            "end_s",
            ["0.5,0.5,0,3600,1", "0.5,0.5,7200,10800,1"],
        )
    )
    assert protocol.injected_mass(time) == pytest.approx(seconds * 1e-3)


@pytest.mark.parametrize(
    "time, seconds", [(-1800.0, 1800.0), (0.0, 3600.0), (3600.0, 5400.0)]
)
def test_injection_before_time_zero_counts(
    tmp_path: Path, time: float, seconds: float
) -> None:
    """An injection from an hour before the start to half an hour after it."""
    protocol = darsia.InjectionProtocol(
        _protocol(
            tmp_path,
            "start",
            "end",
            ["0.5,0.5,2026-01-01T11:00:00,2026-01-01T12:30:00,1"],
        ),
        START,
    )
    assert protocol.df["start_s"].tolist() == [-3600.0]
    assert protocol.injected_mass(time) == pytest.approx(seconds * 1e-3)


def test_only_injections_in_the_roi_count(tmp_path: Path) -> None:
    protocol = darsia.InjectionProtocol(
        _protocol(
            tmp_path,
            "start_s",
            "end_s",
            ["0.25,0.25,0,100,1", "0.75,0.75,0,100,2"],
        )
    )
    roi = darsia.CoordinateArray([[0.0, 0.0], [0.5, 0.5]])
    assert protocol.injected_mass(100.0, roi=roi) == pytest.approx(0.1)
    assert protocol.injected_mass(100.0) == pytest.approx(0.3)


def test_injected_amount_needs_a_time(tmp_path: Path) -> None:
    protocol = darsia.InjectionProtocol(
        _protocol(tmp_path, "start_s", "end_s", ["0.5,0.5,0,100,1"])
    )
    with pytest.raises(ValueError, match="needs a time since the start"):
        protocol.injected_mass(None)


def test_dates_need_a_start(tmp_path: Path) -> None:
    path = _protocol(
        tmp_path,
        "start",
        "end",
        ["0.5,0.5,2026-01-01T12:30:00,2026-01-01T13:30:00,1"],
    )
    with pytest.raises(ValueError, match="need a dated start of the experiment"):
        darsia.InjectionProtocol(path)


@pytest.mark.parametrize(
    "header, message",
    [
        ("id,location_x,start_s,end_s,rate_g/s", r"lacks the columns \['location_y'\]"),
        ("id,location_x,location_y,start_s,end_s", "has no rate column"),
        (
            "id,location_x,location_y,start_s,end_s,rate_sccm",
            r"lacks the columns \['density kg/m3'\]",
        ),
        ("id,location_x,location_y,start_s,rate_g/s", "needs exactly one time column"),
    ],
)
def test_missing_columns_name_the_file(
    tmp_path: Path, header: str, message: str
) -> None:
    path = tmp_path / "injection.csv"
    row = ",".join("0" for _ in header.split(","))
    path.write_text(f"{header}\n{row}\n")
    with pytest.raises(ValueError, match=rf"injection\.csv {message}"):
        darsia.InjectionProtocol(path)
