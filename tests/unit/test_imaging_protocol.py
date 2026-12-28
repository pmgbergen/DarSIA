"""The imaging protocol: the time of each image, from dates or from times since the
start of the experiment."""

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

import darsia

START = datetime(2026, 1, 1, 12, 0, 0)
"""Start of the experiment."""


def _protocol(tmp_path: Path, header: str, times: list[str]) -> Path:
    """Protocol file with the time column `header` and one image per time."""
    path = tmp_path / "imaging.csv"
    path.write_text(
        f"path,{header}\n"
        + "".join(f"img_{i:04d}.JPG,{time}\n" for i, time in enumerate(times))
    )
    return path


def _image(i: int) -> Path:
    return Path("images") / f"img_{i:04d}.JPG"


def test_dates_and_times_since_the_start_give_the_same_times(tmp_path: Path) -> None:
    dated = darsia.ImagingProtocol(
        _protocol(tmp_path, "datetime", ["2026-01-01 12:00:00", "2026-01-01 13:30:00"]),
        START,
    )
    relative = darsia.ImagingProtocol(
        _protocol(tmp_path, "time_hh:mm", ["00:00", "01:30"])
    )
    for i, seconds in enumerate([0.0, 5400.0]):
        assert dated.get_time(_image(i)) == seconds
        assert relative.get_time(_image(i)) == seconds
    assert dated.dated and not relative.dated


def test_a_dated_table_keeps_its_dates(tmp_path: Path) -> None:
    """The dates of a dated table are primary: as in the table, also without the
    start; a table of times since the start has none."""
    path = _protocol(tmp_path, "datetime", ["2026-01-01 13:30:00"])
    for start in (None, START):
        protocol = darsia.ImagingProtocol(path, start)
        assert protocol.get_datetime(_image(0)) == START + timedelta(minutes=90)
    relative = darsia.ImagingProtocol(_protocol(tmp_path, "time_min", ["90"]), START)
    assert relative.get_datetime(_image(0)) is None


def test_a_dated_table_needs_the_start_for_times(tmp_path: Path) -> None:
    protocol = darsia.ImagingProtocol(
        _protocol(tmp_path, "datetime", ["2026-01-01 13:30:00"])
    )
    with pytest.raises(ValueError, match="need the start of the experiment"):
        protocol.get_time(_image(0))


def test_times_since_the_start_cannot_define_it(tmp_path: Path) -> None:
    """A table of times since the start needs no start, and gives no first date."""
    protocol = darsia.ImagingProtocol(_protocol(tmp_path, "time_s", ["30", "90"]))
    assert protocol.get_time(_image(1)) == 90.0
    with pytest.raises(ValueError, match="cannot define the start"):
        protocol.first_image


@pytest.mark.parametrize(
    "header, time",
    [
        ("time_s", "5400"),
        ("time_min", "90"),
        ("time_h", "1.5"),
        ("time_hh:mm", "01:30"),
        ("time_hh:mm:ss", "01:30:00"),
        ("time_dd:hh:mm:ss", "00:01:30:00"),
    ],
)
def test_formats_of_times_since_the_start(
    tmp_path: Path, header: str, time: str
) -> None:
    protocol = darsia.ImagingProtocol(_protocol(tmp_path, header, [time]))
    assert protocol.get_time(_image(0)) == 5400.0


def test_times_out_of_format_are_listed_by_row(tmp_path: Path) -> None:
    path = _protocol(tmp_path, "time_hh:mm:ss", ["00:00:00", "01:30"])
    with pytest.raises(ValueError, match=r"row 3 \('01:30'\)"):
        darsia.ImagingProtocol(path)
    path = _protocol(tmp_path, "datetime", ["2026-01-01 12:00:00", "noon"])
    with pytest.raises(ValueError, match=r"not a date.*row 3 \('noon'\)"):
        darsia.ImagingProtocol(path)


def test_one_time_column(tmp_path: Path) -> None:
    path = tmp_path / "imaging.csv"
    path.write_text("path,datetime,time_s\nimg_0000.JPG,2026-01-01 12:00:00,0\n")
    with pytest.raises(ValueError, match="exactly one time column"):
        darsia.ImagingProtocol(path)


def test_images_not_listed_and_blacklisted(tmp_path: Path) -> None:
    blacklist = tmp_path / "blacklist.csv"
    blacklist.write_text("path\nimg_0001.JPG\n")
    protocol = darsia.ImagingProtocol(
        _protocol(tmp_path, "time_s", ["0", "60"]), blacklist=blacklist
    )
    assert not protocol.is_blacklisted(_image(0))
    assert protocol.is_blacklisted(_image(1))
    with pytest.raises(ValueError, match="does not list the image"):
        protocol.get_time(_image(2))


def test_the_protocol_needs_the_column_path(tmp_path: Path) -> None:
    path = tmp_path / "imaging.csv"
    path.write_text("image,time_s\nimg_0000.JPG,0\n")
    with pytest.raises(ValueError, match=r"imaging\.csv lacks the columns \['path'\]"):
        darsia.ImagingProtocol(path)


def test_the_blacklist_needs_the_header_path(tmp_path: Path) -> None:
    """A file of bare paths would lose its first path to the header."""
    blacklist = tmp_path / "blacklist.csv"
    blacklist.write_text("img_0000.JPG\nimg_0001.JPG\n")
    path = _protocol(tmp_path, "time_s", ["0", "60"])
    message = r"blacklist .*blacklist\.csv lacks the columns \['path'\]"
    with pytest.raises(ValueError, match=message):
        darsia.ImagingProtocol(path, blacklist=blacklist)


def test_the_protocol_is_a_csv_or_an_excel_file(tmp_path: Path) -> None:
    path = _protocol(tmp_path, "time_s", ["0"])
    with pytest.raises(ValueError, match=r"imaging\.csv is a CSV, which has no sheet"):
        darsia.ImagingProtocol((path, "Sheet1"))
    text = path.rename(tmp_path / "imaging.txt")
    with pytest.raises(ValueError, match=r"imaging\.txt is neither a CSV nor an Excel"):
        darsia.ImagingProtocol(text)


def test_an_excel_file_is_read_from_its_first_sheet(tmp_path: Path) -> None:
    """Without a sheet, as a bare path in the config."""
    path = tmp_path / "imaging.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"path": ["img_0000.JPG"], "time_s": [90]}).to_excel(
            writer, sheet_name="imaging", index=False
        )
        pd.DataFrame({"notes": ["other"]}).to_excel(
            writer, sheet_name="notes", index=False
        )
    assert darsia.ImagingProtocol(path).get_time(_image(0)) == 90.0
