"""Starts that come from a protocol: the earliest start of the injections, the
earliest image."""

from datetime import datetime
from pathlib import Path

import darsia

INJECTION_HEADER = "id,location_x,location_y,start,end,rate_g/min\n"
"""Columns of an injection protocol with a mass rate."""


def test_injection_start_is_the_earliest_injection_start(tmp_path: Path) -> None:
    path = tmp_path / "injection.csv"
    path.write_text(
        INJECTION_HEADER
        + "1,0.5,0.5,2026-01-01T14:00:00,2026-01-01T15:00:00,1\n"
        + "2,0.5,0.5,2026-01-01T12:30:00,2026-01-01T13:00:00,1\n"
    )
    assert darsia.InjectionProtocol(path).start == datetime(2026, 1, 1, 12, 30)


def test_injection_protocol_without_injections_has_no_start(tmp_path: Path) -> None:
    path = tmp_path / "injection.csv"
    path.write_text(INJECTION_HEADER)
    assert darsia.InjectionProtocol(path).start is None


def test_imaging_start_is_the_earliest_image(tmp_path: Path) -> None:
    path = tmp_path / "imaging.csv"
    path.write_text(
        "path,datetime\n"
        "img_0002.JPG,2026-01-01T12:05:00\n"
        "img_0001.JPG,2026-01-01T12:00:00\n"
    )
    assert darsia.ImagingProtocol(path).start == datetime(2026, 1, 1, 12, 0)
