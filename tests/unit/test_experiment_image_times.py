"""The experiment gives each image its time from its imaging protocol, and its date in
the direction of the table; images are selected in seconds."""

from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

import darsia
from darsia.presets.workflows.config.time_data import TimeWindow
from darsia.presets.workflows.rig import Rig

START = datetime(2026, 1, 1, 12, 0, 0)
"""Start of the experiment."""

DATED = ["2026-01-01 12:00:00", "2026-01-01 12:10:00", "2026-01-01 12:20:00"]
"""Dates of the images, 10 minutes apart from the start."""

RELATIVE = ["0", "10", "20"]
"""The same, in minutes since the start."""


def _experiment(
    tmp_path: Path, header: str, times: list[str]
) -> tuple[darsia.ProtocolledExperiment, list[Path]]:
    """An experiment with one small PNG image per time, and its images."""
    folder = tmp_path / "images"
    folder.mkdir()
    images = [folder / f"img_{i:04d}.png" for i in range(len(times))]
    for image in images:
        cv2.imwrite(str(image), np.zeros((4, 6, 3), dtype=np.uint8))
    protocol = tmp_path / "imaging.csv"
    protocol.write_text(
        f"path,{header}\n"
        + "".join(f"{image.name},{time}\n" for image, time in zip(images, times))
    )
    pressure_temperature = tmp_path / "pressure_temperature.csv"
    pressure_temperature.write_text(
        "time_s,pressure_bar,temperature_celsius,pressure_gradient_bar,"
        "temperature_gradient_celsius\n0,1.013,20.0,0.0,0.0\n"
    )
    experiment = darsia.ProtocolledExperiment(
        data=images,
        imaging_protocol=protocol,
        start=START,
        pressure_temperature_protocol=pressure_temperature,
    )
    return experiment, images


@pytest.mark.parametrize("header, times", [("datetime", DATED), ("time_min", RELATIVE)])
def test_times_and_dates_of_the_images(
    tmp_path: Path, header: str, times: list[str]
) -> None:
    """A dated table gives its dates and their times since the start; a table of
    times since the start gives its times and the start plus the time as date."""
    experiment, images = _experiment(tmp_path, header, times)
    for i, image in enumerate(images):
        assert experiment.get_time(image) == 600.0 * i
        assert experiment.get_datetime(image) == START + timedelta(minutes=10 * i)


@pytest.mark.parametrize("header, times", [("datetime", DATED), ("time_min", RELATIVE)])
def test_selection_in_seconds(tmp_path: Path, header: str, times: list[str]) -> None:
    experiment, images = _experiment(tmp_path, header, times)
    # Times in hours since the start; the tolerance in seconds
    assert experiment.find_images_for_times([1 / 6, 0.0]) == [images[1], images[0]]
    assert experiment.find_images_for_times([0.25], tol=60) == []
    window = TimeWindow(start="00:05:00", end="00:30:00")
    assert experiment.find_images_for_time_windows([window]) == images[1:]


@pytest.mark.parametrize("header, times", [("datetime", DATED), ("time_min", RELATIVE)])
def test_rig_reads_the_time_and_date_of_the_protocol(
    tmp_path: Path, header: str, times: list[str]
) -> None:
    experiment, images = _experiment(tmp_path, header, times)
    reader = Rig()
    reader.load_experiment(experiment)
    image = reader.read(images[2])
    assert image.time == 1200.0
    assert image.date == START + timedelta(minutes=20)
