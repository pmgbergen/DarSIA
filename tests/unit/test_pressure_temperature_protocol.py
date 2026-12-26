"""The pressure/temperature protocol: stored by the protocol setup from the inputs in
[protocols] (constant values or a file of the user), and read from there only."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

import darsia
from darsia.presets.workflows.config.fluidflower_config import FluidFlowerConfig
from darsia.presets.workflows.results_folder import (
    INJECTION,
    PRESSURE_TEMPERATURE,
    _has_configured_protocol_files,
    experiment_json,
    protocol_csv,
)
from darsia.presets.workflows.setup.setup_protocols import setup_imaging_protocol

START = datetime(2026, 1, 1, 12, 0, 0)
"""Start of the experiment."""


def _write_protocol(path: Path, rows: list[tuple[datetime, float, float]]) -> Path:
    """Protocol file of (date, pressure, temperature) rows with gradients 0.1, 0.2."""
    pd.DataFrame(
        {
            "datetime": [date.isoformat() for date, _, _ in rows],
            "pressure_bar": [pressure for _, pressure, _ in rows],
            "temperature_celsius": [temperature for _, _, temperature in rows],
            "pressure_gradient_bar": [0.1] * len(rows),
            "temperature_gradient_celsius": [0.2] * len(rows),
        }
    ).to_csv(path, index=False)
    return path


def _two_rows(path: Path) -> Path:
    """Protocol from (1 bar, 20 C) to (2 bar, 30 C) over two hours."""
    return _write_protocol(
        path, [(START, 1.0, 20.0), (START + timedelta(hours=2), 2.0, 30.0)]
    )


def test_protocol_of_one_row_is_constant(tmp_path: Path) -> None:
    protocol = darsia.PressureTemperatureProtocol(
        _write_protocol(tmp_path / "pt.csv", [(START, 1.2, 22.0)]), START
    )
    assert protocol.is_constant
    for time in [None, -86400.0, 100 * 86400.0]:
        assert protocol.state(time).key == (1.2, 22.0, 0.1, 0.2)


def test_protocol_is_interpolated_and_needs_a_time(tmp_path: Path) -> None:
    protocol = darsia.PressureTemperatureProtocol(_two_rows(tmp_path / "pt.csv"), START)

    assert not protocol.is_constant
    assert protocol.df["time_s"].tolist() == [0.0, 7200.0]
    assert protocol.state(3600.0).key == (1.5, 25.0, 0.1, 0.2)
    # Before the first and after the last row, the values of that row
    assert protocol.state(-3600.0).key == (1.0, 20.0, 0.1, 0.2)
    assert protocol.state(3 * 3600.0).key == (2.0, 30.0, 0.1, 0.2)
    with pytest.raises(ValueError, match="needs a time"):
        protocol.state()


def test_dated_and_relative_protocols_give_the_same_states(tmp_path: Path) -> None:
    """Dates count from the start, relative times are relative to it already."""
    relative = tmp_path / "relative.csv"
    _two_rows(tmp_path / "dated.csv")
    pd.read_csv(tmp_path / "dated.csv").drop(columns="datetime").assign(
        time_h=[0.0, 2.0]
    ).to_csv(relative, index=False)

    dated = darsia.PressureTemperatureProtocol(tmp_path / "dated.csv", START)
    for time in [-3600.0, 0.0, 1800.0, 3600.0, 7200.0, 9000.0]:
        assert (
            dated.state(time).key
            == darsia.PressureTemperatureProtocol(relative).state(time).key
        )
    # A later start moves the dated protocol only
    later = darsia.PressureTemperatureProtocol(
        tmp_path / "dated.csv", START + timedelta(hours=1)
    )
    assert later.state(0.0).key == (1.5, 25.0, 0.1, 0.2)
    shifted = darsia.PressureTemperatureProtocol(relative, START + timedelta(hours=1))
    assert shifted.state(0.0).key == (1.0, 20.0, 0.1, 0.2)


def test_dated_protocol_needs_a_start(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dated start of the experiment"):
        darsia.PressureTemperatureProtocol(_two_rows(tmp_path / "pt.csv"))


def _config(tmp_path: Path, protocols: str) -> Path:
    """Config of one folder of two images with the given pressure/temperature keys."""
    images = tmp_path / "images"
    images.mkdir()
    now = START.timestamp()
    for i, name in enumerate(["img_0001.JPG", "img_0002.JPG"]):
        Image.new("RGB", (10, 10)).save(images / name)
        os.utime(images / name, (now + 60 * i, now + 60 * i))
    path = tmp_path / "config.toml"
    path.write_text(
        f"""
[data]
folder = "{images.as_posix()}"
baseline = "img_0001.JPG"
results = "{(tmp_path / "results").as_posix()}"

[protocols]
imaging_mode = "ctime"
{protocols}

[protocols.imaging]
"{images.as_posix()}" = "{(tmp_path / "protocols" / "imaging.csv").as_posix()}"
""",
        encoding="utf-8",
    )
    return path


def _protocol(path: Path) -> darsia.PressureTemperatureProtocol:
    """The protocol of the experiment of the config."""
    config = FluidFlowerConfig(path, require_data=False, require_results=False)
    return darsia.ProtocolledExperiment.init_from_config(
        config
    ).pressure_temperature_protocol


def test_constant_mode_stores_the_config_values(tmp_path: Path) -> None:
    user_file = tmp_path / "user.csv"
    path = _config(
        tmp_path,
        f"""pressure_temperature_mode = "constant"
pressure_bar = 1.5
temperature_celsius = 25.0
pressure_temperature = "{user_file.as_posix()}"
""",
    )
    setup_imaging_protocol(path)

    # The file of the user is not written (nor needed) in constant mode
    assert not user_file.exists()
    assert protocol_csv(tmp_path / "results", PRESSURE_TEMPERATURE).exists()
    protocol = _protocol(path)
    assert protocol.is_constant
    assert protocol.state().key == (1.5, 25.0, 0.0, 0.0)


def test_constant_mode_stores_the_gradients_of_the_config(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        """pressure_gradient_bar = 0.01
temperature_gradient_celsius = -1.0
""",
    )
    setup_imaging_protocol(path)
    assert _protocol(path).state().key == (1.013, 20.0, 0.01, -1.0)


def test_load_from_csv_mode_stores_the_file_of_the_user(tmp_path: Path) -> None:
    user_file = _two_rows(tmp_path / "user.csv")
    path = _config(
        tmp_path,
        f"""pressure_temperature_mode = "Load from CSV"
pressure_temperature = "{user_file.as_posix()}"
""",
    )
    setup_imaging_protocol(path)

    # The analysis reads the stored protocol, not the file of the user
    user_file.unlink()
    protocol = _protocol(path)
    assert not protocol.is_constant
    assert protocol.state(3600.0).key == (1.5, 25.0, 0.1, 0.2)


def test_stored_protocol_is_rewritten_by_the_setup(tmp_path: Path) -> None:
    path = _config(tmp_path, "pressure_bar = 1.5")
    setup_imaging_protocol(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace("1.5", "2.5"), encoding="utf-8"
    )
    setup_imaging_protocol(path, force=True)
    assert _protocol(path).state().key == (2.5, 20.0, 0.0, 0.0)


def test_load_from_csv_mode_needs_the_file(tmp_path: Path) -> None:
    path = _config(tmp_path, 'pressure_temperature_mode = "Load from CSV"')
    with pytest.raises(ValueError, match="requires"):
        setup_imaging_protocol(path)


def test_analysis_needs_the_protocol_setup(tmp_path: Path) -> None:
    path = _config(tmp_path, "")
    with pytest.raises(FileNotFoundError, match="protocol setup"):
        _protocol(path)


def test_protocol_status_follows_the_stored_protocols(tmp_path: Path) -> None:
    merged = {
        "data": {"results": (tmp_path / "results").as_posix()},
        "protocols": {"injection_mode": "constant"},
    }
    assert not _has_configured_protocol_files(merged)
    stored = protocol_csv(tmp_path / "results", PRESSURE_TEMPERATURE)
    stored.parent.mkdir(parents=True)
    stored.touch()
    experiment_json(tmp_path / "results").touch()
    # The stored injection protocol is needed as well, unless there is no injection
    assert not _has_configured_protocol_files(merged)
    protocol_csv(tmp_path / "results", INJECTION).touch()
    assert _has_configured_protocol_files(merged)
    protocol_csv(tmp_path / "results", INJECTION).unlink()
    merged["protocols"]["injection_mode"] = "none"
    assert _has_configured_protocol_files(merged)
