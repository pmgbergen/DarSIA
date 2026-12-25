"""Unit tests for setup protocol CSV generation."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from darsia.presets.workflows.config.protocols import ProtocolsConfig
from darsia.presets.workflows.results_folder import INJECTION, protocol_csv
from darsia.presets.workflows.setup.setup_protocols import (
    preview_protocol_setup_conflicts,
    setup_imaging_protocol,
)


def _write_config(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")


def _create_image(path: Path, mtime: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (10, 10), color=(255, 255, 255)).save(path)
    os.utime(path, (mtime, mtime))


def _base_config(tmp_path: Path) -> str:
    return f"""
[data]
folder = "{(tmp_path / "images").as_posix()}"
baseline = "img_0001.JPG"
results = "{(tmp_path / "results").as_posix()}"

[protocols]
injection_mode = "constant"
pressure_temperature = "{(tmp_path / "protocols" / "pressure_temperature_protocol.csv").as_posix()}"
imaging_mode = "ctime"

[protocols.imaging]
"{(tmp_path / "images").as_posix()}" = "{(tmp_path / "protocols" / "imaging_protocol.csv").as_posix()}"
"""


def test_setup_imaging_protocol_generates_the_csv_templates(tmp_path: Path) -> None:
    now = 1_700_000_000
    image_1 = tmp_path / "images" / "img_0001.JPG"
    image_2 = tmp_path / "images" / "img_0002.JPG"
    _create_image(image_1, now)
    _create_image(image_2, now + 60)

    config_path = tmp_path / "config.toml"
    _write_config(config_path, _base_config(tmp_path))

    setup_imaging_protocol(config_path, force=False)

    imaging_path = tmp_path / "protocols" / "imaging_protocol.csv"
    injection_path = protocol_csv(tmp_path / "results", INJECTION)
    pressure_path = tmp_path / "protocols" / "pressure_temperature_protocol.csv"
    assert imaging_path.exists()
    # A constant injection, pressure and temperature are stored with the results,
    # not at the path of a file of the user
    assert injection_path.exists()
    assert not pressure_path.exists()
    assert list((tmp_path / "protocols").iterdir()) == [imaging_path]

    imaging_df = pd.read_csv(imaging_path)
    assert set(imaging_df.columns) == {"path", "datetime"}
    assert imaging_df["path"].tolist() == ["img_0001.JPG", "img_0002.JPG"]

    injection_df = pd.read_csv(injection_path)
    assert set(injection_df.columns) == {
        "id",
        "location_x",
        "location_y",
        "start",
        "end",
        "rate_kg/s",
    }
    assert injection_df["rate_kg/s"].iloc[0] == 0.0
    # From time zero (the baseline, the default) to the last image
    assert pd.to_datetime(injection_df["start"]).tolist() == [
        datetime.fromtimestamp(now)
    ]
    assert pd.to_datetime(injection_df["end"]).tolist() == [
        datetime.fromtimestamp(now + 60)
    ]


def test_setup_imaging_protocol_requires_force_for_existing_files(
    tmp_path: Path,
) -> None:
    now = 1_700_000_000
    _create_image(tmp_path / "images" / "img_0001.JPG", now)
    _create_image(tmp_path / "images" / "img_0002.JPG", now + 60)
    config_path = tmp_path / "config.toml"
    _write_config(config_path, _base_config(tmp_path))

    setup_imaging_protocol(config_path, force=False)
    with pytest.raises(FileExistsError, match="Use --force"):
        setup_imaging_protocol(config_path, force=False)

    setup_imaging_protocol(config_path, force=True)


def test_preview_protocol_setup_conflicts_lists_existing_targets(
    tmp_path: Path,
) -> None:
    now = 1_700_000_000
    _create_image(tmp_path / "images" / "img_0001.JPG", now)
    config_path = tmp_path / "config.toml"
    _write_config(config_path, _base_config(tmp_path))

    setup_imaging_protocol(config_path, force=False)
    conflicts = preview_protocol_setup_conflicts(config_path)

    # Only the generated imaging protocol: the stored protocols are always rewritten
    assert conflicts == [tmp_path / "protocols" / "imaging_protocol.csv"]
    assert all(path.exists() for path in conflicts)


def _with_injection_file(config: str, tmp_path: Path, mode: str | None) -> str:
    """The config with an injection file, in the given mode (None: no mode)."""
    keys = f'injection = "{(tmp_path / "injection_protocol.csv").as_posix()}"\n'
    if mode is not None:
        keys = f'injection_mode = "{mode}"\n' + keys
    return config.replace('injection_mode = "constant"\n', keys)


def test_injection_file_without_a_mode_is_refused(tmp_path: Path) -> None:
    """Without a mode, the experiment has no injection: a set injection file would
    be silently left out, so it is refused."""
    config_path = tmp_path / "config.toml"
    _write_config(
        config_path, _with_injection_file(_base_config(tmp_path), tmp_path, None)
    )
    with pytest.raises(ValueError, match="injection is set, but injection_mode is not"):
        preview_protocol_setup_conflicts(config_path)


@pytest.mark.parametrize("mode", ["none", "constant"])
def test_injection_file_with_another_mode_is_ignored(tmp_path: Path, mode: str) -> None:
    """The GUI keeps the file of a hidden field: only 'Load from CSV' reads it, and
    the setup never writes it."""
    _create_image(tmp_path / "images" / "img_0001.JPG", 1_700_000_000)
    _create_image(tmp_path / "images" / "img_0002.JPG", 1_700_000_060)
    config_path = tmp_path / "config.toml"
    _write_config(
        config_path, _with_injection_file(_base_config(tmp_path), tmp_path, mode)
    )

    assert ProtocolsConfig().load(config_path).injection_protocol() is None
    setup_imaging_protocol(config_path)
    assert not (tmp_path / "injection_protocol.csv").exists()
    stored = protocol_csv(tmp_path / "results", INJECTION)
    assert stored.exists() == (mode == "constant")


def test_injection_from_csv_without_a_file_is_refused(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(
        config_path,
        _base_config(tmp_path).replace('"constant"', '"Load from CSV"'),
    )
    with pytest.raises(ValueError, match="'Load from CSV' needs .*injection"):
        setup_imaging_protocol(config_path)


def test_protocol_config_defaults_to_exif_mode(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(
        config_path,
        """
[protocols]
injection_mode = "Load from CSV"
injection = "injection_protocol.csv"
""",
    )

    config = ProtocolsConfig().load(config_path)
    assert config.imaging_mode == "exif"


def test_protocol_config_supports_per_folder_imaging_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    folder_a = tmp_path / "images_a"
    folder_b = tmp_path / "images_b"
    _write_config(
        config_path,
        f"""
[protocols.imaging]
"{folder_a.as_posix()}" = "{(tmp_path / "protocols" / "imaging_a.csv").as_posix()}"
"{folder_b.as_posix()}" = ["{(tmp_path / "protocols" / "imaging_b.xlsx").as_posix()}", "Sheet1"]
""",
    )

    config = ProtocolsConfig().load(config_path)
    assert isinstance(config.imaging, dict)
    assert config.imaging[folder_a] == tmp_path / "protocols" / "imaging_a.csv"
    assert config.imaging[folder_b] == (
        tmp_path / "protocols" / "imaging_b.xlsx",
        "Sheet1",
    )


def test_setup_imaging_protocol_with_multiple_folders(
    tmp_path: Path,
) -> None:
    now = 1_700_000_000
    _create_image(tmp_path / "images_a" / "img_0001.JPG", now)
    _create_image(tmp_path / "images_b" / "img_0001.JPG", now + 60)

    config_path = tmp_path / "config_multi.toml"
    _write_config(
        config_path,
        f"""
[data]
folders = ["{(tmp_path / "images_a").as_posix()}", "{(tmp_path / "images_b").as_posix()}"]
baseline = "img_0001.JPG"
results = "{(tmp_path / "results").as_posix()}"

[protocols]
injection_mode = "constant"
pressure_temperature = "{(tmp_path / "protocols" / "pressure_temperature_protocol.csv").as_posix()}"
imaging_mode = "ctime"

[protocols.imaging]
"{(tmp_path / "images_a").as_posix()}" = "{(tmp_path / "protocols" / "imaging_a.csv").as_posix()}"
"{(tmp_path / "images_b").as_posix()}" = "{(tmp_path / "protocols" / "imaging_b.csv").as_posix()}"
""",
    )

    setup_imaging_protocol(config_path, force=False)

    imaging_a = pd.read_csv(tmp_path / "protocols" / "imaging_a.csv")
    imaging_b = pd.read_csv(tmp_path / "protocols" / "imaging_b.csv")
    assert imaging_a["path"].tolist() == ["img_0001.JPG"]
    assert imaging_b["path"].tolist() == ["img_0001.JPG"]


def test_setup_imaging_protocol_requires_mapping_for_multiple_folders(
    tmp_path: Path,
) -> None:
    now = 1_700_000_000
    _create_image(tmp_path / "images_a" / "img_0001.JPG", now)
    _create_image(tmp_path / "images_b" / "img_0001.JPG", now + 60)

    config_path = tmp_path / "config_multi_invalid.toml"
    _write_config(
        config_path,
        f"""
[data]
folders = ["{(tmp_path / "images_a").as_posix()}", "{(tmp_path / "images_b").as_posix()}"]
baseline = "img_0001.JPG"
results = "{(tmp_path / "results").as_posix()}"

[protocols]
imaging = "{(tmp_path / "protocols" / "imaging_protocol.csv").as_posix()}"
imaging_mode = "ctime"
""",
    )

    with pytest.raises(ValueError, match="per-folder table"):
        setup_imaging_protocol(config_path, force=False)


def test_protocol_config_treats_blank_strings_as_absent(tmp_path: Path) -> None:
    """Blank/empty-string protocol files should load as None, matching absent-key behavior."""
    config_path = tmp_path / "config.toml"
    _write_config(
        config_path,
        """
[protocols]
injection = ""
blacklist = ""
pressure_temperature = ""
""",
    )

    config = ProtocolsConfig().load(config_path)
    assert config.injection is None
    assert config.blacklist is None
    assert config.pressure_temperature is None


def test_protocol_config_real_path_values_still_parse(tmp_path: Path) -> None:
    """Real non-blank protocol paths should still parse to Path objects."""
    config_path = tmp_path / "config.toml"
    injection_file = tmp_path / "injection.csv"
    blacklist_file = tmp_path / "blacklist.csv"
    pressure_file = tmp_path / "pressure.csv"

    _write_config(
        config_path,
        f"""
[protocols]
injection_mode = "Load from CSV"
injection = "{injection_file.as_posix()}"
blacklist = "{blacklist_file.as_posix()}"
pressure_temperature = "{pressure_file.as_posix()}"
""",
    )

    config = ProtocolsConfig().load(config_path)
    assert config.injection == injection_file
    assert config.blacklist == blacklist_file
    assert config.pressure_temperature == pressure_file
