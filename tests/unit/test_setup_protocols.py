"""Unit tests for setup protocol CSV generation."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from darsia.presets.workflows.config.protocols import ProtocolsConfig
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
injection = "{(tmp_path / "protocols" / "injection_protocol.csv").as_posix()}"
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
    injection_path = tmp_path / "protocols" / "injection_protocol.csv"
    pressure_path = tmp_path / "protocols" / "pressure_temperature_protocol.csv"
    assert imaging_path.exists()
    assert injection_path.exists()
    # A constant pressure and temperature is stored with the results, not at the
    # path of the user's file
    assert not pressure_path.exists()
    assert (tmp_path / "results" / "setup" / "protocols").is_dir()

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

    assert len(conflicts) == 2
    assert all(path.exists() for path in conflicts)


def test_without_injection_the_injection_file_is_left_alone(tmp_path: Path) -> None:
    """injection_mode 'none' neither writes a configured injection file nor counts it
    as a conflict."""
    _create_image(tmp_path / "images" / "img_0001.JPG", 1_700_000_000)
    config_path = tmp_path / "config.toml"
    _write_config(
        config_path,
        _base_config(tmp_path).replace(
            'imaging_mode = "ctime"',
            'imaging_mode = "ctime"\ninjection_mode = "none"\n'
            'experiment_start = "first image"',
        ),
    )

    setup_imaging_protocol(config_path, force=False)

    assert not (tmp_path / "protocols" / "injection_protocol.csv").exists()
    conflicts = preview_protocol_setup_conflicts(config_path)
    assert [path.name for path in conflicts] == ["imaging_protocol.csv"]


def test_injection_mode_without_a_file_is_refused(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(
        config_path,
        "\n".join(
            line
            for line in _base_config(tmp_path).splitlines()
            if not line.startswith("injection =")
        ),
    )
    with pytest.raises(ValueError, match="injection_mode = 'none'"):
        preview_protocol_setup_conflicts(config_path)


def test_protocol_config_defaults_to_exif_mode(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(
        config_path,
        """
[protocols]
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
injection = "{(tmp_path / "protocols" / "injection_protocol.csv").as_posix()}"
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
injection = "{injection_file.as_posix()}"
blacklist = "{blacklist_file.as_posix()}"
pressure_temperature = "{pressure_file.as_posix()}"
""",
    )

    config = ProtocolsConfig().load(config_path)
    assert config.injection == injection_file
    assert config.blacklist == blacklist_file
    assert config.pressure_temperature == pressure_file
