"""The start of the experiment: chosen and stored by the protocol setup
(`experiment.json`), and read from there by the experiment."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from PIL import Image

import darsia
from darsia.presets.workflows.config.fluidflower_config import FluidFlowerConfig
from darsia.presets.workflows.results_folder import experiment_json
from darsia.presets.workflows.setup.setup_protocols import setup_imaging_protocol

FIRST_IMAGE = datetime(2026, 1, 1, 12, 0, 0)
"""Date of the first image (its modification time, imaging mode 'ctime')."""

INJECTION_START = FIRST_IMAGE + timedelta(minutes=30)
"""Start of the first injection of the injection protocol."""


def _config(tmp_path: Path, protocols: str) -> Path:
    """Config of one folder of two images, one minute apart, with the given keys in
    [protocols]."""
    images = tmp_path / "images"
    images.mkdir()
    for i, name in enumerate(["img_0001.JPG", "img_0002.JPG"]):
        Image.new("RGB", (10, 10)).save(images / name)
        date = (FIRST_IMAGE + timedelta(minutes=i)).timestamp()
        os.utime(images / name, (date, date))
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
"{images.as_posix()}" = "{(tmp_path / "imaging.csv").as_posix()}"
""",
        encoding="utf-8",
    )
    return path


def _injection(tmp_path: Path, starts: list[datetime]) -> str:
    """[protocols] keys of an injection protocol (one hour per injection)."""
    path = tmp_path / "injection.csv"
    path.write_text(
        "id,location_x,location_y,start,end,rate_g/min\n"
        + "".join(
            f"{i},0.5,0.5,{start.isoformat()},"
            f"{(start + timedelta(hours=1)).isoformat()},1\n"
            for i, start in enumerate(starts)
        )
    )
    return f'injection_mode = "Load from CSV"\ninjection = "{path.as_posix()}"'


def _stored_start(tmp_path: Path) -> dict:
    return json.loads(experiment_json(tmp_path / "results").read_text())


def _experiment(path: Path) -> darsia.ProtocolledExperiment:
    config = FluidFlowerConfig(path, require_data=False, require_results=False)
    return darsia.ProtocolledExperiment.init_from_config(config)


def test_start_is_the_earliest_injection_start(tmp_path: Path) -> None:
    later = INJECTION_START + timedelta(hours=2)
    path = _config(tmp_path, _injection(tmp_path, [later, INJECTION_START]))
    setup_imaging_protocol(path)

    assert _stored_start(tmp_path) == {
        "start": INJECTION_START.isoformat(),
        "defined_by": "injection start",
    }
    assert _experiment(path).experiment_start == INJECTION_START


def test_start_of_a_constant_injection_is_the_first_image(tmp_path: Path) -> None:
    path = _config(tmp_path, f'injection = "{(tmp_path / "injection.csv").as_posix()}"')
    setup_imaging_protocol(path)
    assert _stored_start(tmp_path)["start"] == FIRST_IMAGE.isoformat()


def test_start_needs_injections(tmp_path: Path) -> None:
    # Without a file, mode 'Load from CSV' writes an empty template to fill in
    injection = tmp_path / "injection.csv"
    path = _config(
        tmp_path,
        f'injection_mode = "Load from CSV"\ninjection = "{injection.as_posix()}"',
    )
    with pytest.raises(ValueError, match="has no injections"):
        setup_imaging_protocol(path)
    assert injection.exists()
    assert not experiment_json(tmp_path / "results").exists()


def test_start_needs_an_injection_protocol(tmp_path: Path) -> None:
    path = _config(tmp_path, "")
    with pytest.raises(ValueError, match="no injection protocol"):
        setup_imaging_protocol(path)


def test_experiment_needs_the_stored_start(tmp_path: Path) -> None:
    path = _config(tmp_path, _injection(tmp_path, [INJECTION_START]))
    setup_imaging_protocol(path)
    experiment_json(tmp_path / "results").unlink()
    with pytest.raises(FileNotFoundError, match="experiment.json.*protocol setup"):
        _experiment(path)


def test_experiment_uses_the_stored_start(tmp_path: Path) -> None:
    """The experiment reads the stored start, not the injection protocol."""
    path = _config(tmp_path, _injection(tmp_path, [INJECTION_START]))
    setup_imaging_protocol(path)
    stored = INJECTION_START - timedelta(days=1)
    experiment_json(tmp_path / "results").write_text(
        json.dumps({"start": stored.isoformat(), "defined_by": "injection start"})
    )
    assert _experiment(path).experiment_start == stored
