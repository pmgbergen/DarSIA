"""The start of the experiment: chosen and stored by the setup of the start
(`experiment.json`), which the protocol setup also runs, and read from there by the
experiment."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from PIL import Image

import darsia
from darsia.presets.workflows.config.fluidflower_config import FluidFlowerConfig
from darsia.presets.workflows.results_folder import (
    experiment_json,
    has_workflow_output,
)
from darsia.presets.workflows.setup.setup_protocols import (
    setup_experiment_start,
    setup_imaging_protocol,
)

FIRST_IMAGE = datetime(2026, 1, 1, 12, 0, 0)
"""Date of the first image (its modification time, imaging mode 'ctime')."""

INJECTION_START = FIRST_IMAGE + timedelta(minutes=30)
"""Start of the first injection of the injection protocol."""

NO_INJECTION = 'injection_mode = "none"'
"""[protocols] key of an experiment without injection."""


def _config(
    tmp_path: Path,
    protocols: str,
    folders: dict[str, datetime] | None = None,
    imaging_mode: str = "ctime",
) -> Path:
    """Config of folders of two images each, one minute apart from the date of the
    folder (their modification times), with the given keys in [protocols]. The
    imaging protocol of folder `<name>` is `imaging_<name>.csv`."""
    folders = folders or {"images": FIRST_IMAGE}
    imaging = []
    for name, first in folders.items():
        images = tmp_path / name
        images.mkdir()
        for i, image in enumerate(["img_0001.JPG", "img_0002.JPG"]):
            Image.new("RGB", (10, 10)).save(images / image)
            date = (first + timedelta(minutes=i)).timestamp()
            os.utime(images / image, (date, date))
        protocol = tmp_path / f"imaging_{name}.csv"
        imaging.append(f'"{images.as_posix()}" = "{protocol.as_posix()}"')
    data_folders = ", ".join(f'"{(tmp_path / name).as_posix()}"' for name in folders)
    imaging_table = "\n".join(imaging)
    path = tmp_path / "config.toml"
    path.write_text(
        f"""
[data]
folders = [{data_folders}]
baseline = "img_0001.JPG"
results = "{(tmp_path / "results").as_posix()}"

[protocols]
imaging_mode = "{imaging_mode}"
{protocols}

[protocols.imaging]
{imaging_table}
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


def test_injection_mode_needs_a_file(tmp_path: Path) -> None:
    """Without a file, the default injection mode 'constant' names both fixes."""
    path = _config(tmp_path, "")
    with pytest.raises(ValueError, match="needs .*injection.*injection_mode = 'none'"):
        setup_imaging_protocol(path)


def test_injection_start_needs_an_injection_protocol(tmp_path: Path) -> None:
    path = _config(tmp_path, NO_INJECTION)
    with pytest.raises(ValueError, match="no injection protocol.*'none'"):
        setup_imaging_protocol(path)
    assert not experiment_json(tmp_path / "results").exists()


def test_experiment_without_injection(tmp_path: Path) -> None:
    """With injection_mode 'none', a configured file is neither written nor read."""
    injection = tmp_path / "injection.csv"
    path = _config(
        tmp_path,
        f'experiment_start = "first image"\n{NO_INJECTION}\n'
        f'injection = "{injection.as_posix()}"',
    )
    setup_imaging_protocol(path)
    assert not injection.exists()
    assert _experiment(path).injection_protocol is None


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


def test_default_rule_is_the_injection_start(tmp_path: Path) -> None:
    config = FluidFlowerConfig(
        _config(tmp_path, ""), require_data=False, require_results=False
    )
    assert config.protocols.experiment_start == "injection start"


def test_start_is_the_first_image_of_all_folders(tmp_path: Path) -> None:
    later = FIRST_IMAGE + timedelta(days=1)
    path = _config(
        tmp_path,
        f'experiment_start = "first image"\n{NO_INJECTION}',
        folders={"a": later, "b": FIRST_IMAGE},
    )
    setup_imaging_protocol(path)
    assert _stored_start(tmp_path) == {
        "start": FIRST_IMAGE.isoformat(),
        "defined_by": "first image",
    }


def test_start_is_the_date_of_the_baseline_in_the_imaging_protocol(
    tmp_path: Path,
) -> None:
    """With an imaging protocol of the user, the date is that of the protocol, not
    the modification time of the file."""
    path = _config(
        tmp_path,
        f'experiment_start = "baseline"\n{NO_INJECTION}',
        imaging_mode="Load from CSV",
    )
    baseline = FIRST_IMAGE - timedelta(days=3)
    (tmp_path / "imaging_images.csv").write_text(
        "path,datetime\n"
        f"img_0001.JPG,{baseline.isoformat()}\n"
        f"img_0002.JPG,{(baseline + timedelta(hours=1)).isoformat()}\n"
    )
    setup_imaging_protocol(path)
    assert _stored_start(tmp_path) == {
        "start": baseline.isoformat(),
        "defined_by": "baseline",
    }


def test_start_is_the_date_of_a_chosen_image(tmp_path: Path) -> None:
    path = _config(
        tmp_path,
        'experiment_start = "image"\nexperiment_start_image = "img_0002.JPG"\n'
        + NO_INJECTION,
    )
    setup_imaging_protocol(path)
    assert _stored_start(tmp_path) == {
        "start": (FIRST_IMAGE + timedelta(minutes=1)).isoformat(),
        "defined_by": "image",
    }


@pytest.mark.parametrize(
    "value",
    ['"2026-02-01 08:30:00"', '"2026-02-01T08:30:00"', "2026-02-01T08:30:00"],
)
def test_start_is_a_given_date(tmp_path: Path, value: str) -> None:
    """Quoted with a space or a 'T', or a TOML date without quotes."""
    path = _config(
        tmp_path,
        f'experiment_start = "date"\nexperiment_start_date = {value}\n{NO_INJECTION}',
    )
    setup_imaging_protocol(path)
    assert _stored_start(tmp_path) == {
        "start": "2026-02-01T08:30:00",
        "defined_by": "date",
    }


@pytest.mark.parametrize(
    "keys, match",
    [
        ('experiment_start = "date"', "requires .*experiment_start_date"),
        (
            'experiment_start = "date"\nexperiment_start_date = "tomorrow"',
            "is not a date",
        ),
        (
            'experiment_start = "date"\n'
            'experiment_start_date = "2026-02-01T08:30:00+01:00"',
            "time zone",
        ),
        ('experiment_start = "image"', "requires .*experiment_start_image"),
        (
            'experiment_start = "image"\nexperiment_start_image = "missing.JPG"',
            "no imaging protocol lists it",
        ),
        ('experiment_start = "last image"', "must be one of"),
    ],
)
def test_rule_without_a_start_is_refused(
    tmp_path: Path, keys: str, match: str
) -> None:
    path = _config(tmp_path, f"{keys}\n{NO_INJECTION}")
    with pytest.raises(ValueError, match=match):
        setup_imaging_protocol(path)
    assert not experiment_json(tmp_path / "results").exists()


def test_start_is_stored_again_without_regenerating_the_protocols(
    tmp_path: Path,
) -> None:
    """A new rule needs only the setup of the start: the protocol setup would need
    --force to overwrite the generated imaging protocol."""
    rule = 'experiment_start = "injection start"'
    path = _config(tmp_path, rule + "\n" + _injection(tmp_path, [INJECTION_START]))
    setup_imaging_protocol(path)
    imaging = tmp_path / "imaging_images.csv"
    generated = imaging.read_bytes()

    date = datetime(2026, 2, 1, 8, 30)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            rule, f'experiment_start = "date"\nexperiment_start_date = "{date}"'
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileExistsError, match="--force"):
        setup_imaging_protocol(path)

    assert setup_experiment_start(path) == date
    assert _stored_start(tmp_path) == {"start": date.isoformat(), "defined_by": "date"}
    assert imaging.read_bytes() == generated


def test_start_step_needs_the_imaging_protocols(tmp_path: Path) -> None:
    path = _config(tmp_path, f'experiment_start = "first image"\n{NO_INJECTION}')
    with pytest.raises(FileNotFoundError, match="--protocol"):
        setup_experiment_start(path)


def test_sidebar_shows_the_stored_start(tmp_path: Path) -> None:
    path = _config(tmp_path, _injection(tmp_path, [INJECTION_START]))
    assert not has_workflow_output("preprocessing", path, ["experiment_start"])
    setup_imaging_protocol(path)
    assert has_workflow_output("preprocessing", path, ["experiment_start"])
