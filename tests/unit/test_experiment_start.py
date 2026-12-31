"""The start of the experiment: chosen and stored by the setup of the start
(`experiment.json`), which the protocol setup also runs, and read from there by the
experiment."""

from __future__ import annotations

import json
import logging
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
    experiment_json,
    has_workflow_output,
    protocol_csv,
)
from darsia.presets.workflows.setup.setup_protocols import (
    setup_experiment_start,
    setup_imaging_protocol,
)

FIRST_IMAGE = datetime(2026, 1, 1, 12, 0, 0)
"""Date of the first image (its modification time, imaging mode 'ctime')."""

INJECTION_START = FIRST_IMAGE + timedelta(minutes=30)
"""Start of the first injection of the injection protocol."""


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
    path = _config(
        tmp_path,
        'experiment_start = "injection start"\n'
        + _injection(tmp_path, [later, INJECTION_START]),
    )
    setup_imaging_protocol(path)

    assert _stored_start(tmp_path) == {
        "start": INJECTION_START.isoformat(),
        "defined_by": "injection start",
    }
    assert _experiment(path).experiment_start == INJECTION_START


def test_injection_start_of_a_constant_injection_is_refused(tmp_path: Path) -> None:
    """A constant injection starts at the start of the experiment: circular."""
    path = _config(
        tmp_path, 'experiment_start = "injection start"\ninjection_mode = "constant"'
    )
    with pytest.raises(ValueError, match="constant injection .* starts at the start"):
        setup_imaging_protocol(path)
    assert not experiment_json(tmp_path / "results").exists()


def test_injection_start_needs_dates(tmp_path: Path) -> None:
    """Times since the start of the experiment count from the start they would
    define: circular."""
    injection = tmp_path / "injection.csv"
    injection.write_text(
        "id,location_x,location_y,start_h,end_h,rate_g/min\n1,0.5,0.5,0.5,1.5,1\n"
    )
    path = _config(
        tmp_path,
        'experiment_start = "injection start"\ninjection_mode = "Load from CSV"\n'
        f'injection = "{injection.as_posix()}"',
    )
    with pytest.raises(ValueError, match="cannot define the start.*another rule"):
        setup_imaging_protocol(path)
    assert not experiment_json(tmp_path / "results").exists()


def _stored_injection(tmp_path: Path) -> pd.DataFrame:
    return pd.read_csv(protocol_csv(tmp_path / "results", INJECTION))


def test_constant_injection_follows_the_start(tmp_path: Path) -> None:
    """The stored constant injection runs from time zero to the last image, in time
    since the start; storing a later start again shortens it, and the mode 'none'
    removes it."""
    path = _config(tmp_path, 'injection_mode = "constant"')
    setup_imaging_protocol(path)
    stored = _stored_injection(tmp_path)
    assert stored["start_s"].tolist() == [0.0]
    assert stored["end_s"].tolist() == [60.0]
    assert _experiment(path).injection_protocol.df["start_s"].tolist() == [0.0]

    date = FIRST_IMAGE + timedelta(seconds=30)
    rule = f'experiment_start = "date"\nexperiment_start_date = "{date}"\n'
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "[protocols]\n", "[protocols]\n" + rule
        ),
        encoding="utf-8",
    )
    setup_experiment_start(path)
    stored = _stored_injection(tmp_path)
    assert stored["start_s"].tolist() == [0.0]
    assert stored["end_s"].tolist() == [30.0]

    path.write_text(
        path.read_text(encoding="utf-8").replace('"constant"', '"none"'),
        encoding="utf-8",
    )
    setup_experiment_start(path)
    assert not protocol_csv(tmp_path / "results", INJECTION).exists()
    assert _experiment(path).injection_protocol is None


def test_constant_injection_needs_a_start_before_the_last_image(
    tmp_path: Path,
) -> None:
    date = FIRST_IMAGE + timedelta(days=1)
    path = _config(
        tmp_path,
        'injection_mode = "constant"\nexperiment_start = "date"\n'
        f'experiment_start_date = "{date}"',
    )
    with pytest.raises(ValueError, match="last image is before the start"):
        setup_imaging_protocol(path)
    assert not experiment_json(tmp_path / "results").exists()


def _relative_imaging(tmp_path: Path) -> None:
    """Imaging protocol of the user in time since the start: the images at 0 and 10
    minutes."""
    (tmp_path / "imaging_images.csv").write_text(
        "path,time_min\nimg_0001.JPG,0\nimg_0002.JPG,10\n"
    )


def test_constant_injection_to_the_last_image_in_time_since_the_start(
    tmp_path: Path,
) -> None:
    path = _config(
        tmp_path,
        'injection_mode = "constant"\nexperiment_start = "date"\n'
        f'experiment_start_date = "{FIRST_IMAGE}"',
        imaging_mode="Load from CSV",
    )
    _relative_imaging(tmp_path)
    setup_imaging_protocol(path)
    stored = _stored_injection(tmp_path)
    assert stored["start_s"].tolist() == [0.0]
    assert stored["end_s"].tolist() == [600.0]


def test_injection_from_csv_is_stored(tmp_path: Path) -> None:
    """The analyses read the stored copy of the user's file, in its format."""
    path = _config(tmp_path, _injection(tmp_path, [INJECTION_START]))
    setup_imaging_protocol(path)
    user_file = tmp_path / "injection.csv"
    assert protocol_csv(tmp_path / "results", INJECTION).read_text() == (
        user_file.read_text()
    )
    user_file.unlink()
    assert _experiment(path).injection_protocol.df["start_s"].tolist() == [1800.0]


def test_injection_from_an_excel_sheet_is_stored_as_csv(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Storing the start stores the sheet (the protocol setup generates CSV only),
    with no warning that the sheet is not used."""
    path = _config(tmp_path, "")
    setup_imaging_protocol(path)
    _injection(tmp_path, [INJECTION_START])
    user_file = tmp_path / "injection.xlsx"
    pd.read_csv(tmp_path / "injection.csv", parse_dates=["start", "end"]).to_excel(
        user_file, sheet_name="injection", index=False
    )
    keys = (
        'injection_mode = "Load from CSV"\n'
        f'injection = ["{user_file.as_posix()}", "injection"]\n'
    )
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "[protocols]\n", "[protocols]\n" + keys
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        setup_experiment_start(path)

    assert caplog.records == []
    assert pd.to_datetime(_stored_injection(tmp_path)["start"]).tolist() == [
        INJECTION_START
    ]
    user_file.unlink()
    assert _experiment(path).injection_protocol.df["start_s"].tolist() == [1800.0]


def test_start_needs_injections(tmp_path: Path) -> None:
    # Without a file, mode 'Load from CSV' writes an empty template to fill in
    injection = tmp_path / "injection.csv"
    path = _config(
        tmp_path,
        'experiment_start = "injection start"\ninjection_mode = "Load from CSV"\n'
        f'injection = "{injection.as_posix()}"',
    )
    with pytest.raises(ValueError, match="has no injections"):
        setup_imaging_protocol(path)
    assert injection.exists()
    assert not experiment_json(tmp_path / "results").exists()


def test_injection_start_needs_an_injection_protocol(tmp_path: Path) -> None:
    path = _config(tmp_path, 'experiment_start = "injection start"')
    with pytest.raises(ValueError, match="no injection protocol.*'none'"):
        setup_imaging_protocol(path)
    assert not experiment_json(tmp_path / "results").exists()


def test_defaults_are_no_injection_and_the_baseline(tmp_path: Path) -> None:
    """By default, an experiment has no injection, and time zero is the baseline."""
    path = _config(tmp_path, "")
    setup_imaging_protocol(path)
    assert _stored_start(tmp_path) == {
        "start": FIRST_IMAGE.isoformat(),
        "defined_by": "baseline",
    }
    assert not protocol_csv(tmp_path / "results", INJECTION).exists()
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


def _add_keys(path: Path, keys: str) -> None:
    """Add keys to [protocols] of the config."""
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "[protocols]\n", "[protocols]\n" + keys + "\n"
        ),
        encoding="utf-8",
    )


def _start_warnings(caplog: pytest.LogCaptureFixture, path: Path) -> list[str]:
    """Warnings of the experiment while it loads."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="darsia.experiment.experiment"):
        _experiment(path)
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "darsia.experiment.experiment"
    ]


def test_stored_start_that_follows_the_config_gives_no_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _config(tmp_path, "")
    setup_imaging_protocol(path)
    assert _start_warnings(caplog, path) == []


LATER = FIRST_IMAGE + timedelta(hours=1)
"""Another start of the experiment."""


@pytest.mark.parametrize(
    "keys, by_config",
    [
        # Another rule with the same start
        ('experiment_start = "first image"', f"{FIRST_IMAGE} (first image)"),
        (
            f'experiment_start = "date"\nexperiment_start_date = "{LATER}"',
            f"{LATER} (date)",
        ),
    ],
)
def test_changed_rule_or_input_warns_at_load(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, keys: str, by_config: str
) -> None:
    """The warning names both starts and the fix; the stored start stays in use."""
    path = _config(tmp_path, "")
    setup_imaging_protocol(path)
    _add_keys(path, keys)

    (warning,) = _start_warnings(caplog, path)
    assert f"stored start of the experiment, {FIRST_IMAGE} (baseline), differs" in (
        warning
    )
    assert f"by the config, {by_config}" in warning
    assert "--experiment-start" in warning
    assert _experiment(path).experiment_start == FIRST_IMAGE


def test_results_folder_of_another_baseline_warns_at_load(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """As for a results folder copied from another experiment."""
    path = _config(tmp_path, "")
    setup_imaging_protocol(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace("img_0001.JPG", "img_0002.JPG"),
        encoding="utf-8",
    )
    (warning,) = _start_warnings(caplog, path)
    assert f"by the config, {FIRST_IMAGE + timedelta(minutes=1)} (baseline)" in (
        warning
    )


def test_start_that_cannot_be_checked_warns_at_load(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Without the user's injection file, the stored copy still loads."""
    path = _config(
        tmp_path,
        'experiment_start = "injection start"\n'
        + _injection(tmp_path, [INJECTION_START]),
    )
    setup_imaging_protocol(path)
    (tmp_path / "injection.csv").unlink()

    (warning,) = _start_warnings(caplog, path)
    assert "could not be checked against the config" in warning
    assert "does not exist" in warning
    assert _experiment(path).experiment_start == INJECTION_START


def test_start_is_the_first_image_of_all_folders(tmp_path: Path) -> None:
    later = FIRST_IMAGE + timedelta(days=1)
    path = _config(
        tmp_path,
        'experiment_start = "first image"',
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
        'experiment_start = "baseline"',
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
        'experiment_start = "image"\nexperiment_start_image = "img_0002.JPG"',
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
        f'experiment_start = "date"\nexperiment_start_date = {value}',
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
def test_rule_without_a_start_is_refused(tmp_path: Path, keys: str, match: str) -> None:
    path = _config(tmp_path, keys)
    with pytest.raises(ValueError, match=match):
        setup_imaging_protocol(path)
    assert not experiment_json(tmp_path / "results").exists()


@pytest.mark.parametrize(
    "rule",
    [
        'experiment_start = "baseline"',
        'experiment_start = "first image"',
        'experiment_start = "image"\nexperiment_start_image = "img_0002.JPG"',
    ],
)
def test_rules_that_read_dates_of_images_need_dated_imaging_protocols(
    tmp_path: Path, rule: str
) -> None:
    """Times since the start count from the start they would define: circular. The
    message names the rules that work."""
    path = _config(tmp_path, rule, imaging_mode="Load from CSV")
    _relative_imaging(tmp_path)
    with pytest.raises(
        ValueError, match="cannot define the start.*'date', or 'injection start'"
    ):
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
    path = _config(tmp_path, 'experiment_start = "first image"')
    with pytest.raises(FileNotFoundError, match="--protocol"):
        setup_experiment_start(path)


def test_sidebar_shows_the_stored_start(tmp_path: Path) -> None:
    path = _config(tmp_path, _injection(tmp_path, [INJECTION_START]))
    assert not has_workflow_output("preprocessing", path, ["experiment_start"])
    setup_imaging_protocol(path)
    assert has_workflow_output("preprocessing", path, ["experiment_start"])


DATED_START = f'experiment_start = "date"\nexperiment_start_date = "{FIRST_IMAGE}"\n'
"""[protocols] keys of a start of the experiment at the date of the first image."""


def _uniform(tmp_path: Path, first: dict[str, str], step: dict[str, str]) -> str:
    """[protocols] tables of the mode 'Uniform time steps': the time of the first
    image and the time step of the folders of `_config` by name, as TOML values
    (quoted text, or a number or a date without quotes); a folder without a value has
    no entry. They go after the plain keys of [protocols]."""

    def table(key: str, values: dict[str, str]) -> str:
        rows = "".join(
            f'"{(tmp_path / name).as_posix()}" = {value}\n'
            for name, value in values.items()
        )
        return f"[protocols.{key}]\n{rows}"

    return table("imaging_first_image_time", first) + table("imaging_time_step", step)


@pytest.mark.parametrize(
    "first, step, times",
    [
        ("0", "600", [0.0, 600.0]),
        ('"-00:10"', '"00:00:30"', [-600.0, -570.0]),
        ('"01:00"', '"00:10"', [3600.0, 4200.0]),
    ],
)
def test_uniform_time_steps_in_time_since_the_start(
    tmp_path: Path, first: str, step: str, times: list[float]
) -> None:
    """Numbers without quotes, or S, HH:MM and HH:MM:SS as text; the dates of the
    files are not read."""
    path = _config(
        tmp_path,
        DATED_START + _uniform(tmp_path, {"images": first}, {"images": step}),
        imaging_mode="Uniform time steps",
    )
    setup_imaging_protocol(path)
    protocol = pd.read_csv(tmp_path / "imaging_images.csv")
    assert protocol.columns.tolist() == ["path", "time_s"]
    assert protocol["path"].tolist() == ["img_0001.JPG", "img_0002.JPG"]
    assert protocol["time_s"].tolist() == times


def test_uniform_time_steps_folder_by_folder(tmp_path: Path) -> None:
    """Each folder has its own time of the first image and time step: no date that
    all folders share."""
    path = _config(
        tmp_path,
        DATED_START
        + _uniform(tmp_path, {"a": "0", "b": '"02:00"'}, {"a": '"00:10"', "b": "60"}),
        folders={"a": FIRST_IMAGE, "b": FIRST_IMAGE},
        imaging_mode="Uniform time steps",
    )
    setup_imaging_protocol(path)
    for name, times in [("a", [0.0, 600.0]), ("b", [7200.0, 7260.0])]:
        protocol = pd.read_csv(tmp_path / f"imaging_{name}.csv")
        assert protocol["time_s"].tolist() == times
    experiment = _experiment(path)
    assert experiment.get_time(tmp_path / "a" / "img_0002.JPG") == 600.0
    assert experiment.get_time(tmp_path / "b" / "img_0002.JPG") == 7260.0


@pytest.mark.parametrize("first", ['"2026-02-01 08:30:00"', "2026-02-01 08:30:00"])
def test_uniform_time_steps_from_a_date(tmp_path: Path, first: str) -> None:
    """Quoted, or a TOML date without quotes. The default rule 'baseline' reads the
    date of the baseline, the first image, from the protocol."""
    path = _config(
        tmp_path,
        _uniform(tmp_path, {"images": first}, {"images": '"00:01"'}),
        imaging_mode="Uniform time steps",
    )
    setup_imaging_protocol(path)
    protocol = pd.read_csv(tmp_path / "imaging_images.csv")
    assert protocol.columns.tolist() == ["path", "datetime"]
    assert protocol["datetime"].tolist() == [
        "2026-02-01 08:30:00",
        "2026-02-01 08:31:00",
    ]
    assert _stored_start(tmp_path) == {
        "start": "2026-02-01T08:30:00",
        "defined_by": "baseline",
    }


@pytest.mark.parametrize(
    "first, step, match",
    [
        (
            {},
            {"images": "600"},
            r"imaging_first_image_time\] has no entry for the folder .*images",
        ),
        (
            {"images": "0"},
            {},
            r"imaging_time_step\] has no entry for the folder .*images",
        ),
        (
            {"images": "0"},
            {"images": '"0"'},
            r"imaging_time_step\] of the folder .*images: '0' is not a time step",
        ),
        (
            {"images": "0"},
            {"images": '"1:2:3:4"'},
            r"imaging_time_step\] of the folder .*images: '1:2:3:4' is not a time",
        ),
        (
            {"images": '"tomorrow"'},
            {"images": "600"},
            r"imaging_first_image_time\] of the folder .*images: 'tomorrow' is "
            "neither",
        ),
        (
            {"images": '"2026-02-01T08:30:00+01:00"'},
            {"images": "600"},
            r"imaging_first_image_time\] of the folder .*images: .* has a time zone",
        ),
    ],
)
def test_uniform_time_steps_need_a_time_and_a_step_per_folder(
    tmp_path: Path, first: dict[str, str], step: dict[str, str], match: str
) -> None:
    path = _config(
        tmp_path,
        DATED_START + _uniform(tmp_path, first, step),
        imaging_mode="Uniform time steps",
    )
    with pytest.raises(ValueError, match=match):
        setup_imaging_protocol(path)
    assert not experiment_json(tmp_path / "results").exists()


def test_uniform_time_steps_since_the_start_need_a_dated_start(
    tmp_path: Path,
) -> None:
    """Times since the start count from the start they would define: circular, with
    the default rule 'baseline'."""
    path = _config(
        tmp_path,
        _uniform(tmp_path, {"images": '"0"'}, {"images": "600"}),
        imaging_mode="Uniform time steps",
    )
    with pytest.raises(ValueError, match="cannot define the start"):
        setup_imaging_protocol(path)
    assert not experiment_json(tmp_path / "results").exists()
