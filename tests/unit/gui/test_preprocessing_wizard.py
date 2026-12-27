"""The start of the experiment in the GUI: its step in the preprocessing wizard, the
choice at Finish, and the Preprocessing sidebar item."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QLabel

from darsia.gui.ui.preprocessing import PreprocessingTab
from darsia.gui.ui.preprocessing_wizard import (
    STEPS,
    PreprocessingWizardDialog,
    _protocol_fields,
)
from darsia.gui.ui.schema.section_registry import (
    filter_visible_sections,
    get_required_sections,
)
from darsia.presets.workflows.config.protocols import ExperimentStartConfig
from darsia.presets.workflows.results_folder import experiment_json

STEP_IDS = [step[0] for step in STEPS]

START_KEYS = {
    "protocols.experiment_start",
    "protocols.experiment_start_image",
    "protocols.experiment_start_date",
}
"""The settings of the start of the experiment in [protocols]."""


@pytest.fixture
def main_window(qtbot, tmp_path: Path):
    """Main window with a config file and a results folder in `tmp_path`."""
    from darsia.gui.ui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    config_file = tmp_path / "config.toml"
    config_file.write_text("", encoding="utf-8")
    window.config_file = str(config_file)
    window.config_dict = {"data": {"results": (tmp_path / "results").as_posix()}}
    return window


@pytest.fixture
def wizard(main_window, monkeypatch):
    """Wizard whose Finish runs nothing: it records the command line instead."""
    dialog = PreprocessingWizardDialog(main_window)
    dialog.argv = None
    monkeypatch.setattr(main_window.settings_factory, "save_settings", lambda: None)
    monkeypatch.setattr(dialog, "_collect_conflicts", lambda *args: [])
    monkeypatch.setattr(
        dialog, "_run_subprocess", lambda argv, *args: setattr(dialog, "argv", argv)
    )
    return dialog


def _labels(dialog: PreprocessingWizardDialog) -> list[str]:
    return [label.text() for label in dialog.findChildren(QLabel)]


def test_start_step_comes_before_the_protocols() -> None:
    index = STEP_IDS.index("experiment_start")
    assert STEP_IDS[index + 1 : index + 4] == [
        "imaging",
        "injection",
        "pressure_temperature",
    ]


def test_start_step_shows_the_rule_and_the_stored_start(
    wizard, main_window, tmp_path: Path
) -> None:
    keys = {setting["key"] for setting in _protocol_fields(ExperimentStartConfig)}
    assert keys == START_KEYS

    wizard._goto(STEP_IDS.index("experiment_start"))
    assert keys <= set(main_window.settings_inputs)
    assert any(text.startswith("No start stored yet") for text in _labels(wizard))

    stored = experiment_json(tmp_path / "results")
    stored.parent.mkdir(parents=True)
    stored.write_text(
        json.dumps({"start": "2026-01-01T12:30:00", "defined_by": "first image"}),
        encoding="utf-8",
    )
    # The page is built again on every visit
    wizard._goto(STEP_IDS.index("injection"))
    wizard._goto(STEP_IDS.index("experiment_start"))
    assert "Stored start: 2026-01-01 12:30:00 (first image)" in _labels(wizard)


def test_finish_runs_the_protocol_setup_which_stores_the_start(wizard) -> None:
    wizard._goto(len(STEPS) - 1)
    assert wizard._run_protocols_checkbox.isChecked()
    assert not wizard._run_start_checkbox.isEnabled()

    wizard._finish()
    assert "--protocol" in wizard.argv
    assert "--experiment-start" not in wizard.argv


def test_finish_stores_the_start_again_without_the_protocol_setup(wizard) -> None:
    wizard._goto(len(STEPS) - 1)
    wizard._run_protocols_checkbox.setChecked(False)
    assert wizard._run_start_checkbox.isEnabled()

    wizard._finish()
    assert "--experiment-start" in wizard.argv
    assert "--protocol" not in wizard.argv


def test_preprocessing_item_stores_the_start_again(tmp_path: Path) -> None:
    main_window = MagicMock()
    main_window.config_path_label.text.return_value = str(tmp_path / "config.toml")
    main_window.selected_checkbox_id = "experiment_start"
    main_window.settings_factory.get_value.return_value = False
    tab = PreprocessingTab(main_window)

    (_group, items), *_ = tab.sidebar_items()
    assert [item[1] for item in items] == ["protocols", "experiment_start", "crop"]
    assert get_required_sections("preprocessing", "experiment_start") == (
        "data",
        "protocols",
    )

    with patch("darsia.gui.ui.preprocessing.resolve_protocol_conflicts") as conflicts:
        tab.run_preprocessing()
    # Nothing is overwritten, so nothing is asked
    conflicts.assert_not_called()
    argv = main_window.process_runner.start_workflow_process.call_args.args[0]
    assert "--experiment-start" in argv
    assert "--protocol" not in argv


def test_preprocessing_item_shows_only_the_start(main_window) -> None:
    main_window.config_dict["protocols"] = {"experiment_start": "first image"}
    settings = main_window.settings_factory.get_relevant_settings(
        "preprocessing", ["experiment_start"]
    )
    # Neither [data] nor the protocols themselves, besides the options of the tab
    assert set(settings) == {"protocols", "options"}
    assert {setting["key"] for setting in settings["protocols"]} == START_KEYS


def test_preprocessing_item_shows_empty_sections_in_full() -> None:
    sections = filter_visible_sections(
        "preprocessing", "experiment_start", ("data", "protocols"), {}
    )
    assert sections == ("protocols", "data")
