"""The ``time_map`` settings widget: a per-folder table of times, saved as text.

Exercises ``FileDialogHelper.create_path_map_input`` (reached through the real
``create_setting_edit`` dispatch) and the path-map pass inside
``_sync_settings_inputs_to_config_dict``.
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication, QFormLayout, QWidget

from darsia.gui.ui.settings import SettingsFactory


@pytest.fixture
def qapp():
    """Provide a (headless, via conftest) QApplication for widget construction."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _MockMainWindow:
    def __init__(self, config_dict):
        self.config_dict = config_dict
        self.settings_inputs = {}
        self.settings_factory = None

    def print_log(self, *_args, **_kwargs):
        pass


def test_time_map_widget_saves_times_as_text(qapp):
    """One row per folder of the Data tab, prefilled with the saved value; the
    values are saved as typed, a time such as 00:10 included."""
    config_dict = {
        "data": {"folders": ["/data/a", "/data/b"]},
        "protocols": {"imaging_time_step": {"/data/a": "00:10"}},
    }
    main_window = _MockMainWindow(config_dict)
    factory = SettingsFactory(main_window)
    # The saved values and the folders are read through the main window's factory
    main_window.settings_factory = factory
    setting = {
        "key": "protocols.imaging_time_step",
        "name": "Time step",
        "type": "time_map",
        "key_source": "data.folders",
        "placeholder": "S, HH:MM or HH:MM:SS, e.g. 600 or 00:10",
    }
    parent = QWidget()
    form = QFormLayout(parent)
    _, result = factory.create_setting_edit(setting, form_context={"form": form})
    qapp.processEvents()  # the deferred pre-fill of the second row

    (key_a, value_a), (key_b, value_b) = result["rows"]
    assert [key_a.text(), key_b.text()] == ["/data/a", "/data/b"]
    assert value_a.text() == "00:10"
    assert value_b.text() == ""
    assert value_b.placeholderText() == "S, HH:MM or HH:MM:SS, e.g. 600 or 00:10"
    assert value_b.validator() is None

    value_b.setText("600")
    main_window.settings_inputs = {
        setting["key"]: factory._wrap_multi_row_result(result)
    }
    factory._sync_settings_inputs_to_config_dict()
    assert config_dict["protocols"]["imaging_time_step"] == {
        "/data/a": "00:10",
        "/data/b": "600",
    }
