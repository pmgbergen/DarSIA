"""Test the ordered list widget (create_dataclass_list_input) with the restoration steps.

The steps are an array of tables (``[[restoration.steps]]``): entries without names,
in a given order, each with a method and the options of that method.
"""

import copy
from dataclasses import dataclass, field
from typing import Literal

import pytest
from PySide6.QtWidgets import QApplication, QComboBox, QFormLayout, QLineEdit, QWidget

from darsia.gui.ui.schema.dataclass_introspection import get_section_fields
from darsia.gui.ui.settings import SettingsFactory, unwrap_composite_widget
from darsia.presets.workflows.config.restoration import (
    MedianConfig,
    RestorationConfig,
    TVDConfig,
    VolumeAveragingConfig,
)


@pytest.fixture
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class MockMainWindow:
    def __init__(self, config_dict):
        self.config_dict = config_dict
        self.settings_inputs = {}

    def print_log(self, message):
        pass


def _steps_setting() -> dict:
    (section,) = get_section_fields("restoration")
    (steps,) = [f for f in section["fields"] if f["key"] == "restoration.steps"]
    return steps


def _build(config_dict):
    window = MockMainWindow(copy.deepcopy(config_dict))
    factory = SettingsFactory(window)
    parent = QWidget()
    form = QFormLayout(parent)
    setting = _steps_setting()
    _, result = factory.create_dataclass_list_input(
        setting, setting["entry_dataclass"], form_context={"form": form}
    )
    window.settings_inputs[setting["key"]] = factory._wrap_multi_row_result(result)
    return factory, window, result, parent


def _saved(factory, window) -> dict:
    factory._sync_settings_inputs_to_config_dict()
    return window.config_dict["restoration"]


def _control(entry, key):
    return unwrap_composite_widget(entry["group"]["sub_inputs"][key])


def _group_control(entry, group, key):
    """The control of a field of an option group (groups that share a table share
    their keys, so `_control` finds the field of one group only)."""
    return unwrap_composite_widget(
        entry["group"]["sub_inputs"][group]["sub_inputs"][key]
    )


CONFIG = {
    "restoration": {
        "steps": [
            {"method": "resize", "options": {"mode": "scale", "scale": 0.2}},
            {"method": "denoising", "options": {"denoiser": "tvd", "weight": 0.3}},
        ],
    }
}
TVD_KEYS = {"method", "weight", "max_num_iter", "eps", "omega", "regularization"}
"""The options of the TVD denoiser shown in the GUI (`kwargs` is hidden)."""


def test_schema_of_the_steps_is_an_ordered_list():
    setting = _steps_setting()
    assert setting["type"] == "dataclass_list"
    assert setting["entry_dataclass"].__name__ == "RestorationStepConfig"


def test_steps_are_shown_in_their_order(qapp):
    _, _, result, parent = _build(CONFIG)

    entries = result["entries"]
    assert [entry["widget"].title() for entry in entries] == ["Step 1", "Step 2"]
    methods = [_control(entry, "entry.method").currentText() for entry in entries]
    assert methods == ["resize", "denoising"]
    scale = _control(entries[0], "entry.options.scale")
    assert isinstance(scale, QLineEdit) and scale.text() == "0.2"
    # Only the options of the selected method are shown, and of the selected denoiser
    parent.show()
    groups = entries[0]["group"]["sub_inputs"]
    assert groups["entry.resize_options"]["widget"].isVisible()
    assert not groups["entry.denoising_options"]["widget"].isVisible()
    groups = entries[1]["group"]["sub_inputs"]
    assert groups["entry.options.tvd"]["widget"].isVisible()
    assert not groups["entry.options.volume_average"]["widget"].isVisible()


def test_saved_steps_load_with_the_options_of_their_method(qapp):
    factory, window, _, _ = _build(CONFIG)

    restoration = _saved(factory, window)

    steps = restoration["steps"]
    assert [step["method"] for step in steps] == ["resize", "denoising"]
    assert steps[0]["options"]["scale"] == 0.2
    assert "rev_size" not in steps[0]["options"]  # hidden groups are left out
    # Only the keys of the chosen denoiser
    assert set(steps[1]["options"]) == {"denoiser", *TVD_KEYS}
    assert steps[1]["options"]["weight"] == 0.3
    config = RestorationConfig().load(restoration)
    assert [step.method for step in config.steps] == ["resize", "denoising"]
    assert config.steps[0].resize_options.scale == 0.2
    assert config.steps[1].denoising_options.tvd.weight == 0.3
    assert config.steps[1].denoising_options.tvd.kwargs == {}


def test_moving_a_step_changes_the_saved_order(qapp):
    factory, window, result, _ = _build(CONFIG)

    result["entries"][1]["up"].click()

    assert [entry["widget"].title() for entry in result["entries"]] == [
        "Step 1",
        "Step 2",
    ]
    steps = _saved(factory, window)["steps"]
    assert [step["method"] for step in steps] == ["denoising", "resize"]


def test_unchecked_step_keeps_its_values(qapp):
    factory, window, result, _ = _build(CONFIG)

    result["entries"][0]["checkbox"].setChecked(False)

    step = _saved(factory, window)["steps"][0]
    assert step["active"] is False
    assert step["method"] == "resize"
    assert step["options"]["scale"] == 0.2


def test_added_and_removed_steps(qapp):
    factory, window, result, _ = _build(CONFIG)

    assert result["add_button"].text() == "Add step"
    result["add_button"].click()
    result["entries"][0]["remove"].click()

    steps = _saved(factory, window)["steps"]
    assert [step["method"] for step in steps] == ["denoising", "denoising"]
    # The added step: the default denoiser, the volume average
    assert steps[1]["options"]["denoiser"] == "volume_average"


def test_single_method_form_is_shown_as_one_step_and_saved_as_steps(qapp):
    factory, window, result, _ = _build(
        {
            "restoration": {
                "method": "denoising",
                "options": {"denoiser": "tvd", "weight": 0.05},
            }
        }
    )

    assert len(result["entries"]) == 1
    method = _control(result["entries"][0], "entry.method")
    assert isinstance(method, QComboBox) and method.currentText() == "denoising"
    restoration = _saved(factory, window)
    assert "method" not in restoration and "options" not in restoration
    assert restoration["steps"][0]["options"]["weight"] == 0.05


def test_options_of_the_same_name_are_saved_from_the_shown_method(qapp):
    """The volume average and TVD both have `weight`, the volume average and
    inpainting both have `rev_size` (one widget per key in the step); each step saves
    the widgets of its own method and denoiser, and only those."""
    factory, window, _, _ = _build(
        {
            "restoration": {
                "steps": [
                    {
                        "method": "denoising",
                        "options": {"rev_size": 0.01, "weight": "none"},
                    },
                    {
                        "method": "denoising",
                        "options": {"denoiser": "tvd", "weight": 0.3},
                    },
                    {
                        "method": "inpainting",
                        "options": {"fill": "volume_average", "rev_size": 0.002},
                    },
                ]
            }
        }
    )

    steps = _saved(factory, window)["steps"]

    assert steps[0]["options"] == {
        "denoiser": "volume_average",
        "rev_size": 0.01,
        "weight": "none",
    }
    assert set(steps[1]["options"]) == {"denoiser", *TVD_KEYS}
    assert steps[1]["options"]["weight"] == 0.3
    assert steps[2]["options"]["fill"] == "volume_average"
    assert steps[2]["options"]["rev_size"] == 0.002
    assert "weight" not in steps[2]["options"] and "denoiser" not in steps[2]["options"]


def test_a_switched_denoiser_or_method_starts_from_its_defaults(qapp):
    """The stored options belong to the stored denoiser and method: a denoiser or
    method chosen in the GUI shows its defaults, not the values of the same name."""
    factory, window, result, _ = _build(
        {
            "restoration": {
                "steps": [
                    {"method": "denoising", "options": {"weight": "none"}},
                    {"method": "denoising", "options": {"weight": "boolean_porosity"}},
                    {
                        "method": "denoising",
                        "options": {"denoiser": "tvd", "weight": 0.3},
                    },
                    {"method": "inpainting", "options": {"rev_size": 0.002}},
                ]
            }
        }
    )
    entries = result["entries"]
    for entry in entries[:2]:
        _control(entry, "entry.options.denoiser").setCurrentText("tvd")
    _control(entries[2], "entry.options.denoiser").setCurrentText("volume_average")
    _control(entries[3], "entry.method").setCurrentText("denoising")

    steps = _saved(factory, window)["steps"]

    assert steps[0]["options"]["weight"] == TVDConfig().weight
    assert steps[1]["options"]["weight"] == TVDConfig().weight
    assert steps[2]["options"]["weight"] == VolumeAveragingConfig().weight
    assert steps[3]["options"] == {
        "denoiser": "volume_average",
        "rev_size": VolumeAveragingConfig().rev_size,
        "weight": VolumeAveragingConfig().weight,
    }


def test_values_typed_in_a_session_survive_flipping_the_denoiser(qapp):
    factory, window, result, _ = _build(
        {"restoration": {"steps": [{"method": "denoising"}]}}
    )
    (entry,) = result["entries"]
    denoiser = _control(entry, "entry.options.denoiser")
    average = _group_control(
        entry, "entry.options.volume_average", "entry.options.weight"
    )
    tvd = _group_control(entry, "entry.options.tvd", "entry.options.weight")

    average.setCurrentText("image_porosity")
    denoiser.setCurrentText("tvd")
    tvd.setText("0.5")
    denoiser.setCurrentText("volume_average")

    assert average.currentText() == "image_porosity" and tvd.text() == "0.5"
    assert _saved(factory, window)["steps"][0]["options"]["weight"] == "image_porosity"


def test_a_median_step_saves_its_own_options(qapp):
    """The median shares `weight` and `rev_size` with the volume average and has no
    other option."""
    factory, window, result, _ = _build(
        {
            "restoration": {
                "steps": [
                    {
                        "method": "denoising",
                        "options": {"denoiser": "median", "weight": "none"},
                    }
                ]
            }
        }
    )
    (entry,) = result["entries"]
    median = entry["group"]["sub_inputs"]["entry.options.median"]["sub_inputs"]
    assert set(median) == {"entry.options.rev_size", "entry.options.weight"}

    options = _saved(factory, window)["steps"][0]["options"]

    assert options["denoiser"] == "median" and options["weight"] == "none"
    assert set(options) <= {"denoiser", "rev_size", "weight"}


def test_a_denoiser_switched_to_the_median_starts_from_its_defaults(qapp):
    factory, window, result, _ = _build(
        {
            "restoration": {
                "steps": [
                    {
                        "method": "denoising",
                        "options": {"weight": "none", "rev_size": 0.01},
                    }
                ]
            }
        }
    )
    (entry,) = result["entries"]
    _control(entry, "entry.options.denoiser").setCurrentText("median")

    options = _saved(factory, window)["steps"][0]["options"]

    defaults = MedianConfig()
    assert options["denoiser"] == "median"
    assert options.get("weight", defaults.weight) == defaults.weight
    assert options.get("rev_size", defaults.rev_size) == defaults.rev_size


def test_an_inpainting_median_fill_shows_and_saves_its_rev_size(qapp):
    """`rev_size` belongs to the fills `volume_average` and `median`, not `harmonic`."""
    factory, window, result, parent = _build(
        {
            "restoration": {
                "steps": [
                    {
                        "method": "inpainting",
                        "options": {"fill": "median", "rev_size": 0.002},
                    }
                ]
            }
        }
    )
    (entry,) = result["entries"]
    parent.show()
    rev_size = _group_control(
        entry, "entry.inpainting_options", "entry.options.rev_size"
    )
    fill = _control(entry, "entry.options.fill")
    assert rev_size.isVisible() and rev_size.text() == "0.002"
    fill.setCurrentText("harmonic")
    assert not rev_size.isVisible()
    fill.setCurrentText("median")

    options = _saved(factory, window)["steps"][0]["options"]

    assert options["fill"] == "median" and options["rev_size"] == 0.002


def test_a_dropdown_of_an_int_field_is_saved_as_a_number(qapp):
    """E.g. the rig dimension: the TOML gets 3, not "3"."""
    (dim,) = [f for f in get_section_fields("rig") if f["key"] == "rig.dim"]
    window = MockMainWindow({"rig": {"dim": 2}})
    factory = SettingsFactory(window)
    _, widget = factory.create_dropdown_input(dim)
    window.settings_inputs[dim["key"]] = widget
    unwrap_composite_widget(widget).setCurrentText("3")

    factory._sync_settings_inputs_to_config_dict()

    assert window.config_dict["rig"]["dim"] == 3


def test_single_method_form_without_method_has_no_steps(qapp):
    factory, window, result, _ = _build({"restoration": {"method": "none"}})

    assert result["entries"] == []
    restoration = _saved(factory, window)
    assert restoration["steps"] == [] and "method" not in restoration


# Option groups in their parent's table: a selector picks one of two groups whose
# fields share the parent's table and the name `weight`.


@dataclass
class _Average:
    size: float = field(default=1.0, metadata={"name": "Size"})
    weight: Literal["none", "pores"] = field(
        default="pores", metadata={"name": "Weight", "options": ["none", "pores"]}
    )


@dataclass
class _Smooth:
    weight: float = field(default=0.1, metadata={"name": "Weight"})
    iterations: int = field(default=10, metadata={"name": "Iterations"})


@dataclass
class _Options:
    kind: Literal["average", "smooth"] = field(
        default="average", metadata={"name": "Kind", "options": ["average", "smooth"]}
    )
    average: _Average | None = field(
        default=None,
        metadata={
            "name": "Average",
            "in_parent_table": True,
            "depends_on": {"field": "kind", "value": "average"},
        },
    )
    smooth: _Smooth | None = field(
        default=None,
        metadata={
            "name": "Smooth",
            "in_parent_table": True,
            "depends_on": {"field": "kind", "value": "smooth"},
        },
    )


@dataclass
class _Step:
    method: Literal["plain", "denoise"] = field(
        default="denoise", metadata={"name": "Method", "options": ["plain", "denoise"]}
    )
    options: _Options | None = field(
        default=None,
        metadata={
            "name": "Options",
            "depends_on": {"field": "method", "value": "denoise"},
        },
    )


TOY = {
    "toy": {
        "steps": [
            {
                "method": "denoise",
                "options": {"kind": "average", "size": 2.0, "weight": "none"},
            },
            {
                "method": "denoise",
                "options": {"kind": "smooth", "weight": 0.3, "iterations": 5},
            },
        ]
    }
}


def _build_toy(config_dict):
    window = MockMainWindow(copy.deepcopy(config_dict))
    factory = SettingsFactory(window)
    parent = QWidget()
    form = QFormLayout(parent)
    setting = {"key": "toy.steps", "name": "Steps", "entry_title": "Step"}
    _, result = factory.create_dataclass_list_input(
        setting, _Step, form_context={"form": form}
    )
    window.settings_inputs[setting["key"]] = factory._wrap_multi_row_result(result)
    return factory, window, result, parent


def test_groups_in_the_parent_table_store_their_fields_there(qapp):
    _, _, result, _ = _build_toy(TOY)

    keys = set(result["entries"][0]["group"]["sub_inputs"])

    assert {"entry.options.size", "entry.options.weight"} <= keys
    assert "entry.options.iterations" in keys
    assert not any(key.startswith("entry.options.average.") for key in keys)
    assert _control(result["entries"][0], "entry.options.size").text() == "2.0"
    assert _control(result["entries"][1], "entry.options.iterations").text() == "5"


def test_the_selector_shows_the_group_in_the_parent_table(qapp):
    _, _, result, parent = _build_toy(TOY)
    parent.show()
    groups = result["entries"][0]["group"]["sub_inputs"]
    average = groups["entry.options.average"]["widget"]
    smooth = groups["entry.options.smooth"]["widget"]
    assert average.isVisible() and not smooth.isVisible()

    _control(result["entries"][0], "entry.options.kind").setCurrentText("smooth")

    assert smooth.isVisible() and not average.isVisible()


def test_only_the_shown_group_in_the_parent_table_is_saved(qapp):
    """The groups are nested in the shown options group: the hidden one is left out,
    and the shared `weight` comes from the shown one."""
    factory, window, _, _ = _build_toy(TOY)

    factory._sync_settings_inputs_to_config_dict()

    steps = window.config_dict["toy"]["steps"]
    assert steps[0]["options"] == {"kind": "average", "size": 2.0, "weight": "none"}
    assert steps[1]["options"] == {"kind": "smooth", "weight": 0.3, "iterations": 5}


def test_a_hidden_group_of_the_parent_table_starts_from_its_defaults(qapp):
    """The stored `weight` belongs to the shown group; the hidden group shows its own
    default, and a switch saves it."""
    factory, window, result, _ = _build_toy(TOY)
    average, smooth = result["entries"]
    assert (
        _group_control(average, "entry.options.smooth", "entry.options.weight").text()
        == "0.1"
    )

    _control(average, "entry.options.kind").setCurrentText("smooth")
    _control(smooth, "entry.options.kind").setCurrentText("average")
    factory._sync_settings_inputs_to_config_dict()

    steps = window.config_dict["toy"]["steps"]
    assert steps[0]["options"] == {"kind": "smooth", "weight": 0.1, "iterations": 10}
    assert steps[1]["options"] == {"kind": "average", "size": 1.0, "weight": "pores"}
