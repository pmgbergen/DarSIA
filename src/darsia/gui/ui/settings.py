"""Settings and input widget factory for DarSIA GUI."""

import ast
from dataclasses import fields as dataclass_fields

from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from darsia.gui.ui.schema.dataclass_introspection import _build_fields
from darsia.presets.workflows.config.format_registry import _format_entry_to_dict

from .color_picker import ColorSwatchButton
from .file_dialog import NO_FILE_CHOSEN, FileDialogHelper, make_remove_button
from .help import build_help_column
from .schema.dataclass_introspection import (
    ALL_SECTIONS,
    SECTION_LOADABLE,
    get_section_fields,
)
from .schema.section_registry import filter_visible_sections, get_required_sections
from .widgets import CmapComboBox, DiscreteSlider, NoScrollComboBox


def unwrap_composite_widget(value):
    """Extract the real editable control from a composite field wrapper.

    Composite field widgets built by create_simple_input(), create_bool_input(),
    create_dropdown_input(), and create_file_chooser() are QWidget wrappers that
    store their real control via setProperty("value_widget", ...). If value isn't
    such a wrapper, it is returned unchanged.
    """
    if type(value) is QWidget:
        unwrapped = value.property("value_widget")
        if unwrapped is not None:
            return unwrapped
    return value


def _parse_list_text(text, list_type=None):
    """Parse user-friendly list text (space/comma-separated or bracket syntax)
    into a Python list.

    Accepts multiple input formats:
    - Python literal: [1, 2, 3] or (1, 2, 3) or 1, 2, 3
    - Space-separated: 1 2 3
    - Comma-separated: 1, 2, 3
    - Mixed: 1, 2 3 (commas take precedence)

    Parameters
    ----------
    text : str
        User-entered text (e.g., "0.1, 0.2" or "0.1 0.2" or "[0.1, 0.2]").
    list_type : str, optional
        Element type for coercion ("int", "float", "string", "file").
        If None, no coercion is applied.

    Returns
    -------
        A Python list of parsed and (optionally) coerced values.

    Raises
    ------
    ValueError
        If parsing fails or coercion is impossible.
    SyntaxError
        If literal_eval encounters invalid syntax.
    """
    text = text.strip()
    if not text:
        return []

    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            result = list(parsed)
        else:
            result = [parsed]
    except (ValueError, SyntaxError):
        if "," in text:
            parts = text.split(",")
        else:
            parts = text.split()

        result = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            try:
                result.append(ast.literal_eval(part))
            except (ValueError, SyntaxError):
                result.append(part)

    if list_type:
        coerced = []
        for item in result:
            if list_type in ("int", "float"):
                coerced.append(float(item) if list_type == "float" else int(item))
            elif list_type in ("string", "file"):
                coerced.append(str(item))
            else:
                coerced.append(item)
        result = coerced

    return result


def _format_list_text(value):
    """Format a list as bracket-free, comma-separated text for canonical display.

    Parameters
    ----------
    value : list or tuple
        A list or tuple to format.

    Returns
    -------
        A string like "0.1, 0.2, 0.3" (no brackets).
    """
    if not value:
        return ""
    return ", ".join(str(v) for v in value)


TIME_HINT = "Use HH:MM:SS, HH:MM, DD:HH:MM:SS or hours, e.g. 00:30:00 or 0.5"
"""Accepted time formats in words (GUI tooltip)."""


def _set_field_error(edit, message=None):
    """Mark an input red with the message as tooltip, or clear the mark (None)."""
    edit.setStyleSheet("border: 1px solid #d32f2f;" if message else "")
    edit.setToolTip(message or "")


def _wire_field_constraints(entries):
    """Mark number fields red that break their `range` or `less_than` metadata.

    `range: (low, high)` bounds one value (inclusive); `less_than: {"field": other,
    "gap": g}` requires value <= other - g, with `other` a field of the same form, and
    marks both fields. One checker per form rechecks all constraints whenever an
    involved field changes, so the marks of different constraints do not overwrite each
    other. Feedback only: saving is not blocked (the config loaders check too).

    Parameters
    ----------
    entries : dict[str, tuple[QWidget, dict]]
        Per unqualified field key of one form: the field widget (with the property
        "value_widget" holding its QLineEdit) and its setting dict.

    """
    constrained = {
        key: setting
        for key, (_, setting) in entries.items()
        if setting.get("range") or setting.get("less_than")
    }
    involved = set(constrained) | {
        s["less_than"]["field"] for s in constrained.values() if s.get("less_than")
    }
    edits = {}
    for key in involved:
        widget = entries.get(key, (None, None))[0]
        edit = widget.property("value_widget") if isinstance(widget, QWidget) else None
        if isinstance(edit, QLineEdit):
            edits[key] = edit
    if not edits:
        return
    names = {key: entries[key][1].get("name") or key for key in edits}

    def check(*_):
        values, messages = {}, {key: [] for key in edits}
        for key, edit in edits.items():
            text = edit.text().strip()
            try:
                values[key] = float(text) if text else None
            except ValueError:
                values[key] = None
                messages[key].append("Not a number.")
        for key, setting in constrained.items():
            value = values.get(key)
            if value is None:
                continue
            bounds = setting.get("range")
            if bounds and not bounds[0] <= value <= bounds[1]:
                messages[key].append(
                    f"{names[key]} must be between {bounds[0]:g} and {bounds[1]:g}."
                )
            order = setting.get("less_than")
            other = order["field"] if order else None
            if other in edits and values.get(other) is not None:
                gap = order.get("gap", 0)
                if value > values[other] - gap:
                    limit = f"{names[other]} - {gap:g}" if gap else names[other]
                    message = f"{names[key]} must be at most {limit}."
                    messages[key].append(message)
                    messages[other].append(message)
        for key, edit in edits.items():
            _set_field_error(edit, " ".join(messages[key]) or None)

    for edit in edits.values():
        edit.textChanged.connect(check)
    check()


def _check_cmap_text(combo, text):
    """Mark a colormap combo red unless empty, offered, or a matplotlib colormap."""
    import matplotlib

    text = text.strip()
    valid = (
        not text
        or text in combo.options
        or (
            text.startswith("matplotlib.")
            and text.split(".", 1)[1] in matplotlib.colormaps
        )
    )
    _set_field_error(
        combo,
        (
            None
            if valid
            else (
                "Unknown colormap. Use matplotlib.<name> or a calibrated "
                "color_path.<id>[.<label>]."
            )
        ),
    )


LABEL_PATH_ICON_SIZE = QSize(160, 14)
"""Size of the color path band next to each label (reference label dropdown)."""


def _combo_value(combo):
    """The value of a dropdown: its text, a number for a dropdown of an int field
    (tagged ``darsia_is_int`` when built), so the TOML gets ``bits = 8``, not ``"8"``.
    """
    text = combo.currentText()
    if combo.property("darsia_is_int"):
        try:
            return int(text)
        except ValueError:
            pass
    return text


def _check_label_text(combo, text):
    """Mark a label combo red unless empty or an integer that is a calibrated label.

    Before the color path calibration (no options), any integer is accepted.
    """
    text = text.strip()
    if not text:
        message = None
    elif not text.lstrip("-").isdigit():
        message = "Not a label. Enter an integer label."
    elif combo.options and text not in combo.options:
        message = (
            "Not a calibrated label of this color path. Choose one of "
            + ", ".join(combo.options)
            + "."
        )
    else:
        message = None
    _set_field_error(combo, message)


def _depends_on_selects(required_value, current_text) -> bool:
    """Whether a driver's current text selects a field of a value-based `depends_on`
    (the required value, or one of a list of values)."""
    if isinstance(required_value, (list, set, tuple)):
        return current_text in required_value
    return current_text == required_value


def _field_keys(setting) -> list[str]:
    """Storage keys of the fields of a group setting, those of nested groups included."""
    keys = []
    for field_setting in setting.get("fields", []):
        if field_setting.get("type") == "group":
            keys += _field_keys(field_setting)
        else:
            keys.append(field_setting["key"])
    return keys


def _without_values(config: dict, keys: list[str]) -> dict:
    """A copy of a config without the values at the given dotted keys.

    Only the dicts along the keys are copied; the config itself is not changed.
    """
    result = dict(config)
    for key in keys:
        *path, leaf = key.split(".")
        current = result
        for part in path:
            if not isinstance(current.get(part), dict):
                break
            current[part] = dict(current[part])
            current = current[part]
        else:
            current.pop(leaf, None)
    return result


class SettingsFactory:
    """Factory for creating settings input widgets and managing settings."""

    # Multi-row widget types that need special handling (auto-grouped into their own
    # box). Exception: a "key_list" field with max_rows == 1 has nothing to add/remove,
    # so every call site below explicitly excludes that case and renders it as a plain
    # labeled row instead (see the "is_compact_key_list" checks).
    MULTI_ROW_TYPES = {
        "multi_file",
        "multi_folder",
        "path_map",
        "number_map",
        "int_rows",
        "dataclass_group_map",
        "dataclass_list",
        "key_list",
    }

    @staticmethod
    def _wrap_multi_row_result(field_or_result):
        """Wrap a multi-row result dict with type tag for save-time identification.

        Multi-row create_setting_edit calls return dicts with a "widget" (header) and
        "rows" (list of QComboBox/QLineEdit/etc). This helper preserves the type tag
        so _sync_settings_inputs_to_config_dict can identify which kind of multi-row
        field it is and serialize it correctly. Fixes bug where nested multi-row fields
        (inside Optional[dataclass] groups) were stored as untagged bare lists and
        silently dropped on save.

        Parameters
        ----------
        field_or_result : dict
            Result from create_setting_edit for a MULTI_ROW_TYPES field,
            containing "widget" and "rows" plus a type tag.

        Returns
        -------
        dict
            Tagged result dict ready for settings_inputs, or bare "rows" list
            if no type tag is recognized.
        """
        if "path_map" in field_or_result:
            return {
                "path_map": True,
                "rows": field_or_result["rows"],
            }
        elif "number_map" in field_or_result:
            return {
                "number_map": True,
                "rows": field_or_result["rows"],
            }
        elif "int_rows" in field_or_result:
            result_dict = {
                "int_rows": True,
                "rows": field_or_result["rows"],
            }
            if field_or_result.get("pair"):
                result_dict["pair"] = True
            if "flatten_in_section" in field_or_result:
                result_dict["flatten_in_section"] = field_or_result[
                    "flatten_in_section"
                ]
                result_dict["section"] = field_or_result.get("section")
            return result_dict
        elif "dataclass_group_map" in field_or_result:
            entry = {
                "dataclass_group_map": True,
                "entries": field_or_result["entries"],
            }
            if "array_key" in field_or_result:
                entry["array_key"] = field_or_result["array_key"]
            return entry
        elif "dataclass_list" in field_or_result:
            return {
                k: v
                for k, v in field_or_result.items()
                if k not in ("widget", "add_button")
            }
        elif "key_list" in field_or_result:
            result_dict = {
                "key_list": True,
                "rows": field_or_result["rows"],
            }
            if "max_rows" in field_or_result:
                result_dict["max_rows"] = field_or_result["max_rows"]
            for extra in ("source_type_map", "initial_keys", "prefill_state"):
                if extra in field_or_result:
                    result_dict[extra] = field_or_result[extra]
            return result_dict
        else:
            return field_or_result["rows"]

    @staticmethod
    def _extract_key_list_rows(rows):
        """Extract deduplicated, stripped text values from a list of QComboBox rows.

        Shared by the ``key_list`` widget at both the top-level save pass and
        inside dataclass_group_map entries.
        """
        result = []
        seen = set()
        for combo in rows:
            text = combo.currentText().strip()
            if text and text not in seen:
                result.append(text)
                seen.add(text)
        return result

    @classmethod
    def _key_list_value(cls, info):
        """Selected names of a ``key_list`` widget.

        Multi-row key lists fill their rows one event-loop tick after rendering; until
        then the stored selection is returned, so an immediate sync (e.g. two saves in
        a row) cannot erase it.
        """
        state = info.get("prefill_state")
        if state is not None and not state["done"]:
            return list(info.get("initial_keys", []))
        return cls._extract_key_list_rows(info.get("rows", []))

    def __init__(self, main_window):
        self.main_window = main_window
        self.file_dialog = FileDialogHelper(main_window)

    def get_value(self, dictionary, key_path):
        """Get a value from nested dict using dot notation (e.g., 'a.b.c')"""
        keys = key_path.split(".")
        value = dictionary
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return None
        return value

    def set_value(self, dictionary, key_path, value):
        """Set a value in nested dict using dot notation, creating keys as needed"""
        keys = key_path.split(".")
        current = dictionary
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        current[keys[-1]] = value

    def get_relevant_settings(self, action, checked_ids):
        """Get the relevant settings grouped by section.

        Parameters
        ----------
        action : str
            The workflow action (setup, calibration, analysis, etc.)
        checked_ids : list
            List of checked checkbox IDs

        Returns
        -------
        dict[str, list[dict]]
            Dictionary mapping section name to list of setting dictionaries.
            Preserves section order from get_required_sections().
        """
        settings_by_section = {}
        seen_sections = set()

        for checked_id in checked_ids:
            # Get the required sections for this checkbox
            try:
                sections = get_required_sections(action, checked_id)
            except ValueError as e:
                self.main_window.print_log(
                    f"Error resolving sections for {action}.{checked_id}: {e}"
                )
                continue

            if sections is None:
                self.main_window.print_log(
                    f"No settings mapping found for {action}.{checked_id}"
                )
                continue

            # Apply tab customization filter (force-show unsatisfied sections)
            config_dict = self.main_window.config_dict
            sections = filter_visible_sections(
                action, checked_id, sections, config_dict
            )

            # For each required section, get its fields (avoiding duplicates)
            for section in sections:
                if section in seen_sections:
                    continue
                seen_sections.add(section)

                # Check if this is a dotted section (e.g., "calibration.color")
                # Try to resolve as a top-level section first, then as a base.group pair
                section_fields = get_section_fields(section)

                if section_fields is None and "." in section:
                    # Split and try resolving as base_section with only_group filter
                    base_section, group = section.split(".", 1)
                    section_fields = get_section_fields(base_section, only_group=group)
                    # Store under base_section so it renders as one "Calibration" tab,
                    # not multiple per group (since in normal GUI use, only one of
                    # "calibration.color" or "calibration.mass" is active at a time)
                    if section_fields is not None:
                        section = base_section

                if section_fields is None:
                    self.main_window.print_log(
                        f"No dataclass found for section '{section}'"
                    )
                    continue

                settings_by_section[section] = section_fields

        # Append the activity-specific options group if the action is an activity
        ACTIVITY_OPTIONS_GROUPS = {
            "setup",
            "preprocessing",
            "calibration",
            "analysis",
            "helper",
        }
        if action in ACTIVITY_OPTIONS_GROUPS:
            options_fields = get_section_fields("options", only_group=action)
            if options_fields is not None:
                settings_by_section["options"] = options_fields

        return settings_by_section

    def get_all_settings(self):
        """Get all fixed-schema sections for full-config view.

        Returns
        -------
        dict[str, list[dict]]
            Dictionary mapping each section name to its field list,
            in the canonical order defined by ALL_SECTIONS.
        """
        settings_by_section = {}

        for section in ALL_SECTIONS:
            section_fields = get_section_fields(section)
            if section_fields is None:
                self.main_window.print_log(
                    f"No dataclass found for section '{section}'"
                )
                continue

            settings_by_section[section] = section_fields

        return settings_by_section

    def _get_or_create_group_form(self, group_forms, parent_form, key, title):
        """Get or create a group QGroupBox with its own QFormLayout.

        key may be a str (top-level group name or standalone multi-row name) or a tuple
        (nested multi-row box, keyed by (outer_group_name, own_name) to avoid colliding
        with top-level keys).
        """
        if key not in group_forms:
            box = QGroupBox(title)
            form = QFormLayout(box)
            group_forms[key] = form
            parent_form.addRow(
                box
            )  # Spanning row in whichever form this box belongs to
        return group_forms[key]

    def build_tab_form(self, tab_form, settings_list, form_context=None):
        """Build rows in a QFormLayout, handling grouping via group_name metadata.

        Multi-row types (multi_file/multi_folder/path_map) are automatically grouped in
        their own titled QGroupBox using the field's display name, ensuring both the header
        and data rows render inside the same box.

        When a multi-row field carries an explicit group_name (e.g., "Input"), the behavior
        is nested: the outer "Input" group box is created (or reused) at the top level,
        and the multi-row field's own "Folders" box is created as a spanning row INSIDE
        the "Input" box's form (not as a sibling at the top level). This creates a
        visual hierarchy: Input > Folders + Format + Baseline.

        Parameters
        ----------
        tab_form : QFormLayout
            The target form layout to populate
        settings_list : list[dict]
            List of setting dicts from get_section_fields or similar
        form_context : dict, optional
            Context dict passed to create_setting_edit
                (contains "form" for multi_file/path_map)
        """
        group_forms = {}  # key (str | tuple) -> QFormLayout, first-occurrence cache
        field_row_map = {}  # key -> (row_index, field_or_result, setting, target_form)

        for setting in settings_list:
            setting_type = setting["type"]
            explicit_group = setting.get("group_name")
            # A fixed single-selection key_list has nothing to add/remove, so render
            # it as a plain labeled row like any scalar field instead of its own box.
            is_compact_key_list = (
                setting_type == "key_list" and setting.get("max_rows") == 1
            )

            if setting_type in self.MULTI_ROW_TYPES and not is_compact_key_list:
                own_name = setting.get("name", setting["key"].rsplit(".", 1)[-1])
                auto_grouped = True
                if explicit_group:
                    # Multi-row field with explicit group: create nested structure
                    # Outer explicit-group box at top level (shared with scalar siblings)
                    outer_form = self._get_or_create_group_form(
                        group_forms, tab_form, explicit_group, explicit_group
                    )
                    # Inner box for this multi-row field, NESTED inside the outer box's form
                    target_form = self._get_or_create_group_form(
                        group_forms, outer_form, (explicit_group, own_name), own_name
                    )
                else:
                    # No explicit group: standalone top-level box
                    target_form = self._get_or_create_group_form(
                        group_forms, tab_form, own_name, own_name
                    )
            else:
                group_name = explicit_group
                auto_grouped = False
                target_form = (
                    self._get_or_create_group_form(
                        group_forms, tab_form, group_name, group_name
                    )
                    if group_name
                    else tab_form
                )

            # Resolve form_context against the actual destination form (KEY FIX)
            local_form_context = {"form": target_form}
            label_text, field_or_result = self.create_setting_edit(
                setting, local_form_context
            )

            # Handle type:"group" (Optional[dataclass]) fields — label_text is None,
            # field_or_result is dict with "widget"
            if (
                label_text is None
                and isinstance(field_or_result, dict)
                and "widget" in field_or_result
            ):
                # This is a group_box result dict
                group_widget = field_or_result.get("widget")
                if group_widget:
                    target_form.addRow(group_widget)  # Spanning row
                row_index = target_form.rowCount() - 1
                self.main_window.settings_inputs[setting["key"]] = field_or_result
                for sub_key, sub_widget in field_or_result.get(
                    "sub_inputs", {}
                ).items():
                    self.main_window.settings_inputs[sub_key] = sub_widget
                # Track this group for depends_on wiring
                unqualified_key = setting["key"].rsplit(".", 1)[-1]
                field_row_map[unqualified_key] = (
                    row_index,
                    field_or_result,
                    setting,
                    target_form,
                )
            elif is_compact_key_list and isinstance(field_or_result, dict):
                # Compact (max_rows=1) key_list field: no box wrapper, rendered as a
                # normal labeled row, but still save-tagged like other multi-row
                # results (it carries "rows"/"key_list" for _sync_settings_inputs...).
                target_form.addRow(label_text, field_or_result["widget"])
                wrapped = self._wrap_multi_row_result(field_or_result)
                self.main_window.settings_inputs[setting["key"]] = wrapped
                unqualified_key = setting["key"].rsplit(".", 1)[-1]
                row_index = target_form.rowCount() - 1
                field_row_map[unqualified_key] = (
                    row_index,
                    field_or_result,
                    setting,
                    target_form,
                )
            # Handle grouped scalar fields and auto-grouped multi-row fields
            elif (
                auto_grouped
                and isinstance(field_or_result, dict)
                and "widget" in field_or_result
            ):
                # Multi-row field (form_context mode): form gets the header widget as the
                # spanning row; settings_inputs gets the row-tracking payload save_settings
                # expects.
                target_form.addRow("", field_or_result["widget"])
                wrapped = self._wrap_multi_row_result(field_or_result)
                self.main_window.settings_inputs[setting["key"]] = wrapped
                # Track for depends_on wiring — lets other fields use this as a driver
                # (store raw field_or_result to keep source_type_map/rows)
                unqualified_key = setting["key"].rsplit(".", 1)[-1]
                row_index = target_form.rowCount() - 1
                field_row_map[unqualified_key] = (
                    row_index,
                    field_or_result,
                    setting,
                    target_form,
                )
            elif auto_grouped and isinstance(field_or_result, dict):
                # Multi-row field that created its own result dict
                # (backward compat, non-form_context)
                # Skip adding to form
                self.main_window.settings_inputs[setting["key"]] = field_or_result
            elif auto_grouped or explicit_group:
                # Blank the label for auto-grouped multi-row fields
                # (box title already shows name)
                row_label = "" if auto_grouped else label_text
                target_form.addRow(row_label, field_or_result)
                self.main_window.settings_inputs[setting["key"]] = field_or_result
                # Track this scalar row for depends_on wiring (see below)
                unqualified_key = setting["key"].rsplit(".", 1)[-1]
                row_index = target_form.rowCount() - 1
                field_row_map[unqualified_key] = (
                    row_index,
                    field_or_result,
                    setting,
                    target_form,
                )
            # Handle ungrouped scalar fields
            elif isinstance(field_or_result, dict):
                # This is a result dict from multi_file/path_map in fallback mode
                # (backward compat)
                # Skip adding to form; the field already created its own layout
                self.main_window.settings_inputs[setting["key"]] = field_or_result
            else:
                target_form.addRow(label_text, field_or_result)
                self.main_window.settings_inputs[setting["key"]] = field_or_result
                # Track this scalar row for depends_on wiring (see below)
                unqualified_key = setting["key"].rsplit(".", 1)[-1]
                row_index = target_form.rowCount() - 1
                field_row_map[unqualified_key] = (
                    row_index,
                    field_or_result,
                    setting,
                    target_form,
                )

        # Wire up depends_on visibility for top-level fields: either a whole nested
        # group/multi-row widget (e.g., restoration method -> inpainting_options
        # / denoising_options), or a single plain-scalar form row (e.g., protocols
        # start_reference -> start_reference_fixed).
        for unqualified_key, (
            row_index,
            field_or_result,
            setting,
            target_form,
        ) in field_row_map.items():
            depends_on = setting.get("depends_on")
            if depends_on is None:
                continue

            driver_field_key = depends_on.get("field")
            driver_value = depends_on.get("value")
            driver_type = depends_on.get("type")

            # Handle both value-based and type-based dependencies
            if driver_field_key is None or (
                driver_value is None and driver_type is None
            ):
                continue

            # Find the driver field's widget — can be scalar or multi-row
            section = setting["key"].rsplit(".", 1)[0]
            driver_full_key = f"{section}.{driver_field_key}"

            # Look up the driver widget in settings_inputs (top-level field_row_map not
            # available here, so use settings_inputs directly for both scalar and multi-row)
            if driver_full_key not in self.main_window.settings_inputs:
                continue

            driver_field_or_result = self.main_window.settings_inputs[driver_full_key]

            # Extract the driver control and type_map, handling both scalar and
            # multi-row drivers
            if isinstance(driver_field_or_result, dict) and driver_field_or_result.get(
                "key_list"
            ):
                # Multi-row key-list selector
                rows = driver_field_or_result.get("rows", [])
                driver_control = rows[0] if rows else None
                type_map = driver_field_or_result.get("source_type_map", {})
            else:
                # Scalar field: unwrap to get the real control
                driver_control = unwrap_composite_widget(driver_field_or_result)
                type_map = {}

            if not isinstance(driver_control, (QComboBox, QCheckBox)):
                continue

            # Whole-widget target (nested group/multi-row) vs. a single scalar row
            is_group_target = (
                isinstance(field_or_result, dict) and "widget" in field_or_result
            )
            group_widget = field_or_result.get("widget") if is_group_target else None
            if is_group_target and group_widget is None:
                continue

            # Create visibility handler supporting both value-based and type-based
            # checks, and both whole-widget and single-row targets
            def make_visibility_handler(
                required_val, required_type, type_map, group_widget, row_idx, form
            ):
                def handler(current_value):
                    if required_type is not None:
                        # Type-based check: look up the type of the selected embedding
                        selected_type = type_map.get(current_value)
                        is_visible = selected_type == required_type
                    else:
                        # Value-based check (original behavior)
                        is_visible = (
                            current_value in required_val
                            if isinstance(required_val, (list, set, tuple))
                            else current_value == required_val
                        )
                    if group_widget is not None:
                        group_widget.setVisible(is_visible)
                    else:
                        form.setRowVisible(row_idx, is_visible)

                return handler

            handler = make_visibility_handler(
                driver_value,
                driver_type,
                type_map,
                group_widget,
                row_index,
                target_form,
            )
            if isinstance(driver_control, QComboBox):
                driver_control.currentTextChanged.connect(handler)
                handler(driver_control.currentText())
            elif isinstance(driver_control, QCheckBox):
                driver_control.toggled.connect(handler)
                handler(driver_control.isChecked())

        # Red marks for number fields breaking their range / less_than metadata
        _wire_field_constraints(
            {
                key: (widget, setting)
                for key, (_, widget, setting, _) in field_row_map.items()
            }
        )

    def wrap_setting_with_help(self, setting_container, setting_dict):
        """Wrap a setting container with a dedicated help button column."""
        wrapper = QWidget()
        wrapper_layout = QHBoxLayout(wrapper)
        wrapper_layout.setContentsMargins(0, 0, 0, 0)
        wrapper_layout.setSpacing(8)

        # Left: setting container with stretch
        wrapper_layout.addWidget(setting_container, stretch=1)

        # Right: fixed-width column for help button (or empty space)
        right_column = build_help_column(setting_dict)
        wrapper_layout.addWidget(right_column)

        return wrapper

    def create_setting_edit(self, setting_dict, form_context=None):
        """Create a new setting edit based on the setting type and options.

        Parameters
        ----------
        setting_dict : dict
            Setting configuration dictionary
        form_context : dict, optional
            Context dict with "form" (QFormLayout) for dynamic row insertion
                (multi_file/path_map).

        Returns
        -------
        tuple
            (label_text, field_widget) for scalar types,
            (None, result_dict) for type:'group' (result_dict carries widget and metadata),
            (label_text, edit_widget_or_dict) for file types.
        """
        setting_type = setting_dict["type"]
        options = setting_dict.get("options")
        free_value_types = ("int", "float", "string", "list")

        # If field has (static or computed) options, use dropdown regardless of type
        has_options = options or setting_dict.get("options_provider")
        if has_options and setting_type in free_value_types:
            return self.create_dropdown_input(setting_dict)
        # Otherwise, dispatch based on type
        elif setting_type == "discrete_slider":
            return self.create_discrete_slider_input(setting_dict)
        elif setting_type == "time":
            return self.create_time_input(setting_dict)
        elif setting_type in free_value_types:
            return self.create_simple_input(setting_dict)
        elif setting_type == "bool":
            return self.create_bool_input(setting_dict)
        elif setting_type == "group":
            return self.create_group_input(setting_dict)
        elif setting_type == "fixed_list" and setting_dict.get("list_type") == "string":
            return self.create_fixed_list_string_input(setting_dict)
        elif setting_type == "file":
            display_name = setting_dict.get("name", setting_dict["key"])
            return self.file_dialog.create_file_chooser(
                display_name, None, False, setting_dict
            )
        elif setting_type == "folder":
            display_name = setting_dict.get("name", setting_dict["key"])
            return self.file_dialog.create_file_chooser(
                display_name, None, True, setting_dict
            )
        elif setting_type == "multi_file":
            return self.file_dialog.create_multi_file_input(
                setting_dict, form_context=form_context
            )
        elif setting_type == "multi_folder":
            return self.file_dialog.create_multi_file_input(
                setting_dict, is_directory=True, form_context=form_context
            )
        elif setting_type == "path_map":
            value_is_directory = setting_dict.get("value_is_directory", False)
            key_source = setting_dict.get("key_source")
            return self.file_dialog.create_path_map_input(
                setting_dict,
                value_is_directory=value_is_directory,
                key_source=key_source,
                form_context=form_context,
            )
        elif setting_type == "number_map":
            return self.file_dialog.create_path_map_input(
                setting_dict,
                key_source=setting_dict.get("key_source"),
                form_context=form_context,
                value_is_number=True,
            )
        elif setting_type == "int_rows":
            return self.create_int_rows_input(setting_dict, form_context=form_context)
        elif setting_type == "dataclass_group_map":
            entry_dataclass = setting_dict.get("entry_dataclass")
            assert entry_dataclass is not None
            return self.create_dataclass_group_map_input(
                setting_dict,
                entry_dataclass=entry_dataclass,
                form_context=form_context,
            )
        elif setting_type == "dataclass_list":
            entry_dataclass = setting_dict.get("entry_dataclass")
            assert entry_dataclass is not None
            return self.create_dataclass_list_input(
                setting_dict,
                entry_dataclass=entry_dataclass,
                form_context=form_context,
            )
        elif setting_type == "key_list":
            return self.create_key_list_input(setting_dict, form_context=form_context)
        else:
            self.main_window.print_log(
                f"Setting type {setting_type} not supported yet, using simple input"
            )
            return self.create_simple_input(setting_dict)

    def create_dataclass_group_map_input(
        self, setting_dict, entry_dataclass, form_context=None
    ):
        r"""Create a dict[str, entry_dataclass] editor with one QGroupBox per entry.

        Each entry is rendered as a checkable QGroupBox containing a QFormLayout with
        labeled sub-fields (generated via create_setting_edit per field).

        Parameters
        ----------
        setting_dict : dict
            Setting configuration dictionary with "key", "name", "help", "widget".
        entry_dataclass : type
            The dataclass type for each dict value (e.g., ImageExportFormat).
        form_context : dict, optional
            Context dict with "form" (QFormLayout) for row insertion.

        Returns
        -------
        tuple
            (display_name, enriched_dict) where enriched_dict has "widget" (header widget
            for insertion into parent form), "dataclass_group_map": True (marker), and
            "entries" (list of dicts, one per entry, with "name", "widget", "fields").
        """
        try:
            key = setting_dict["key"]
            display_name = setting_dict.get("name", key)
        except Exception as e:
            self.main_window.print_log(f"Error extracting setting dict keys: {e}")
            result = {"dataclass_group_map": True, "entries": []}
            return setting_dict.get("name", "Unknown"), result

        # Read existing entries from config_dict
        # For array-of-tables TOML (marked by metadata), read from config_dict[array_key]
        # For nested table-style (default), use the dotted key path
        try:
            array_key = setting_dict.get("array_key")
            if array_key:
                entry_list = self.main_window.config_dict.get(array_key, [])
                value = {
                    entry.get("name", ""): entry
                    for entry in entry_list
                    if entry.get("name")
                }
            else:
                value = self.get_value(self.main_window.config_dict, key)
                if value is None:
                    value = {}
                elif isinstance(value, list):
                    # Convert array-of-tables list to dict keyed by "name"
                    value = {
                        entry.get("name", ""): entry
                        for entry in value
                        if entry.get("name")
                    }

            entries_data = []  # List of {name, widget, fields, field_widgets}
            entry_schema_list = _build_fields(
                entry_dataclass, "entry"
            )  # Build schema for entry
        except Exception as e:
            self.main_window.print_log(
                f"Error building schema for {entry_dataclass.__name__}: {e}"
            )
            import traceback

            self.main_window.print_log(traceback.format_exc())
            result = {"dataclass_group_map": True, "entries": []}
            return display_name, result

        try:
            add_button = QPushButton("Add Entry")
        except Exception as e:
            self.main_window.print_log(f"Error creating add button: {e}")
            result = {"dataclass_group_map": True, "entries": []}
            return display_name, result

        if form_context:
            try:
                form = form_context["form"]

                # Build header widget (load button added later after entries_data exists)
                header_widget = QWidget()
                header_layout = QHBoxLayout(header_widget)
                header_layout.setContentsMargins(0, 0, 0, 0)
                header_layout.setSpacing(4)
                header_layout.addWidget(add_button, stretch=1)
                header_layout.addWidget(build_help_column(setting_dict))
                # NOTE: build_tab_form:~457 also addRow()s this widget for
                # MULTI_ROW_TYPES fields, so the header ends up added twice (a
                # harmless empty phantom row precedes it). Kept because this
                # method's nested prefill runs synchronously and needs the header
                # already positioned; deferring it (as create_key_list_input does)
                # would be the clean fix.
                form.addRow("", header_widget)
            except Exception as e:
                self.main_window.print_log(f"Error building header widget: {e}")
                import traceback

                self.main_window.print_log(traceback.format_exc())
                result = {"dataclass_group_map": True, "entries": []}
                return display_name, result

            def add_entry(entry_name="", entry_data=None):
                """Add one entry group box with labeled sub-fields."""
                if entry_data is None:
                    entry_data = {}

                # Create group box for this entry
                entry_name_display = entry_name or "(new entry)"
                group_box = QGroupBox(entry_name_display)
                if setting_dict.get("checkable", False):
                    group_box.setCheckable(True)
                    group_box.setChecked(True)
                group_layout = QFormLayout(group_box)
                group_layout.setContentsMargins(8, 10, 8, 8)

                # Editable entry-name field (the dict key)
                name_edit = QLineEdit()
                name_edit.setPlaceholderText("Entry name (dict key)")
                if entry_name:
                    name_edit.setText(str(entry_name))
                group_layout.addRow("Name:", name_edit)

                # Wire name changes to update group box title
                def update_group_title(text):
                    group_box.setTitle(text or "(new entry)")

                name_edit.textChanged.connect(update_group_title)

                # Optional name rule of the registry (e.g. color embeddings): mark an
                # invalid name red while typing, with the rule as tooltip.
                name_pattern = setting_dict.get("name_pattern")
                if name_pattern:
                    import re

                    name_regex = re.compile(name_pattern)
                    name_hint = setting_dict.get("name_hint") or (
                        f"Name must match {name_pattern}"
                    )

                    def check_name(text):
                        text = text.strip()
                        invalid = text and not name_regex.match(text)
                        _set_field_error(
                            name_edit,
                            f"Invalid name. {name_hint}." if invalid else None,
                        )

                    name_edit.textChanged.connect(check_name)
                    check_name(name_edit.text())

                # Build one widget per schema field using create_setting_edit
                field_widgets = {}  # name -> composite widget dict
                field_row_map = {}
                # name -> (row_index, composite_widget, field_dict, target_form)
                group_forms = {}  # group_name -> QFormLayout, scoped to this entry

                for field_schema in entry_schema_list:
                    field_name = field_schema["key"].split(".", 1)[
                        -1
                    ]  # Unqualified name

                    if field_name == "name":
                        continue

                    # Handle multi-row key-list fields — need form_context to render
                    # the header/add-row UI
                    if field_schema.get("type") == "key_list":
                        # A fixed single-selection key_list has nothing to add/remove,
                        # so render it as a plain labeled row like any scalar field
                        # instead of its own box.
                        is_compact_key_list = field_schema.get("max_rows") == 1
                        if is_compact_key_list:
                            target_form = group_layout
                        else:
                            own_name = field_schema.get("name", field_name)
                            target_form = self._get_or_create_group_form(
                                group_forms, group_layout, own_name, own_name
                            )
                            # _get_or_create_group_form adds this box as a single
                            # spanning row in group_layout (not target_form) — capture
                            # that row index now, since depends_on visibility toggling
                            # below always acts on group_layout, not the box's own
                            # inner form.
                            own_box_row_index = group_layout.rowCount() - 1
                        # Temporarily inject entry value into config_dict so the widget's
                        # create_setting_edit can read it via get_value()
                        injected = (
                            field_name in entry_data
                            and entry_data[field_name] is not None
                        )
                        if injected:
                            self.set_value(
                                self.main_window.config_dict,
                                field_schema["key"],
                                entry_data[field_name],
                            )
                        try:
                            label_text, field_widget = self.create_setting_edit(
                                field_schema, {"form": target_form}
                            )
                        finally:
                            if injected:
                                self.main_window.config_dict.pop("entry", None)

                        if isinstance(field_widget, dict) and "widget" in field_widget:
                            row_label = label_text if is_compact_key_list else ""
                            target_form.addRow(row_label, field_widget["widget"])
                            field_widgets[field_name] = self._wrap_multi_row_result(
                                field_widget
                            )
                            if is_compact_key_list:
                                row_index = target_form.rowCount() - 1
                            else:
                                # Use this field's own spanning row in group_layout,
                                # not a row index inside its nested box form - the
                                # visibility handler below always calls
                                # group_layout.setRowVisible(...).
                                row_index = own_box_row_index
                                target_form = group_layout
                            field_row_map[field_name] = (
                                row_index,
                                field_widget,
                                field_schema,
                                target_form,
                            )
                        continue

                    # Use create_setting_edit for all other fields (returns composite
                    # wrapper or group result)
                    # Nested-group fields (e.g. Segmentation's "values"/
                    # "contour_smoother_selection") need the entry's real saved data
                    # injected first, same as the key_list branch above, so the group's
                    # self-toggle checkbox and its own sub-fields prefill correctly
                    # instead of always reading as unset/False.
                    injected_group = (
                        field_schema.get("type") == "group"
                        and field_name in entry_data
                        and entry_data[field_name] is not None
                    )
                    if injected_group:
                        self.set_value(
                            self.main_window.config_dict,
                            field_schema["key"],
                            entry_data[field_name],
                        )
                    # The reference label dropdown lists the labels of this entry's
                    # color path: pass it the (live) entry name
                    edit_schema = field_schema
                    if field_schema.get("options_provider") == "color_path_labels":
                        edit_schema = {
                            **field_schema,
                            "entry_name": lambda: name_edit.text().strip(),
                        }
                    try:
                        label_text, field_widget = self.create_setting_edit(edit_schema)
                    finally:
                        if injected_group:
                            self.main_window.config_dict.pop("entry", None)

                    # Handle nested groups: label_text is None, field_widget is dict with
                    # "widget"
                    if (
                        label_text is None
                        and isinstance(field_widget, dict)
                        and "widget" in field_widget
                    ):
                        # Nested group (dataclass field) — add as spanning row, not
                        # label+field
                        # Note: dataclass-typed fields cannot carry "group" metadata
                        # (guarded in dataclass_introspection.py:242-247), so target_form
                        # is always group_layout
                        nested_widget = field_widget.get("widget")
                        if nested_widget:
                            group_layout.addRow(nested_widget)
                        # Store the entire group result dict (contains sub_inputs,
                        # is_group_result)
                        field_widgets[field_name] = field_widget
                        row_index = group_layout.rowCount() - 1
                        field_row_map[field_name] = (
                            row_index,
                            field_widget,
                            field_schema,
                            group_layout,
                        )
                        # Skip scalar prefill and depends_on wiring for nested groups
                        continue

                    # Scalar field: resolve target form (group-aware)
                    group_name = field_schema.get("group_name")
                    target_form = (
                        self._get_or_create_group_form(
                            group_forms, group_layout, group_name, group_name
                        )
                        if group_name
                        else group_layout
                    )

                    # Add label+widget row to the resolved target form
                    target_form.addRow(label_text, field_widget)

                    # Override prefilled value from entry_data (not config_dict)
                    if field_name in entry_data and entry_data[field_name] is not None:
                        unwrapped = unwrap_composite_widget(field_widget)
                        if isinstance(unwrapped, QCheckBox):
                            unwrapped.setChecked(bool(entry_data[field_name]))
                        elif isinstance(unwrapped, QComboBox):
                            unwrapped.setCurrentText(str(entry_data[field_name]))
                        else:  # QLineEdit
                            # Use canonical format for list fields
                            if unwrapped.property("darsia_is_list"):
                                value_str = _format_list_text(entry_data[field_name])
                            else:
                                value_str = str(entry_data[field_name])
                            unwrapped.setText(value_str)

                    field_widgets[field_name] = field_widget
                    row_index = target_form.rowCount() - 1
                    field_row_map[field_name] = (
                        row_index,
                        field_widget,
                        field_schema,
                        target_form,
                    )

                # Wire up depends_on visibility (same pattern as create_group_input)
                # Note: only scalar fields support depends_on; skip group results
                for (
                    row_index,
                    field_widget,
                    field_schema,
                    field_target_form,
                ) in field_row_map.values():
                    depends_on = field_schema.get("depends_on")
                    if depends_on is None:
                        continue

                    # Skip group result dicts (only scalar fields support depends_on)
                    if isinstance(field_widget, dict) and field_widget.get(
                        "is_group_result"
                    ):
                        continue

                    driver_field_key = depends_on.get("field")
                    driver_value = depends_on.get("value")
                    if driver_field_key is None or driver_value is None:
                        continue

                    # Find the driver field's widget in this entry
                    if driver_field_key not in field_row_map:
                        continue
                    driver_row_index, driver_widget, driver_schema, _driver_form = (
                        field_row_map[driver_field_key]
                    )

                    # Unwrap composite widget to get the real control
                    unwrapped_driver = unwrap_composite_widget(driver_widget)

                    # Create visibility handler supporting both single and list values,
                    # for either a QComboBox (str) or QCheckBox (bool) driver
                    def make_visibility_handler(row_idx, required_val, form):
                        def handler(current_value):
                            is_visible = (
                                current_value in required_val
                                if isinstance(required_val, (list, set, tuple))
                                else current_value == required_val
                            )
                            form.setRowVisible(row_idx, is_visible)

                        return handler

                    handler = make_visibility_handler(
                        row_index, driver_value, field_target_form
                    )
                    if isinstance(unwrapped_driver, QComboBox):
                        unwrapped_driver.currentTextChanged.connect(handler)
                        handler(unwrapped_driver.currentText())
                    elif isinstance(unwrapped_driver, QCheckBox):
                        unwrapped_driver.toggled.connect(handler)
                        handler(unwrapped_driver.isChecked())
                    else:
                        continue

                # Remove button
                def remove():
                    row_idx, _ = form.getWidgetPosition(group_box)
                    form.removeRow(row_idx)
                    if entry in entries_data:
                        entries_data.remove(entry)
                    refresh_remove_buttons()

                remove_button = make_remove_button(remove)
                group_layout.addRow(remove_button)

                # Insert group box into parent form
                header_idx, _ = form.getWidgetPosition(header_widget)
                if entries_data:
                    last_idx, _ = form.getWidgetPosition(entries_data[-1]["widget"])
                    insert_idx = last_idx + 1
                else:
                    insert_idx = header_idx + 1

                form.insertRow(insert_idx, group_box)

                # Track this entry
                entry = {
                    "name": entry_name,
                    "widget": group_box,
                    "fields": field_widgets,
                    "field_schemas": {
                        fs["key"].split(".", 1)[-1]: fs for fs in entry_schema_list
                    },
                    "remove_button": remove_button,
                    "name_edit": name_edit,
                }
                entries_data.append(entry)
                refresh_remove_buttons()

            def refresh_remove_buttons():
                for entry in entries_data:
                    entry["remove_button"].setVisible(True)

            try:
                # Connect add button
                add_button.clicked.connect(lambda: add_entry())

                # Add load button if this dataclass_group_map is loadable (e.g., formats)
                loadable_type = setting_dict.get("loadable")
                if loadable_type:

                    def on_apply_list(name, entry_dict):
                        # For list-of-dataclass fields, check for duplicate then append
                        if any(e["name"] == name for e in entries_data):
                            self.main_window.print_log(
                                f"{loadable_type.capitalize()} '{name}' already exists, "
                                "skipped."
                            )
                            return
                        add_entry(name, entry_dict)

                    load_button = self._create_load_button(setting_dict, on_apply_list)
                    if load_button:
                        # Insert load button into header layout before help column
                        header_layout.insertWidget(1, load_button, stretch=0)

                # Prefill existing entries
                if value:
                    for entry_name, entry_data in value.items():
                        add_entry(
                            entry_name,
                            entry_data if isinstance(entry_data, dict) else {},
                        )
                elif setting_dict.get("auto_add_empty", False):
                    # Auto-create one empty entry if dict is empty (unless disabled via
                    # metadata)
                    add_entry()

                # Return enriched dict (thread array_key through for save-pass)
                result = {
                    "dataclass_group_map": True,
                    "widget": header_widget,
                    "entries": entries_data,
                }
                if array_key:
                    result["array_key"] = array_key
                return display_name, result
            except Exception as e:
                self.main_window.print_log(f"Error in add_entry logic: {e}")
                import traceback

                self.main_window.print_log(traceback.format_exc())
                fallback = {
                    "dataclass_group_map": True,
                    "widget": header_widget,
                    "entries": entries_data,
                }
                if array_key:
                    fallback["array_key"] = array_key
                return display_name, fallback

        else:
            result = {"dataclass_group_map": True, "entries": []}
            return display_name, result

    def create_dataclass_list_input(
        self, setting_dict, entry_dataclass, form_context=None
    ):
        """Create an ordered list editor for a list[entry_dataclass] field.

        Unlike `create_dataclass_group_map_input`, entries have no name and their order
        matters (an array of tables in the config, e.g. ``[[restoration.steps]]``).
        Each entry is a box with the entry's fields (as `create_group_input`: dropdowns,
        option groups shown by `depends_on`) and buttons to move it up or down or to
        remove it. A bool field of the entry with metadata ``section_active`` is the
        checkbox of the box; an unchecked entry keeps its values.

        The metadata ``single_entry_keys`` names keys of the parent table which form
        a single entry in an older form of the config (e.g. ``method`` and ``options``
        of ``[restoration]``): without a list, they are shown as one entry, and they
        are removed when the list is saved.

        Parameters
        ----------
        setting_dict : dict
            Setting configuration dictionary with "key", "name", "help", and the
            optional "entry_title" and "single_entry_keys".
        entry_dataclass : type
            The dataclass type of each entry.
        form_context : dict, optional
            Context dict with "form" (QFormLayout) for row insertion.

        Returns
        -------
        tuple
            (display_name, result) where result has "widget" (header widget),
            "dataclass_list": True (marker), "add_button" and "entries" (list of dicts
            with "widget", "group", "checkbox" and the buttons "up", "down", "remove").
        """
        key = setting_dict["key"]
        display_name = setting_dict.get("name", key)
        entry_title = setting_dict.get("entry_title", "Entry")
        single_entry_keys = list(setting_dict.get("single_entry_keys") or [])
        parent_key = key.rsplit(".", 1)[0] if "." in key else ""
        entries = []
        result = {
            "dataclass_list": True,
            "entries": entries,
            "single_entry_keys": single_entry_keys,
            "parent_key": parent_key,
        }
        if not form_context:
            return display_name, result

        # Entries of the config (or the single entry of the older form)
        values = self.get_value(self.main_window.config_dict, key)
        if values is None and single_entry_keys:
            parent = self.get_value(self.main_window.config_dict, parent_key) or {}
            # "none" means no value in the config (e.g. method = "none")
            single = {
                k: parent[k]
                for k in single_entry_keys
                if k in parent and str(parent[k]).strip().lower() != "none"
            }
            values = [single] if single else []
        values = [value for value in values or [] if isinstance(value, dict)]

        entry_schema = _build_fields(entry_dataclass, "entry")
        active_name = next(
            (
                f.name
                for f in dataclass_fields(entry_dataclass)
                if f.metadata.get("section_active")
            ),
            None,
        )

        form = form_context["form"]
        add_button = QPushButton(f"Add {entry_title.lower()}")
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)
        header_layout.addWidget(add_button, stretch=1)
        header_layout.addWidget(build_help_column(setting_dict))
        form.addRow("", header_widget)

        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        form.addRow(container)

        def refresh():
            for index, entry in enumerate(entries):
                entry["widget"].setTitle(f"{entry_title} {index + 1}")
                entry["up"].setEnabled(index > 0)
                entry["down"].setEnabled(index < len(entries) - 1)

        def move(entry, offset):
            index = entries.index(entry)
            target = index + offset
            if not 0 <= target < len(entries):
                return
            entries.insert(target, entries.pop(index))
            container_layout.removeWidget(entry["widget"])
            container_layout.insertWidget(target, entry["widget"])
            refresh()

        def remove(entry):
            entries.remove(entry)
            container_layout.removeWidget(entry["widget"])
            entry["widget"].deleteLater()
            refresh()

        def add_entry(entry_data=None):
            entry_data = dict(entry_data or {})
            # Fields read their values from config_dict: show this entry's values
            self.set_value(self.main_window.config_dict, "entry", entry_data)
            try:
                _, group = self.create_group_input(
                    {
                        "key": "entry",
                        "type": "group",
                        "name": entry_title,
                        "fields": entry_schema,
                    }
                )
            finally:
                self.main_window.config_dict.pop("entry", None)
            box = group["widget"]
            checkbox = None
            if active_name is not None:
                box.setCheckable(True)
                box.setChecked(bool(entry_data.get(active_name, True)))
                checkbox = box

            buttons = QWidget()
            buttons_layout = QHBoxLayout(buttons)
            buttons_layout.setContentsMargins(0, 0, 0, 0)
            up_button = QPushButton("Move up")
            down_button = QPushButton("Move down")
            buttons_layout.addWidget(up_button)
            buttons_layout.addWidget(down_button)
            buttons_layout.addStretch()
            remove_button = make_remove_button(lambda: remove(entry))
            buttons_layout.addWidget(remove_button)
            box.layout().addRow(buttons)

            entry = {
                "widget": box,
                "group": group,
                "checkbox": checkbox,
                "active_name": active_name,
                "up": up_button,
                "down": down_button,
                "remove": remove_button,
            }
            up_button.clicked.connect(lambda: move(entry, -1))
            down_button.clicked.connect(lambda: move(entry, 1))
            entries.append(entry)
            container_layout.addWidget(box)
            refresh()

        add_button.clicked.connect(lambda: add_entry())
        for value in values:
            add_entry(value)

        result["widget"] = header_widget
        result["add_button"] = add_button
        return display_name, result

    def _dataclass_list_entry_value(self, entry) -> dict:
        """Values of one entry of a `create_dataclass_list_input` list.

        The entry's widgets are saved like those of a section (same rules, e.g. option
        groups hidden by `depends_on` are left out), into a dict of its own.
        """
        group = entry["group"]
        saved = (self.main_window.settings_inputs, self.main_window.config_dict)
        self.main_window.settings_inputs = {"entry": group, **group["sub_inputs"]}
        self.main_window.config_dict = {}
        try:
            self._sync_settings_inputs_to_config_dict()
            value = self.main_window.config_dict.get("entry", {})
        finally:
            self.main_window.settings_inputs, self.main_window.config_dict = saved
        if entry["checkbox"] is not None and not entry["checkbox"].isChecked():
            value[entry["active_name"]] = False
        return value

    def create_key_list_input(self, setting_dict, form_context=None):
        """Create a multi-row selector of registry entry names, backed by dropdowns.

        Each row is a non-editable QComboBox whose options are the ``name``s of the
        entries found in the array-of-tables ``config_dict`` sections named by the
        field's ``key_list_sources`` metadata (unioned, in order). When
        ``format_types`` metadata is present, entries are additionally filtered by
        their ``type``. On save the selected names become a ``list[str]`` (or a bare
        ``str`` / ``None`` when ``max_rows == 1``).

        When ``max_rows == 1``, there is nothing to add or remove, so the widget is a
        single compact row (dropdown + help button) instead of the usual header row
        (Add button + help button) plus separate data row(s) with per-row Remove
        buttons.

        Returns ``(display_name, {"widget": header_or_row, "key_list": True,
        "rows": [combo, ...], "source_type_map": {name: section}, ["max_rows": n]})``.
        """
        key = setting_dict["key"]
        display_name = setting_dict.get("name", key)
        sources = setting_dict.get("key_list_sources") or ()
        type_filter = setting_dict.get("format_types")
        max_rows = setting_dict.get("max_rows")

        # Gather available entry names from every source section, remembering which
        # section each name came from (used by type-based depends_on visibility).
        source_type_map = {}
        for section in sources:
            # TODO: too hardcoded?
            if section == "facies":
                # [facies] is a flat dict keyed by facies ID (plus "props"/"path"
                # input-output fields), not an array-of-tables like [[roi]]/
                # [[format]] - special-cased here rather than normalized to that
                # shape, since it's the only such section referenced by a
                # key_list field so far.
                facies_sec = self.main_window.config_dict.get("facies", {})
                if isinstance(facies_sec, dict):
                    for facies_id in facies_sec.keys() - {"props", "path"}:
                        source_type_map[str(facies_id)] = section
                continue
            for entry in self.main_window.config_dict.get(section, []):
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name")
                if not name:
                    continue
                if type_filter is not None and entry.get("type") not in type_filter:
                    continue
                source_type_map[name] = section
        available_keys = sorted(source_type_map)

        # Get current value and normalize to list
        value = self.get_value(self.main_window.config_dict, key)
        if value is None:
            current_keys = []
        elif isinstance(value, str):
            current_keys = [value]
        elif isinstance(value, list):
            current_keys = value
        else:
            current_keys = []

        if max_rows == 1:
            # Compact single-row layout: a fixed selection of exactly one entry has
            # nothing to add or remove, so skip the separate header/Add-button row and
            # the per-row Remove button entirely, and put the help button directly next
            # to the dropdown instead of alone in its own row.
            selected_key = current_keys[0] if current_keys else ""
            combo = NoScrollComboBox()
            # Most key_list sources are registries (ROI/format/etc.) where only a
            # listed key is ever valid, so the combo stays a strict dropdown by
            # default. A field can opt into free typing via "editable": True when
            # its source list is known to be incomplete/unvalidated (e.g. facies
            # IDs that may come from an external CSV the GUI never reads).
            combo.setEditable(bool(setting_dict.get("editable", False)))
            all_options = list(available_keys)
            if selected_key and selected_key not in all_options:
                all_options.append(selected_key)
                all_options.sort()
            combo.addItems(all_options)
            if selected_key:
                combo.setCurrentText(selected_key)
            else:
                # No stored selection -> genuinely no selection, not an
                # auto-picked first option (which would be indistinguishable
                # from a real choice once saved).
                combo.setCurrentIndex(-1)

            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)
            row_layout.addWidget(combo, 1)
            row_layout.addWidget(build_help_column(setting_dict))

            return (
                display_name,
                {
                    "widget": row_widget,
                    "key_list": True,
                    "rows": [combo],
                    "source_type_map": source_type_map,
                    "max_rows": 1,
                },
            )

        row_data_list = []
        row_combos = []  # List of QComboBox widgets for save_settings
        # The rows are filled one event-loop tick later (see deferred_prefill). A sync
        # before that must keep the stored selection instead of reading empty rows.
        prefill_state = {"done": False}

        def refresh_remove_buttons():
            for row_data in row_data_list:
                row_data["remove_button"].setVisible(True)

        add_button = QPushButton("Add selection")

        form = form_context["form"]

        # Build header widget
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)
        header_layout.addWidget(add_button, stretch=1)
        header_layout.addWidget(build_help_column(setting_dict))
        # The header row is inserted into the form by the caller (build_tab_form /
        # create_group_input / create_dataclass_group_map_input), so prefill is
        # deferred until after that (see below).

        def add_row(selected_key=""):
            """Add a row with an entry-name dropdown."""
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(4, 4, 4, 4)
            row_layout.setSpacing(4)
            row_widget.setMinimumHeight(28)

            # Dropdown with available keys + any stale current selection
            combo = NoScrollComboBox()
            combo.setEditable(False)
            all_options = list(available_keys)
            # Add selected_key if not already listed (stale/deleted/filtered-out entry)
            if selected_key and selected_key not in all_options:
                all_options.append(selected_key)
                all_options.sort()
            combo.addItems(all_options)
            if selected_key:
                combo.setCurrentText(selected_key)
            elif all_options:
                combo.setCurrentIndex(0)
            row_layout.addWidget(combo, 1)

            # Remove button
            def remove():
                row_idx, _ = form.getWidgetPosition(row_widget)
                form.removeRow(row_idx)
                if row_data in row_data_list:
                    row_data_list.remove(row_data)
                if combo in row_combos:
                    row_combos.remove(combo)
                refresh_remove_buttons()

            remove_button = make_remove_button(remove)
            remove_button.setMaximumWidth(80)
            row_layout.addWidget(remove_button, 0)

            # Insert row into form
            header_idx, _ = form.getWidgetPosition(header_widget)
            if row_data_list:
                last_idx, _ = form.getWidgetPosition(row_data_list[-1]["widget"])
                insert_idx = last_idx + 1
            else:
                insert_idx = header_idx + 1

            form.insertRow(insert_idx, "", row_widget)

            row_data = {"widget": row_widget, "remove_button": remove_button}
            row_data_list.append(row_data)
            row_combos.append(combo)
            refresh_remove_buttons()

        add_button.clicked.connect(lambda: add_row())

        # Defer pre-fill until after the caller inserts the header row, so
        # getWidgetPosition(header_widget) resolves.
        from PySide6.QtCore import QTimer

        def deferred_prefill():
            # No stored selections -> start with zero rows, not one row
            # auto-selecting the first available option (that auto-selection
            # is indistinguishable from a real choice once saved). The user
            # adds a row explicitly via "Add selection" if they want one.
            for key_name in current_keys:
                add_row(key_name)
            prefill_state["done"] = True

        QTimer.singleShot(0, deferred_prefill)

        result_dict = {
            "widget": header_widget,
            "key_list": True,
            "rows": row_combos,
            "source_type_map": source_type_map,
            "initial_keys": list(current_keys),
            "prefill_state": prefill_state,
        }
        if max_rows is not None:
            result_dict["max_rows"] = max_rows
        return display_name, result_dict

    def create_simple_input(self, setting_dict):
        """Create a line edit input for numeric or string values.

        Returns (label_text, field_widget) where field_widget is a composite HBox:
        [setting_edit (stretch=1), type_label, help_button_or_spacer (fixed 40px)]
        """
        key = setting_dict["key"]
        display_name = setting_dict.get("name", key)
        value = self.get_value(self.main_window.config_dict, key)

        if value is None:
            value = setting_dict.get("default")

        setting_edit = QLineEdit()
        if value is not None:
            if setting_dict["type"] == "list":
                setting_edit.setText(_format_list_text(value))
            else:
                setting_edit.setText(str(value))

        # Set placeholder text if provided
        placeholder = setting_dict.get("placeholder")
        if placeholder:
            setting_edit.setPlaceholderText(placeholder)

        # Build composite field widget with type label and help button
        field_widget = QWidget()
        field_layout = QHBoxLayout(field_widget)
        field_layout.setContentsMargins(0, 0, 0, 0)
        field_layout.setSpacing(4)

        # Type annotation label
        if setting_dict.get("color_picker"):
            type_label = QLabel("(RGB)")
        elif setting_dict["type"] == "list":
            if setting_dict.get("fixed_length") is not None:
                # Fixed-size tuple: show the arity (e.g., "2 x float" for tuple[float, float])
                arity = setting_dict["fixed_length"]
                elem_type = setting_dict["list_type"]
                type_label = QLabel(f"({arity} x {elem_type})")
            else:
                # Variable-length list
                type_label = QLabel(
                    f"({setting_dict['type']}, {setting_dict['list_type']})"
                )
        else:
            type_label = QLabel(f"({setting_dict['type']})")

        field_layout.addWidget(setting_edit, stretch=1)
        if setting_dict.get("color_picker"):
            # Colored box of the current color; a click opens a color dialog
            field_layout.addWidget(ColorSwatchButton(setting_edit, field_widget))
        field_layout.addWidget(type_label)

        # Right column: help button or spacer (fixed 40px)
        field_layout.addWidget(build_help_column(setting_dict))

        # Store reference to the real control for unwrapping in sync
        field_widget.setProperty("value_widget", setting_edit)

        # Tag list fields so the save pass can identify and parse them specially
        if setting_dict["type"] == "list":
            list_type = setting_dict.get("list_type")
            fixed_length = setting_dict.get("fixed_length")

            setting_edit.setProperty("darsia_is_list", True)
            setting_edit.setProperty("darsia_list_type", list_type)
            # Tag fixed-length fields (derived from tuple arity)
            if fixed_length is not None:
                setting_edit.setProperty("darsia_fixed_length", fixed_length)

                def normalize_list(se=setting_edit, lt=list_type, fl=fixed_length):
                    text = se.text()
                    if not text.strip():
                        _set_field_error(se)
                        return
                    try:
                        parsed = _parse_list_text(text, lt)
                    except (ValueError, SyntaxError) as e:
                        _set_field_error(se, f"Invalid list value: {e}")
                        return

                    # Truncate to fixed length if too long
                    if len(parsed) > fl:
                        parsed = parsed[:fl]
                        se.setText(_format_list_text(parsed))

                    # Mark red if too short
                    if len(parsed) < fl:
                        _set_field_error(
                            se, f"Expected exactly {fl} entries, got {len(parsed)}."
                        )
                    else:
                        _set_field_error(se)

                setting_edit.editingFinished.connect(normalize_list)

        return display_name, field_widget

    def create_time_input(self, setting_dict):
        """Create a time input field with HH:MM:SS normalization.

        Returns (label_text, field_widget) where field_widget is a composite HBox:
        [setting_edit (stretch=1), type_label, help_button_or_spacer (fixed 40px)]

        The input is normalized on blur (editingFinished) to canonical HH:MM:SS format.
        Invalid input shows a red border and tooltip error, but leaves the text intact
        for the user to fix.
        """
        from darsia.presets.workflows.config.utils import _normalize_time_string

        key = setting_dict["key"]
        display_name = setting_dict.get("name", key)
        value = self.get_value(self.main_window.config_dict, key)
        if value is None:
            value = setting_dict.get("default")

        setting_edit = QLineEdit()
        if value is not None:
            setting_edit.setText(str(value))

        placeholder = setting_dict.get("placeholder")
        if placeholder:
            setting_edit.setPlaceholderText(placeholder)

        required = bool(setting_dict.get("required"))

        # Mark an invalid (or missing required) time red while typing and at load
        def check_time(text):
            text = text.strip()
            if not text:
                message = f"{display_name} is required." if required else None
            else:
                try:
                    _normalize_time_string(text)
                    message = None
                except (ValueError, AssertionError):
                    message = f"Invalid time. {TIME_HINT}."
            _set_field_error(setting_edit, message)
            return message is None

        # Rewrite a valid time to canonical HH:MM:SS on blur (not while typing)
        def normalize_time():
            text = setting_edit.text().strip()
            if text and check_time(text):
                setting_edit.setText(_normalize_time_string(text))

        setting_edit.textChanged.connect(check_time)
        setting_edit.editingFinished.connect(normalize_time)
        check_time(setting_edit.text())

        # Build composite field widget with type label and help button
        field_widget = QWidget()
        field_layout = QHBoxLayout(field_widget)
        field_layout.setContentsMargins(0, 0, 0, 0)
        field_layout.setSpacing(4)

        type_label = QLabel(f"({setting_dict['type']})")
        field_layout.addWidget(setting_edit, stretch=1)
        field_layout.addWidget(type_label)
        field_layout.addWidget(build_help_column(setting_dict))

        field_widget.setProperty("value_widget", setting_edit)
        return display_name, field_widget

    def create_bool_input(self, setting_dict):
        """Create a checkbox input for boolean values.

        Returns (label_text, field_widget) where field_widget is a composite HBox:
        [setting_checkbox, type_label, help_button_or_spacer (fixed 40px)]
        """
        key = setting_dict["key"]
        display_name = setting_dict.get("name", key)
        value = self.get_value(self.main_window.config_dict, key)
        if value is None:
            value = setting_dict.get("default")

        setting_checkbox = QCheckBox()
        if value is not None:
            setting_checkbox.setChecked(bool(value))

        # Build composite field widget with type label and help button
        field_widget = QWidget()
        field_layout = QHBoxLayout(field_widget)
        field_layout.setContentsMargins(0, 0, 0, 0)
        field_layout.setSpacing(4)

        field_layout.addWidget(setting_checkbox)
        field_layout.addWidget(QLabel("(bool)"))
        field_layout.addStretch()

        # Right column: help button or spacer (fixed 40px)
        field_layout.addWidget(build_help_column(setting_dict))

        # Store reference to the real control for unwrapping in sync
        field_widget.setProperty("value_widget", setting_checkbox)

        return display_name, field_widget

    def _saved_color_registry(self, purpose):
        """Color embedding registry of the saved config file, or None.

        Color paths are read from the saved config file: they only exist once
        calibrated, which requires a saved config. Failures are logged, never raised.
        """
        from pathlib import Path

        from darsia.presets.workflows.config.color_embedding_registry import (
            ColorEmbeddingRegistry,
        )
        from darsia.presets.workflows.results_folder import (
            _results_folder_from_merged_config,
        )

        try:
            config_file = Path(self.main_window.config_path_label.text())
            results = _results_folder_from_merged_config(self.main_window.config_dict)
            if not config_file.is_file() or results is None:
                return None
            return ColorEmbeddingRegistry().load(
                config_file, data=None, results=results
            )
        except Exception as error:  # noqa: BLE001 - never break the settings panel
            self.main_window.print_log(f"{purpose}: color paths unavailable ({error})")
            return None

    def _cmap_options_source(self):
        """Colormap names with their color bands (CmapComboBox).

        Calibrated color paths of the saved config come after the curated matplotlib
        colormaps; without a registry, only the matplotlib colormaps are offered.
        """
        from darsia.presets.workflows.analysis.colormaps import (
            cmap_options,
            resolve_cmap,
        )

        registry = self._saved_color_registry("Colormap options")
        return [(name, resolve_cmap(name, registry)) for name in cmap_options(registry)]

    def _reference_label_options(self, embedding_name):
        """Calibrated labels of a color path with their color bands, or [].

        Read once from the saved ``color_paths.csv`` of the embedding; empty before
        the color path calibration (the field then takes any number).
        """
        from pathlib import Path

        import darsia
        from darsia.signals.color import ColorPathEmbedding

        if not embedding_name:
            return []
        registry = self._saved_color_registry("Reference label options")
        # A new or renamed (unsaved) entry is not in the saved registry yet
        if registry is None or embedding_name not in registry.resolve_all():
            return []
        try:
            embedding = registry.resolve(embedding_name)
            if not isinstance(embedding, ColorPathEmbedding):
                return []
            csv_file = Path(embedding.color_paths_csv_file)
            if not csv_file.is_file():
                return []
            color_paths = darsia.LabelColorPathMap.load_csv(csv_file)
        except Exception as error:  # noqa: BLE001 - never break the settings panel
            self.main_window.print_log(
                f"Reference label options: color paths unavailable ({error})"
            )
            return []
        return [
            (str(label), color_paths[label].get_color_map())
            for label in sorted(color_paths.keys())
        ]

    def create_dropdown_input(self, setting_dict):
        """Create a combobox input with predefined options.

        By default the combobox is a closed choice (not editable). Fields that also
        accept values outside the fixed `options` list (e.g. a mode field that offers
        common presets but also accepts a free-form registry reference) can opt in via
        `metadata={"editable": True}`, which lets the user type a custom value while
        still offering the preset list as suggestions.

        Returns (label_text, field_widget) where field_widget is a composite HBox:
        [setting_combo (stretch=1), help_button_or_spacer (fixed 40px)]
        """
        key = setting_dict["key"]
        display_name = setting_dict.get("name", key)
        value = self.get_value(self.main_window.config_dict, key)
        if value is None:
            value = setting_dict.get("default")

        provider = setting_dict.get("options_provider")
        if provider == "cmaps":
            setting_combo = CmapComboBox(self._cmap_options_source)
            setting_combo.editTextChanged.connect(
                lambda text, combo=setting_combo: _check_cmap_text(combo, text)
            )
        elif provider == "color_path_labels":
            # The embedding is the one of the [[color_path]] entry holding the field
            entry_name = setting_dict.get("entry_name") or (lambda: "")
            setting_combo = CmapComboBox(
                lambda: self._reference_label_options(entry_name()),
                empty_option=False,
                icon_size=LABEL_PATH_ICON_SIZE,
            )
            setting_combo.editTextChanged.connect(
                lambda text, combo=setting_combo: _check_label_text(combo, text)
            )
        else:
            options = setting_dict["options"]
            setting_combo = NoScrollComboBox()
            setting_combo.addItems([str(option) for option in options])
            setting_combo.setEditable(bool(setting_dict.get("editable")))

        if value is not None:
            value = str(value)
            index = setting_combo.findText(value)
            if index >= 0:
                setting_combo.setCurrentIndex(index)
            elif setting_combo.isEditable():
                # Not one of the preset options, but the field accepts free-form
                # values (e.g. a custom "color.<id>" reference) — show it as-is
                # rather than silently falling back to the first preset.
                setting_combo.setCurrentText(value)
        if provider == "color_path_labels":
            # Selecting the already current item emits no text change
            _check_label_text(setting_combo, setting_combo.currentText())
        # A dropdown of an int field is saved as a number (`_combo_value`)
        setting_combo.setProperty("darsia_is_int", setting_dict.get("type") == "int")

        # Build composite field widget with help button
        field_widget = QWidget()
        field_layout = QHBoxLayout(field_widget)
        field_layout.setContentsMargins(0, 0, 0, 0)
        field_layout.setSpacing(4)

        field_layout.addWidget(setting_combo, stretch=1)

        # Right column: help button or spacer (fixed 40px)
        field_layout.addWidget(build_help_column(setting_dict))

        # Store reference to the QComboBox for signal wiring in create_group_input
        field_widget.setProperty("value_widget", setting_combo)

        return display_name, field_widget

    def create_discrete_slider_input(self, setting_dict):
        """Create a slider over the few fixed values in `options` (e.g. levels).

        Returns (label_text, field_widget) where field_widget is a composite HBox:
        [slider with value (stretch=1), help_button_or_spacer (fixed 40px)]
        """
        key = setting_dict["key"]
        display_name = setting_dict.get("name", key)
        value = self.get_value(self.main_window.config_dict, key)
        slider = DiscreteSlider(setting_dict["options"])
        if value is None or not slider.setValue(value):
            # Unset, or a stored value which is no option: show the default
            slider.setValue(setting_dict.get("default"))

        field_widget = QWidget()
        field_layout = QHBoxLayout(field_widget)
        field_layout.setContentsMargins(0, 0, 0, 0)
        field_layout.setSpacing(4)
        field_layout.addWidget(slider, stretch=1)
        field_layout.addWidget(build_help_column(setting_dict))
        field_widget.setProperty("value_widget", slider)

        return display_name, field_widget

    def create_fixed_list_string_input(self, setting_dict):
        """Create a checkbox list for selecting from predefined options.

        Returns (label_text, field_widget) where field_widget is a composite HBox:
        [checkbox1, checkbox2, ..., help_button_or_spacer (fixed 40px)]
        """
        key = setting_dict["key"]
        display_name = setting_dict.get("name", key)
        values = self.get_value(self.main_window.config_dict, key)
        if values is None:
            values = setting_dict.get("default")

        options = setting_dict["options"]

        # Build composite field widget with checkboxes and help button
        field_widget = QWidget()
        field_layout = QHBoxLayout(field_widget)
        field_layout.setContentsMargins(0, 0, 0, 0)
        field_layout.setSpacing(4)

        check_boxes = []
        for option in options:
            check_box = QCheckBox(option)
            check_boxes.append(check_box)
            if values is not None:
                if option in values:
                    check_box.setChecked(True)
            field_layout.addWidget(check_box)

        field_layout.addStretch()

        # Right column: help button or spacer (fixed 40px)
        field_layout.addWidget(build_help_column(setting_dict))

        # Store reference to the real control(s) for unwrapping in sync
        field_widget.setProperty("value_widget", check_boxes)

        return display_name, field_widget

    def create_int_rows_input(self, setting_dict, form_context=None):
        """Create a multi-row editor for integer-list fields.

        With ``pair`` unset each row is one ``QLineEdit`` holding a comma/space
        separated int list, and the field serializes to ``list[list[int]]``
        (e.g. label groups to merge).

        With ``pair=True`` each row is a narrow int-key ``QLineEdit`` plus an
        int-list ``QLineEdit``, serializing to ``dict[int, list[int]]``. If
        ``flatten_in_section`` is also set, values are read from / written to the
        parent section's ``<id>.labels`` sub-tables (e.g. ``[facies.0]``) instead
        of a nested field key.

        Returns ``(display_name, {"widget": header, "int_rows": True, "pair": bool,
        "rows": [...], ["flatten_in_section": True, "section": <name>]})`` where each
        row entry is a ``QLineEdit`` (non-pair) or a ``(key_edit, value_edit)`` tuple.
        """
        key = setting_dict["key"]
        if form_context is None:
            raise ValueError(
                f"'int_rows' widget for '{key}' requires a form context; it cannot "
                "be used as a nested dataclass_group_map sub-field."
            )
        display_name = setting_dict.get("name", key)
        pair = bool(setting_dict.get("pair"))
        flatten = setting_dict.get("flatten_in_section", False) if pair else False

        # Value source: flattened section sub-tables, or the field's own key.
        section = None
        if flatten:
            section = key.rsplit(".", 1)[0]
            section_dict = self.get_value(self.main_window.config_dict, section)
            values = {}
            if section_dict and isinstance(section_dict, dict):
                for k, v in section_dict.items():
                    if isinstance(v, dict) and "labels" in v:
                        try:
                            values[int(k)] = v["labels"]
                        except (ValueError, TypeError):
                            pass
        else:
            values = self.get_value(self.main_window.config_dict, key)
            if values is None:
                values = setting_dict.get("default")

        row_handles = []  # QLineEdit (non-pair) or (key_edit, value_edit) tuples
        row_data_list = []  # Track row data (widget, remove_button)

        def refresh_remove_buttons():
            for row in row_data_list:
                row["remove_button"].setVisible(True)

        add_button = QPushButton("Add row" if pair else "Add group")

        form = form_context["form"]

        # Build composite header widget:
        # [add_button (stretch=1)][help_button_or_spacer (fixed 40px)]
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)
        header_layout.addWidget(add_button, stretch=1)
        header_layout.addWidget(build_help_column(setting_dict))

        placeholder = setting_dict.get("placeholder")

        def add_row(initial_key="", initial_value=""):
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)

            key_edit = None
            if pair:
                key_edit = QLineEdit()
                key_edit.setPlaceholderText("Facies ID")
                key_edit.setMaximumWidth(100)
                if initial_key != "":
                    key_edit.setText(str(initial_key))

            value_edit = QLineEdit()
            if placeholder:
                value_edit.setPlaceholderText(placeholder)
            if initial_value:
                value_edit.setText(initial_value)

            handle = (key_edit, value_edit) if pair else value_edit

            def remove():
                self.file_dialog._remove_form_row(
                    form,
                    row_widget,
                    row_data,
                    row_data_list,
                    handle,
                    row_handles,
                    refresh_remove_buttons,
                )

            remove_button = make_remove_button(remove)
            remove_button.setMaximumWidth(80)

            if pair:
                row_layout.addWidget(key_edit)
            row_layout.addWidget(value_edit, stretch=1)
            row_layout.addWidget(remove_button)

            # Find the correct insertion index: after the header_widget header row
            header_idx, _ = form.getWidgetPosition(header_widget)
            if row_data_list:
                last_idx, _ = form.getWidgetPosition(row_data_list[-1]["widget"])
                insert_idx = last_idx + 1
            else:
                # Insert right after header row
                insert_idx = header_idx + 1

            form.insertRow(insert_idx, "", row_widget)

            row_data = {
                "widget": row_widget,
                "remove_button": remove_button,
            }
            row_data_list.append(row_data)
            row_handles.append(handle)
            refresh_remove_buttons()

        # Connect add_button to add_row closure
        add_button.clicked.connect(lambda: add_row())

        # Defer pre-fill until after header row is added to form
        from PySide6.QtCore import QTimer

        def deferred_prefill():
            if pair:
                if isinstance(values, dict) and values:
                    for k, v in values.items():
                        add_row(k, ", ".join(str(x) for x in v))
                else:
                    add_row("", "")
            else:
                if isinstance(values, list) and values:
                    for group in values:
                        add_row("", ", ".join(str(x) for x in group))
                else:
                    add_row("", "")

        QTimer.singleShot(0, deferred_prefill)

        # Return enriched dict: widget for form insertion, rows for save_settings
        result = {
            "widget": header_widget,
            "int_rows": True,
            "pair": pair,
            "rows": row_handles,
        }
        if flatten:
            result["flatten_in_section"] = True
            result["section"] = section
        return display_name, result

    def _create_load_button(self, setting_dict, on_apply):
        """Create a 'Load' menu button for a loadable registry (e.g., curvature or formats).

        Returns a QToolButton with a QMenu offering:
        - "From TOML..." → file picker, parse entries, call on_apply per entry
        - "From catalogue > <preset name>" → call on_apply with catalogue entry

        Parameters
        ----------
        setting_dict : dict
            The setting dict (must have "loadable" key).
        on_apply : callable
            Callable(name: str, entry_dict: dict) -> None,
            called once per loaded item (name as dict key, entry_dict as TOML dict).

        Returns
        -------
            A QToolButton with QMenu, or None if not loadable.
        """
        loadable_type = setting_dict.get("loadable")
        if not loadable_type:
            return None

        # Map loadable_type to config class, catalogue class, catalogue filename

        loadable_config = {
            "curvature": {
                "config_class": "darsia.presets.workflows.config.corrections:CurvatureCorrectionConfig",  # noqa: E501
                "catalogue_class": "darsia.presets.workflows.config.catalogue.corrections:CurvatureCatalogue",  # noqa: E501
                "catalogue_file": "corrections.toml",
                "toml_key": "corrections",
                "toml_subkey": "curvature",
                "is_single_section": True,
            },
            "format": {
                "config_class": "darsia.presets.workflows.config.format_registry:ImageExportFormat",  # noqa: E501
                "catalogue_class": "darsia.presets.workflows.config.catalogue.formats:FormatCatalogue",  # noqa: E501
                "catalogue_file": "formats.toml",
                "toml_key": "format",
                "toml_subkey": None,
                "is_single_section": False,
            },
            "rig": {
                "config_class": "darsia.presets.workflows.config.rig:RigConfig",  # noqa: E501
                "catalogue_class": "darsia.presets.workflows.config.catalogue.rig:RigCatalogue",  # noqa: E501
                "catalogue_file": "rig.toml",
                "toml_key": "rig",
                "toml_subkey": None,
                "is_single_section": True,
            },
        }

        if loadable_type not in loadable_config:
            self.main_window.print_log(f"Unknown loadable type: {loadable_type}")
            return None

        config_meta = loadable_config[loadable_type]

        button = QToolButton()
        button.setText("Load ▾")
        button.setPopupMode(QToolButton.InstantPopup)

        menu = QMenu(button)
        button.setMenu(menu)

        # "From TOML..." action
        def load_from_toml():
            file, _ = QFileDialog.getOpenFileName(
                self.main_window,
                f"Load {loadable_type} preset from TOML",
                "",
                "TOML Files (*.toml);;All Files (*)",
            )
            if not file:
                return
            try:
                import tomllib

                # For curvature: extract section.subsection
                # For formats: extract [[format]] array-of-tables
                is_single_section = config_meta["is_single_section"]
                with open(file, "rb") as f:
                    data = tomllib.load(f)

                if is_single_section:
                    # Curvature: extract section.subsection and call on_apply once
                    section = config_meta["toml_key"]
                    subkey = config_meta["toml_subkey"]
                    if section not in data:
                        self.main_window.print_log(
                            f"Section '{section}' not found in {file}"
                        )
                        return
                    sec = data[section]
                    if subkey not in sec:
                        self.main_window.print_log(
                            f"Sub-section '{section}.{subkey}' not found in {file}"
                        )
                        return
                    sub_sec = sec[subkey]

                    # Validate and normalize via the config class
                    module_path, class_name = config_meta["config_class"].rsplit(":", 1)
                    mod = __import__(module_path, fromlist=[class_name])
                    config_class = getattr(mod, class_name)
                    config = config_class().load(sub_sec)
                    preset_dict = config.to_dict()

                    on_apply("_singleton", preset_dict)
                    self.main_window.print_log(f"Loaded preset from {file}")
                else:
                    # Formats/etc: extract [[key]] array-of-tables and call on_apply per entry
                    toml_key = config_meta["toml_key"]
                    if toml_key not in data:
                        self.main_window.print_log(
                            f"No [[{toml_key}]] entries found in {file}"
                        )
                        return
                    entry_list = data[toml_key]
                    if not isinstance(entry_list, list):
                        self.main_window.print_log(
                            f"[[{toml_key}]] must be array-of-tables, not nested dict"
                        )
                        return

                    # Use the registry's parsing to validate each entry
                    module_path, class_name = config_meta["config_class"].rsplit(":", 1)
                    mod = __import__(module_path, fromlist=[class_name])

                    for entry_dict in entry_list:
                        try:
                            name = entry_dict.get("name", "")
                            if not name:
                                self.main_window.print_log(
                                    f"Skipped unnamed entry in {file}"
                                )
                                continue
                            # For ImageExportFormat, validate via the registry's load logic
                            # (simplified: just pass the dict to on_apply and let GUI handle
                            # errors)
                            on_apply(name, entry_dict)
                        except Exception as e:
                            self.main_window.print_log(f"Error loading entry: {e}")

                    self.main_window.print_log(
                        f"Loaded {len(entry_list)} presets from {file}"
                    )

            except Exception as e:
                self.main_window.print_log(f"Error loading preset from TOML: {e}")

        action_from_toml = menu.addAction("From TOML...")
        action_from_toml.triggered.connect(load_from_toml)

        # "From catalogue" submenu
        try:
            from darsia.presets.workflows.config.catalogue import catalogue_path as _cat

            catalogue_path = _cat(config_meta["catalogue_file"])

            # Dynamically import the catalogue class
            module_path, class_name = config_meta["catalogue_class"].rsplit(":", 1)
            mod = __import__(module_path, fromlist=[class_name])
            catalogue_class = getattr(mod, class_name)

            catalogue = catalogue_class().load(catalogue_path)
            preset_names = catalogue.names()

            if preset_names:
                submenu = menu.addMenu("From catalogue")
                for preset_name in preset_names:

                    def make_preset_loader(name):
                        def load_preset():
                            try:
                                config = catalogue.get(name)
                                # For curvature: call to_dict(); for formats: pass the object
                                # and let on_apply handle it
                                if config_meta["is_single_section"]:
                                    preset_dict = config.to_dict()
                                else:
                                    preset_dict = _format_entry_to_dict(config)

                                on_apply(name, preset_dict)
                                self.main_window.print_log(f"Loaded preset '{name}'")
                            except Exception as e:
                                self.main_window.print_log(
                                    f"Error loading preset '{name}': {e}"
                                )

                        return load_preset

                    action = submenu.addAction(preset_name)
                    action.triggered.connect(make_preset_loader(preset_name))
        except Exception as e:
            self.main_window.print_log(
                f"Warning: could not load {loadable_type} catalogue: {e}"
            )

        return button

    @staticmethod
    def _hidden_by_driver(sub_setting, shared_tables, field_row_map) -> bool:
        """Whether an option group of a shared table starts hidden: its value-based
        `depends_on` driver is already built and does not select it."""
        depends_on = sub_setting.get("depends_on") or {}
        if (
            sub_setting.get("type") != "group"
            or sub_setting.get("storage_key") not in shared_tables
            or depends_on.get("value") is None
            or depends_on.get("field") not in field_row_map
        ):
            return False
        driver_widget = field_row_map[depends_on["field"]][1]
        if not isinstance(driver_widget, QWidget):
            return False
        driver_combo = driver_widget.property("value_widget")
        if driver_combo is None:
            return False
        return not _depends_on_selects(depends_on["value"], driver_combo.currentText())

    def create_group_input(self, setting_dict):
        """Create a group box for an Optional[dataclass] field.

        If the field declares `metadata={"active_list_key": "<name>"}` or has
        `active_bool_key`, the group box is made checkable with no custom QSS,
        allowing Qt to render a native checkmark in the title area. Fields without
        these metadata render as a plain non-toggleable box.

        Returns the group_box widget (to be added as a spanning row in a QFormLayout)
        and a result dict with sub_inputs and optional checkbox/active_list_key/name.
        """
        key = setting_dict["key"]  # e.g. "corrections.resize"
        name = key.rsplit(".", 1)[-1]
        display_name = setting_dict.get("name", name)
        active_list_name = setting_dict.get("active_list_key")
        active_bool_key = setting_dict.get("active_bool_key")

        group_box = QGroupBox(display_name)
        result = {}

        # Handle active_bool_key (section-level toggle, simple boolean)
        if active_bool_key is not None:
            is_active = self.get_value(self.main_window.config_dict, active_bool_key)
            if is_active is None:
                is_active = setting_dict.get("active_bool_default", True)

            group_box.setCheckable(True)
            group_box.setChecked(is_active)
            result.update(
                {
                    "checkbox": group_box,
                    "bool_key": active_bool_key,
                }
            )

        # Handle active_list_key (field-level toggles within a section, list membership)
        if active_list_name is not None:
            section = key.rsplit(".", 1)[0]
            active_list_key = f"{section}.{active_list_name}"
            active_list = self.get_value(self.main_window.config_dict, active_list_key)
            if active_list is not None:
                is_active = name in active_list
            else:
                is_active = (
                    self.get_value(self.main_window.config_dict, key) is not None
                )

            group_box.setCheckable(True)
            group_box.setChecked(is_active)
            result.update(
                {
                    "checkbox": group_box,
                    "active_list_key": active_list_key,
                    "name": name,
                }
            )

        # Use QFormLayout for sub-fields (same structure as top-level tabs)
        group_form = QFormLayout(group_box)
        group_form.setContentsMargins(8, 10, 8, 8)  # Padding: left, top, right, bottom
        sub_inputs = {}
        field_row_map = {}  # Map unqualified_key -> (row_index, field_widget)
        group_forms = (
            {}
        )  # For nested multi-row fields, reuse _get_or_create_group_form helper

        # Add Load button if this group is loadable (e.g., curvature correction)
        key_path = setting_dict["key"]  # e.g. "corrections.curvature"

        def on_apply_group(name, preset_dict):
            # For group fields (curvature), full replace via apply_partial_preset
            self.main_window.config_controller.apply_partial_preset(
                key_path, preset_dict
            )

        load_button = self._create_load_button(setting_dict, on_apply_group)
        if load_button:
            load_button_wrapper = QHBoxLayout()
            load_button_wrapper.addWidget(load_button)
            load_button_wrapper.addStretch()
            load_button_wrapper.setContentsMargins(0, 0, 0, 0)
            load_button_wrapper_widget = QWidget()
            load_button_wrapper_widget.setLayout(load_button_wrapper)
            group_form.addRow(load_button_wrapper_widget)

        # Tables shared by several option groups (e.g. the step options, the denoisers):
        # their stored values belong to the group the driver selects
        storage_keys = [
            sub_setting.get("storage_key")
            for sub_setting in setting_dict["fields"]
            if sub_setting.get("type") == "group"
        ]
        shared_tables = {
            key
            for key in storage_keys
            if key is not None and storage_keys.count(key) > 1
        }

        for sub_setting in setting_dict["fields"]:
            sub_setting_type = sub_setting.get("type")
            own_name = sub_setting.get("name", sub_setting["key"].rsplit(".", 1)[-1])
            # A fixed single-selection key_list has nothing to add/remove, so render
            # it as a plain labeled row like any scalar field instead of its own box.
            is_compact_key_list = (
                sub_setting_type == "key_list" and sub_setting.get("max_rows") == 1
            )

            # Handle multi-row fields (multi_file, path_map, etc.) — create a sub-box inside
            # this group
            if sub_setting_type in self.MULTI_ROW_TYPES and not is_compact_key_list:
                # Create a sub-group box for this multi-row field inside the parent group.
                # _get_or_create_group_form adds this box as a single spanning row in
                # group_form (not multi_row_form) — capture that row index now, since
                # depends_on visibility toggling below always acts on group_form.
                multi_row_form = self._get_or_create_group_form(
                    group_forms, group_form, own_name, own_name
                )
                group_form_row_index = group_form.rowCount() - 1
                local_form_context = {"form": multi_row_form}
                label_text, field_or_result = self.create_setting_edit(
                    sub_setting, local_form_context
                )

                # Multi-row fields return {"widget": header_widget, "rows": [...]}
                if isinstance(field_or_result, dict) and "widget" in field_or_result:
                    multi_row_form.addRow("", field_or_result["widget"])
                    # Register the row-tracking payload so save_settings can find it
                    # Use shared helper to ensure consistent tagging with top-level loop
                    sub_inputs[sub_setting["key"]] = self._wrap_multi_row_result(
                        field_or_result
                    )
                    # Track for depends_on wiring — lets other fields use this as a driver
                    # (store raw result_or_field, not the stripped _wrap_multi_row_result,
                    # so source_type_map and rows stay accessible). Use the row index of
                    # this field's own spanning row in group_form, not a row index inside
                    # its nested multi_row_form - the visibility handler below always calls
                    # group_form.setRowVisible(...).
                    unqualified_key = sub_setting["key"].rsplit(".", 1)[-1]
                    field_row_map[unqualified_key] = (
                        group_form_row_index,
                        field_or_result,
                        sub_setting,
                    )
                continue

            # Handle nested groups (e.g., curvature correction stages)
            # These return (None, result_dict) and must be added as spanning rows.
            # A group of a shared table hidden by its driver starts from its defaults:
            # the stored values there are those of the selected group.
            if self._hidden_by_driver(sub_setting, shared_tables, field_row_map):
                config_dict = self.main_window.config_dict
                self.main_window.config_dict = _without_values(
                    config_dict, _field_keys(sub_setting)
                )
                try:
                    label_text, field_widget = self.create_setting_edit(sub_setting)
                finally:
                    self.main_window.config_dict = config_dict
            else:
                label_text, field_widget = self.create_setting_edit(sub_setting)
            if (
                label_text is None
                and isinstance(field_widget, dict)
                and "widget" in field_widget
            ):
                # Nested group — add as spanning row, not label+field
                nested_widget = field_widget.get("widget")
                if nested_widget:
                    group_form.addRow(nested_widget)
                row_index = group_form.rowCount() - 1
                sub_inputs[sub_setting["key"]] = field_widget
                # Flatten nested sub_inputs so they appear in parent's sub_inputs
                for nested_key, nested_widget_or_result in field_widget.get(
                    "sub_inputs", {}
                ).items():
                    sub_inputs[nested_key] = nested_widget_or_result
                # Track nested groups for depends_on wiring (same as scalars)
                unqualified_key = sub_setting["key"].rsplit(".", 1)[-1]
                field_row_map[unqualified_key] = (row_index, field_widget, sub_setting)
            elif is_compact_key_list and isinstance(field_widget, dict):
                # Compact (max_rows=1) key_list field: no box wrapper, rendered as a
                # normal labeled row, but still save-tagged like other multi-row
                # results (it carries "rows"/"key_list" for _sync_settings_inputs...).
                group_form.addRow(label_text, field_widget["widget"])
                wrapped = self._wrap_multi_row_result(field_widget)
                sub_inputs[sub_setting["key"]] = wrapped
                unqualified_key = sub_setting["key"].rsplit(".", 1)[-1]
                row_index = group_form.rowCount() - 1
                field_row_map[unqualified_key] = (row_index, field_widget, sub_setting)
            else:
                # Handle scalar fields normally
                group_form.addRow(label_text, field_widget)
                sub_inputs[sub_setting["key"]] = field_widget
                # Store row index for depends_on wiring
                unqualified_key = sub_setting["key"].rsplit(".", 1)[-1]
                row_index = group_form.rowCount() - 1
                field_row_map[unqualified_key] = (row_index, field_widget, sub_setting)
        result["sub_inputs"] = sub_inputs

        # Wire up depends_on visibility: for each field with a depends_on constraint,
        # connect the driver field's value-change signal to show/hide this row.
        for unqualified_key, (
            row_index,
            field_widget,
            sub_setting,
        ) in field_row_map.items():
            depends_on = sub_setting.get("depends_on")
            if depends_on is None:
                continue

            driver_field_key = depends_on.get("field")
            driver_value = depends_on.get("value")
            driver_type = depends_on.get("type")
            if driver_field_key is None or (
                driver_value is None and driver_type is None
            ):
                continue

            # Find the driver field's widget
            if driver_field_key not in field_row_map:
                continue  # Driver field not found in this group, skip
            _, driver_widget, _ = field_row_map[driver_field_key]

            # Extract the QComboBox and type_map, handling both scalar and multi-row drivers
            if isinstance(driver_widget, dict) and driver_widget.get("key_list"):
                # Multi-row key-list selector: extract first combo and its type map
                rows = driver_widget.get("rows", [])
                driver_combo = rows[0] if rows else None
                type_map = driver_widget.get("source_type_map", {})
            else:
                # Scalar field: extract QComboBox via property
                driver_combo = driver_widget.property("value_widget")
                type_map = {}
            if driver_combo is None:
                continue  # Driver is not a dropdown, skip

            # Create a closure to capture the target widget and driver_value
            # Support both single-value (string) and multi-value (list/set/tuple) comparisons
            # Support both value-based and type-based dependencies
            # Handle both scalar widgets (use setRowVisible) and group result dicts
            # (setVisible)
            if isinstance(field_widget, dict) and field_widget.get("is_group_result"):
                # Nested group result: call widget.setVisible() directly
                target_widget = field_widget.get("widget")
                if target_widget is None:
                    continue

                def make_group_visibility_handler(
                    widget, required_val, required_type, type_map
                ):
                    def handler(current_text):
                        if required_type is not None:
                            # Type-based check
                            selected_type = type_map.get(current_text)
                            is_visible = selected_type == required_type
                        else:
                            # Value-based check (original behavior)
                            is_visible = _depends_on_selects(required_val, current_text)
                        widget.setVisible(is_visible)

                    return handler

                # type_map already extracted from driver_widget above
                handler = make_group_visibility_handler(
                    target_widget, driver_value, driver_type, type_map
                )
            else:
                # Scalar widget: use setRowVisible
                def make_scalar_visibility_handler(row_idx, required_val):
                    def handler(current_text):
                        is_visible = _depends_on_selects(required_val, current_text)
                        group_form.setRowVisible(row_idx, is_visible)

                    return handler

                handler = make_scalar_visibility_handler(row_index, driver_value)

            # Connect the driver's value-changed signal to show/hide this row
            driver_combo.currentTextChanged.connect(handler)

            # Set initial visibility based on driver's current value
            handler(driver_combo.currentText())

        # Red marks for number fields breaking their range / less_than metadata
        _wire_field_constraints(
            {
                key: (widget, setting)
                for key, (_, widget, setting) in field_row_map.items()
            }
        )

        # Return (None, group_dict) where group_dict carries the group_box and metadata.
        # display_settings will check if the label is None to detect this case.
        # Mark as a group result so save_settings can identify it.
        result["widget"] = group_box
        result["is_group_result"] = True
        if setting_dict.get("depends_on") is not None:
            result["depends_on"] = setting_dict["depends_on"]
        return None, result

    def _sync_settings_inputs_to_config_dict(self):
        """Flush all live settings widget values into main_window.config_dict.

        Shared by save_settings() (before writing to disk) and
        _render_settings_tabs() (before it deletes the current widgets and
        resets settings_inputs), so in-progress edits are never silently
        discarded by navigating between tabs before saving.
        """
        import re

        from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit

        # First pass: collect group checkbox states and determine which sub-inputs to skip
        group_active_names: dict[str, set[str]] = {}
        # Groups of an active list that are displayed (checked or not), and the active
        # names before this sync with whether the list was absent. A view may show only
        # some groups of a section (e.g. a wizard page); the others keep their state.
        group_displayed_names: dict[str, set[str]] = {}
        active_list_base: dict[str, tuple[set[str], bool]] = {}
        skip_keys: set[str] = set()
        # Sub-inputs of the option groups shown by `depends_on`. Groups may share keys
        # (same toml_key and field name, e.g. the `weight` of two restoration methods);
        # only one widget per key is registered, so the shown group's widgets are saved.
        shown_groups: list[dict] = []
        # Widgets of the groups hidden by `depends_on`. They stay hidden in a shown group
        # around them, and a group shown by its own driver but nested in a hidden group
        # is hidden.
        hidden_group_widgets: set[int] = set()

        def group_widgets(group: dict) -> set[int]:
            """The widgets of a group and of its nested groups (a nested group keeps
            the widgets of shared keys that the flattened sub-inputs overwrite)."""
            widgets = set()
            for sub_widget in group.get("sub_inputs", {}).values():
                widgets.add(id(sub_widget))
                if isinstance(sub_widget, dict) and sub_widget.get("is_group_result"):
                    widgets |= group_widgets(sub_widget)
            return widgets

        for key, value in self.main_window.settings_inputs.items():
            if isinstance(value, dict) and "checkbox" in value:
                # Handle section-level boolean toggle (active_bool_key)
                if "bool_key" in value:
                    self.set_value(
                        self.main_window.config_dict,
                        value["bool_key"],
                        value["checkbox"].isChecked(),
                    )
                    if not value["checkbox"].isChecked():
                        skip_keys.update(value["sub_inputs"].keys())
                    continue

                # Handle field-level toggles within a section (active_list_key)
                # This is a group dict; record its active state
                active_list_key = value["active_list_key"]
                group_active_names.setdefault(active_list_key, set())
                group_displayed_names.setdefault(active_list_key, set()).add(
                    value["name"]
                )
                if active_list_key not in active_list_base:
                    active_list_base[active_list_key] = self._active_list_base(
                        active_list_key
                    )
                if value["checkbox"].isChecked():
                    group_active_names[active_list_key].add(value["name"])
                else:
                    # Group is unchecked; skip saving any of its sub-inputs
                    skip_keys.update(value["sub_inputs"].keys())

            # Handle depends_on for group results: if a group is hidden (driver doesn't
            # match), skip its sub-inputs to avoid clobbering the active group's data
            elif (
                isinstance(value, dict)
                and value.get("is_group_result")
                and "depends_on" in value
            ):
                depends_on = value.get("depends_on")
                if depends_on is not None:
                    driver_field_key = depends_on.get("field")
                    driver_value = depends_on.get("value")
                    if driver_field_key is not None and driver_value is not None:
                        # Look up the driver field's current value in settings_inputs
                        # (key is something like "restoration.denoising_options",
                        # driver key is "restoration.method")
                        section = key.rsplit(".", 1)[0]
                        driver_full_key = f"{section}.{driver_field_key}"
                        if driver_full_key in self.main_window.settings_inputs:
                            driver_widget = self.main_window.settings_inputs[
                                driver_full_key
                            ]
                            # Unwrap composite widget to get the real control
                            driver_control = unwrap_composite_widget(driver_widget)
                            if isinstance(driver_control, QComboBox):
                                current_val = driver_control.currentText()
                                # Check if the current value matches the dependency
                                is_active = (
                                    current_val in driver_value
                                    if isinstance(driver_value, (list, set, tuple))
                                    else current_val == driver_value
                                )
                                # If not active, skip this group's sub-inputs (below)
                                if is_active:
                                    shown_groups.append(value.get("sub_inputs", {}))
                                else:
                                    hidden_group_widgets |= group_widgets(value)

        # Register the widgets of the shown groups, then skip every key whose registered
        # widget is hidden. Groups may share keys (same toml_key and field name), so a
        # key is skipped only if the shown groups do not hold it.
        shown_group_inputs = {
            key: widget
            for sub_inputs in shown_groups
            for key, widget in sub_inputs.items()
            if id(widget) not in hidden_group_widgets
        }
        self.main_window.settings_inputs.update(shown_group_inputs)
        skip_keys.difference_update(shown_group_inputs)
        skip_keys.update(
            key
            for key, widget in self.main_window.settings_inputs.items()
            if id(widget) in hidden_group_widgets
        )

        # Second pass: save all regular values (non-group dicts),
        # skipping unchecked group sub-inputs.
        for key, value in self.main_window.settings_inputs.items():
            # Skip group result dicts (marked with is_group_result)
            if isinstance(value, dict) and value.get("is_group_result"):
                continue
            # Skip group dicts with checkboxes (already handled above)
            if isinstance(value, dict) and "checkbox" in value:
                continue
            # Skip path_map, int_rows, key_list, dataclass_group_map dicts
            # (handled below)
            if isinstance(value, dict) and (
                "path_map" in value
                or "number_map" in value
                or "int_rows" in value
                or "key_list" in value
                or "dataclass_group_map" in value
                or "dataclass_list" in value
            ):
                continue
            # Skip sub-inputs of unchecked groups
            if key in skip_keys:
                continue

            # Unwrap composite field widgets (wrapper widget containing type label +
            # help button) to extract the actual editable control (QLineEdit, QComboBox,
            # QCheckBox)
            value = unwrap_composite_widget(value)

            try:
                if isinstance(value, QLineEdit):
                    # Skip writing file/folder fields that are empty or still have the
                    # placeholder
                    if value.text() == NO_FILE_CHOSEN or value.text().strip() == "":
                        continue
                    # Check if this is a list field (tagged during widget creation)
                    if value.property("darsia_is_list"):
                        list_type = value.property("darsia_list_type")
                        parsed_value = _parse_list_text(value.text(), list_type)
                        self.set_value(self.main_window.config_dict, key, parsed_value)
                    else:
                        self.set_value(
                            self.main_window.config_dict,
                            key,
                            ast.literal_eval(value.text()),
                        )
                elif isinstance(value, QComboBox):
                    self.set_value(
                        self.main_window.config_dict, key, _combo_value(value)
                    )
                elif isinstance(value, QCheckBox):
                    self.set_value(self.main_window.config_dict, key, value.isChecked())
                elif isinstance(value, DiscreteSlider):
                    self.set_value(self.main_window.config_dict, key, value.value())
                elif isinstance(value, list):
                    if len(value) > 0:
                        if isinstance(value[0], QCheckBox):
                            self.set_value(
                                self.main_window.config_dict,
                                key,
                                [item.text() for item in value if item.isChecked()],
                            )
                        elif isinstance(value[0], QLineEdit):
                            self.set_value(
                                self.main_window.config_dict,
                                key,
                                [item.text() for item in value if item.text().strip()],
                            )
            except (ValueError, SyntaxError):
                if hasattr(value, "text"):
                    # Skip writing file/folder fields that are empty or still have
                    # the placeholder
                    if value.text() == NO_FILE_CHOSEN or value.text().strip() == "":
                        continue
                    self.set_value(self.main_window.config_dict, key, value.text())

        # Third pass: save path_map dicts (key -> value mappings)
        for key, value in self.main_window.settings_inputs.items():
            if isinstance(value, dict) and "path_map" in value:
                rows = value["rows"]
                result = {
                    k.text(): v.text()
                    for k, v in rows
                    if k.text().strip() and v.text().strip()
                }
                self.set_value(self.main_window.config_dict, key, result)

        # Third pass (b): save number_map dicts (key -> float mappings)
        for key, value in self.main_window.settings_inputs.items():
            if not (isinstance(value, dict) and "number_map" in value):
                continue
            result = {}
            for key_edit, value_edit in value["rows"]:
                key_text = key_edit.text().strip()
                value_text = value_edit.text().strip()
                if not key_text or not value_text:
                    continue
                try:
                    result[key_text] = float(value_text)
                except ValueError:
                    self.main_window.print_log(
                        f"Skipping invalid value '{value_text}' for {key} "
                        f"[{key_text}]: not a number."
                    )
            self.set_value(self.main_window.config_dict, key, result)

        # Fourth pass: parse int_rows editors. Non-pair → list[list[int]];
        # pair → dict[int, list[int]] (or flattened [section].<id>.labels sub-tables).
        for key, value in self.main_window.settings_inputs.items():
            if not (isinstance(value, dict) and "int_rows" in value):
                continue
            if not value.get("pair"):
                groups = []
                for edit in value["rows"]:
                    text = edit.text().strip()
                    if not text:
                        continue
                    tokens = [t for t in re.split(r"[,\s]+", text) if t]
                    try:
                        groups.append([int(t) for t in tokens])
                    except ValueError:
                        self.main_window.print_log(
                            f"Skipping invalid group '{text}' for {key}: not all-integer."
                        )
                self.set_value(self.main_window.config_dict, key, groups)
                continue

            result = {}
            for key_edit, value_edit in value["rows"]:
                key_text = key_edit.text().strip()
                value_text = value_edit.text().strip()
                if not key_text or not value_text:
                    continue
                tokens = [t for t in re.split(r"[,\s]+", value_text) if t]
                try:
                    result[int(key_text)] = [int(t) for t in tokens]
                except ValueError:
                    self.main_window.print_log(
                        f"Skipping invalid row '{key_text}: {value_text}' for {key}: "
                        "key and values must all be integers."
                    )
            if value.get("flatten_in_section"):
                section = value["section"]
                section_dict = self.main_window.config_dict.setdefault(section, {})
                # Drop id sub-tables removed in the GUI (has "labels", not in new result)
                stale_ids = [
                    k
                    for k, v in section_dict.items()
                    if isinstance(v, dict)
                    and "labels" in v
                    and k not in {str(i) for i in result}
                ]
                for k in stale_ids:
                    del section_dict[k]
                for facies_id, labels in result.items():
                    section_dict[str(facies_id)] = {"labels": labels}
            else:
                self.set_value(self.main_window.config_dict, key, result)

        # Fifth pass: parse key_list rows into list[str] (or a single str / None
        # when the field is max_rows==1). Empty selection writes None.
        for key, value in self.main_window.settings_inputs.items():
            if isinstance(value, dict) and "key_list" in value:
                result = self._key_list_value(value)
                if value.get("max_rows") == 1:
                    self.set_value(
                        self.main_window.config_dict, key, result[0] if result else None
                    )
                else:
                    self.set_value(
                        self.main_window.config_dict, key, result if result else None
                    )
        # Sixth pass: parse dataclass_group_map entries into list[dict]
        # (generic handler for group-box-per-entry collections).
        for key, value in self.main_window.settings_inputs.items():
            if isinstance(value, dict) and "dataclass_group_map" in value:
                result = []
                for entry_data in value["entries"]:
                    entry_name = entry_data["name_edit"].text().strip()
                    if not entry_name:
                        continue

                    entry_dict = {"name": entry_name}

                    # Extract values from each field widget
                    for field_name, field_widget in entry_data["fields"].items():
                        field_schema = entry_data["field_schemas"][field_name]
                        field_type = field_schema.get("type")
                        field_default = field_schema.get("default")

                        # Handle nested group results (dataclass fields)
                        if isinstance(field_widget, dict) and field_widget.get(
                            "is_group_result"
                        ):
                            nested_dict = {}
                            # Self-toggle checkbox (active_bool_key mechanism): the bool
                            # field driving the group's checkable title is hidden from
                            # sub_inputs by design (see dataclass_introspection.py's
                            # "hidden" skip), so it must be read directly off the
                            # checkbox, same as the top-level pass does for
                            # active_bool_key groups. Without this, checking/unchecking
                            # such a box (e.g. Segmentation's "Activate value labels")
                            # is silently discarded on every save.
                            bool_key = field_widget.get("bool_key")
                            checkbox = field_widget.get("checkbox")
                            if bool_key and checkbox is not None:
                                nested_dict[bool_key.rsplit(".", 1)[-1]] = (
                                    checkbox.isChecked()
                                )
                            # Recursively extract nested group's sub_inputs
                            for sub_key, sub_widget in field_widget.get(
                                "sub_inputs", {}
                            ).items():
                                # Extract the sub-field value using the same logic as scalars
                                sub_unwrapped = unwrap_composite_widget(sub_widget)
                                sub_schema = None
                                # Try to find the schema for this sub-field
                                for fs in field_schema.get("fields", []):
                                    if (
                                        fs["key"].split(".", 1)[-1]
                                        == sub_key.split(".", 1)[-1]
                                    ):
                                        sub_schema = fs
                                        break
                                sub_default = (
                                    sub_schema.get("default") if sub_schema else None
                                )

                                if isinstance(sub_unwrapped, QCheckBox):
                                    val = sub_unwrapped.isChecked()
                                    # Omit only if equal to default (matches
                                    # QComboBox/QLineEdit handling below); "only if
                                    # True" would silently revert a default-True field
                                    # to True whenever unchecked.
                                    if val != bool(sub_default):
                                        nested_dict[sub_key.split(".", 1)[-1]] = val
                                elif isinstance(sub_unwrapped, QComboBox):
                                    val = sub_unwrapped.currentText().strip()
                                    if val and val != sub_default:
                                        nested_dict[sub_key.split(".", 1)[-1]] = val
                                elif isinstance(sub_unwrapped, QLineEdit):
                                    val = sub_unwrapped.text().strip()
                                    if val and val != sub_default:
                                        nested_dict[sub_key.split(".", 1)[-1]] = val
                            if nested_dict:
                                entry_dict[field_name] = nested_dict
                            continue

                        # Handle multi-row key-list fields
                        if (
                            isinstance(field_widget, dict)
                            and "key_list" in field_widget
                        ):
                            result_list = self._key_list_value(field_widget)
                            if result_list:
                                entry_dict[field_name] = result_list
                            continue

                        # Unwrap composite widget to get the real control
                        unwrapped_widget = unwrap_composite_widget(field_widget)

                        # Extract value based on widget type
                        extracted_value = None
                        should_include = False

                        if isinstance(unwrapped_widget, QCheckBox):
                            extracted_value = unwrapped_widget.isChecked()
                            # Omit if equals default (matches QComboBox/QLineEdit
                            # below); "only if True" would silently revert a
                            # default-True field to True whenever unchecked.
                            should_include = extracted_value != bool(field_default)
                        elif isinstance(unwrapped_widget, QComboBox):
                            text_value = unwrapped_widget.currentText().strip()
                            if text_value:
                                extracted_value = text_value
                                # Int fields with a dropdown (e.g. reference label)
                                # are stored as numbers, not as their text
                                if field_type == "int":
                                    try:
                                        extracted_value = int(text_value)
                                    except ValueError:
                                        pass
                                # Required fields are always written, even when the
                                # selected/typed value equals the schema default (see
                                # the "time" branch above for the same issue/fix).
                                should_include = field_schema.get("required") or (
                                    extracted_value != field_default
                                )
                        elif isinstance(unwrapped_widget, QLineEdit):
                            text_value = unwrapped_widget.text().strip()
                            if text_value:
                                # Special handling for numeric fields
                                # (dpi, quality, compression)
                                if field_type == "int":
                                    try:
                                        extracted_value = int(text_value)
                                        # Omit if equals default
                                        should_include = (
                                            extracted_value != field_default
                                        )
                                    except ValueError:
                                        pass
                                elif field_type == "list":
                                    # Parse list fields with per-element-type coercion
                                    try:
                                        list_type = field_schema.get("list_type")
                                        extracted_value = _parse_list_text(
                                            text_value, list_type
                                        )
                                        should_include = (
                                            extracted_value != field_default
                                        )
                                    except (ValueError, SyntaxError):
                                        pass
                                elif field_type == "time":
                                    # Time fields: normalize and store as canonical string.
                                    # Required fields are always written, even when the
                                    # entered value equals the schema default (e.g. a
                                    # start time of "00:00:00") — omitting it here would
                                    # silently drop a value the user explicitly set.
                                    try:
                                        from darsia.presets.workflows.config.utils import (
                                            _normalize_time_string,
                                        )

                                        extracted_value = _normalize_time_string(
                                            text_value
                                        )
                                        should_include = field_schema.get(
                                            "required"
                                        ) or (extracted_value != field_default)
                                    except (ValueError, AssertionError):
                                        pass
                                else:
                                    # String fields: store as string. Required fields are
                                    # always written, even when the entered value equals
                                    # the schema default — omitting it here would silently
                                    # drop a value the user explicitly set (see the "time"
                                    # branch above for the same issue/fix).
                                    extracted_value = text_value
                                    should_include = field_schema.get("required") or (
                                        extracted_value != field_default
                                    )

                        if should_include and extracted_value is not None:
                            entry_dict[field_name] = extracted_value

                    result.append(entry_dict)

                # Write result based on whether this is array-of-tables TOML
                array_key = value.get("array_key")
                if array_key:
                    # Write to array-of-tables style (e.g. [[format]], [[roi]])
                    self.main_window.config_dict[array_key] = result
                else:
                    # Write to array-of-tables style with embedded "name" (default) —
                    # matches the read-side list-to-dict conversion above and consumer
                    # loaders (e.g. AnalysisSegmentationConfig, AnalysisFingersConfig)
                    # which require [[<key>]] entries with a "name" field.
                    self.set_value(self.main_window.config_dict, key, result)

        # Sixth pass (b): ordered lists of dataclass entries (array of tables). The
        # keys of an older single-entry form are removed. A list inside an unchecked
        # section keeps its stored value, as the other fields of the section.
        for key, value in list(self.main_window.settings_inputs.items()):
            if not (isinstance(value, dict) and "dataclass_list" in value):
                continue
            if key in skip_keys:
                continue
            entries = [
                self._dataclass_list_entry_value(entry) for entry in value["entries"]
            ]
            self.set_value(self.main_window.config_dict, key, entries)
            parent = self.get_value(self.main_window.config_dict, value["parent_key"])
            if isinstance(parent, dict):
                for single_key in value["single_entry_keys"]:
                    parent.pop(single_key, None)

        # Seventh pass: write all active lists. Only the displayed groups are updated;
        # an absent list stays absent if the displayed groups did not change it.
        for active_list_key, checked in group_active_names.items():
            base, was_absent = active_list_base[active_list_key]
            names = (base - group_displayed_names[active_list_key]) | checked
            if was_absent and names == base:
                continue
            self.set_value(self.main_window.config_dict, active_list_key, sorted(names))

    def _active_list_base(self, active_list_key: str) -> tuple[set[str], bool]:
        """Active names of an active list before a sync, and whether it was absent.

        An absent list means every sub-table present in the section is active (the
        same rule the group checkboxes use when rendering).
        """
        stored = self.get_value(self.main_window.config_dict, active_list_key)
        if isinstance(stored, list):
            return set(stored), False
        section = self.get_value(
            self.main_window.config_dict, active_list_key.rsplit(".", 1)[0]
        )
        if not isinstance(section, dict):
            return set(), True
        return {name for name, sub in section.items() if isinstance(sub, dict)}, True

    def refresh_current_view(self):
        """Refresh the currently-displayed settings tab/view, preserving tab index.

        Replays the last-shown view (full settings or filtered action view) and
        restores the tab index so the user stays on the same tab. Called after
        config_dict mutations to reflect those changes on screen (e.g., by Load
        button or Save).
        """
        if not self.main_window._last_settings_view:
            return

        from PySide6.QtWidgets import QTabWidget

        # Capture the currently active tab index before rebuild
        current_tab_index = None
        if self.main_window.settings_layout.count() > 0:
            widget = self.main_window.settings_layout.itemAt(0).widget()
            if isinstance(widget, QTabWidget):
                current_tab_index = widget.currentIndex()

        # Replay the last view to refresh
        if self.main_window._last_settings_view[0] == "full":
            self.display_full_settings()
        elif self.main_window._last_settings_view[0] == "sections":
            self.display_sections(self.main_window._last_settings_view[1])
        elif self.main_window._last_settings_view[0] == "action":
            _, action, checked_ids = self.main_window._last_settings_view
            self.display_settings(action, checked_ids)

        # Restore the tab index if possible
        if current_tab_index is not None:
            widget = self.main_window.settings_layout.itemAt(0).widget()
            if isinstance(widget, QTabWidget):
                if 0 <= current_tab_index < widget.count():
                    widget.setCurrentIndex(current_tab_index)

    def save_settings(self):
        """Save the current settings to the loaded config file."""
        import toml

        self._sync_settings_inputs_to_config_dict()

        if self.main_window.config_file != "":
            with open(self.main_window.config_file, "w") as f:
                toml.dump(self.main_window.config_dict, f)
            self.main_window.print_log(
                f"Settings saved to {self.main_window.config_file}"
            )

            # Refresh the currently-displayed settings panel if one is open, so
            # newly added registry entries immediately appear in dropdowns etc.
            # This also applies a changed [physics] fluid to the shown fields.
            self.refresh_current_view()
        else:
            self.main_window.print_log(
                "Settings not saved, please choose a config file"
            )

    def _filter_settings_by_fluid(self, settings_by_section):
        """Drop settings that do not apply to the configured `[physics] fluid`.

        A setting declares its fluids by the dataclass metadata `fluids` (default: all
        fluids). A setting that has a value in the config stays visible, so an invalid
        entry (e.g. a gas constraint in a tracer config) can still be seen and removed.
        Hidden settings keep their values in config_dict, since only widgets are synced.
        """
        from .fluid import current_fluid, is_visible_for_fluid

        config_dict = self.main_window.config_dict
        fluid = current_fluid(config_dict)

        def keep(setting):
            if is_visible_for_fluid(setting, fluid):
                return True
            value = self.get_value(config_dict, setting.get("key", ""))
            return value not in (None, "", [], {})

        def filter_list(settings_list):
            kept = []
            for setting in settings_list:
                if not keep(setting):
                    continue
                if isinstance(setting.get("fields"), list):
                    setting = {**setting, "fields": filter_list(setting["fields"])}
                kept.append(setting)
            return kept

        return {
            section: filter_list(settings_list)
            for section, settings_list in settings_by_section.items()
        }

    def _render_settings_tabs(self, settings_by_section):
        """Render settings_by_section dict into tabbed layout.

        Clears settings_layout and builds QTabWidget with one tab per section,
        populating form inputs via settings_factory.build_tab_form.
        Shared with both display_settings and display_full_settings.
        """
        from PySide6.QtWidgets import QLabel, QTabWidget, QVBoxLayout

        # Flush any pending edits into config_dict before the widgets holding
        # them are destroyed below, so switching tabs never silently drops
        # unsaved changes (e.g. newly added registry rows).
        # BUT: if settings_inputs is empty (cleared by load_config or
        # apply_partial_preset because config_dict was just replaced), skip the sync
        # to avoid overwriting freshly-loaded config values with stale widget values.
        if self.main_window.settings_inputs:
            self._sync_settings_inputs_to_config_dict()

        while self.main_window.settings_layout.count():
            child = self.main_window.settings_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self.main_window.settings_inputs = {}

        settings_by_section = self._filter_settings_by_fluid(settings_by_section)

        # If no sections, add a message and return
        if not settings_by_section:
            self.main_window.settings_layout.addWidget(QLabel("No settings available"))
            self.main_window.settings_layout.addStretch()
            return

        # Create a tabbed interface with one tab per section
        tabs = QTabWidget()

        section_titles = {
            "registry": "Data registry",
            "format_registry": "Format registry",
            "roi": "Roi registry",
            "color": "Color registry",
        }

        # Iterate through sections in order (dict preserves insertion order in Python 3.7+)
        for section, settings_list in settings_by_section.items():
            # Create a scroll area and container for this section's fields
            tab_container = QWidget()
            tab_form = QFormLayout(tab_container)
            tab_form.setContentsMargins(8, 8, 8, 8)  # Padding on all sides

            # If this is a loadable flat section, add a Load button as the first row
            if section in SECTION_LOADABLE:
                loadable_type = SECTION_LOADABLE[section]

                def on_apply_section(_name, preset_dict, section=section):
                    self.main_window.config_controller.apply_partial_preset(
                        section, preset_dict
                    )

                setting_dict = {"loadable": loadable_type}
                load_button = self._create_load_button(setting_dict, on_apply_section)
                if load_button:
                    load_button_wrapper = QHBoxLayout()
                    load_button_wrapper.addWidget(load_button)
                    load_button_wrapper.addStretch()
                    load_button_wrapper.setContentsMargins(0, 0, 0, 0)
                    load_button_wrapper_widget = QWidget()
                    load_button_wrapper_widget.setLayout(load_button_wrapper)
                    tab_form.addRow(load_button_wrapper_widget)

            # Create form_context for multi_file/path_map dynamic row insertion
            form_context = {"form": tab_form}

            # Build rows in the form, handling grouping via group_name metadata
            self.build_tab_form(tab_form, settings_list, form_context=form_context)

            # Add stretch at the end of the section (QFormLayout doesn't auto-stretch rows)
            tab_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
            # Push content to top by adding a stretch row at the end
            tab_form.addItem(QVBoxLayout())

            # Add this section as a tab using the section_titles map
            tab_title = section_titles.get(section, section.replace("_", " ").title())
            tabs.addTab(tab_container, tab_title)

        self.main_window.settings_layout.addWidget(tabs)
        self.main_window.settings_layout.addStretch()

    def display_settings(self, action, checked_ids):
        """Display the relevant settings based on the action being used."""
        self.main_window._last_settings_view = ("action", action, checked_ids)
        relevant_settings = self.get_relevant_settings(action, checked_ids)
        self._render_settings_tabs(relevant_settings)

    def display_full_settings(self):
        """Display all fixed-schema sections in the settings panel."""
        self.main_window._last_settings_view = ("full",)
        all_settings = self.get_all_settings()
        self._render_settings_tabs(all_settings)

    def display_sections(self, sections):
        """Display only the given fixed-schema sections (e.g. one registry)."""
        sections = tuple(sections)
        self.main_window._last_settings_view = ("sections", sections)
        settings_by_section = {}
        for section in sections:
            section_fields = get_section_fields(section)
            if section_fields is None:
                self.main_window.print_log(
                    f"No dataclass found for section '{section}'"
                )
                continue
            settings_by_section[section] = section_fields
        self._render_settings_tabs(settings_by_section)
