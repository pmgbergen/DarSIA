"""Registry mapping GUI checkbox IDs to their required config sections.

Each leaf entry points to a workflow entry-point function decorated with
@required_sections(...). The decorator is the single source of truth for what
sections that function requires.

Composite entries are lists of other (action, checkbox_id) keys whose sections should
be unioned together.
"""

import logging

logger = logging.getLogger(__name__)

# Mapping: (action, checkbox_id) -> (module_path, function_name) | list[(action, checkbox_id)]
#
# Leaf entries: (module_path, function_name) — resolves a function decorated with
#   @required_sections(...)
# Composite entries: list of (action, checkbox_id) keys — union of those checkboxes'
#   sections (in order, deduplicated)
CHECKBOX_TO_SECTIONS = {
    # Preprocessing leaf mappings — protocols, the start of the experiment, crop.
    ("preprocessing", "protocols"): (
        "darsia.presets.workflows.setup.setup_protocols",
        "setup_imaging_protocol",
    ),
    ("preprocessing", "experiment_start"): (
        "darsia.presets.workflows.setup.setup_protocols",
        "setup_experiment_start",
    ),
    ("preprocessing", "crop"): (
        "darsia.presets.workflows.setup.setup_crop",
        "setup_crop_correction",
    ),
    # Setup composite mapping - full setup
    ("setup", "all"): [
        ("setup", "depth"),
        ("setup", "segmentation"),
        ("setup", "facies"),
        ("setup", "rig"),
        ("setup", "image_porosity"),
    ],
    # Setup leaf mappings — individual steps
    ("setup", "rig"): (
        "darsia.presets.workflows.setup.setup_rig",
        "setup_rig",
    ),
    ("setup", "image_porosity"): (
        "darsia.presets.workflows.setup.setup_image_porosity",
        "setup_image_porosity",
    ),
    ("setup", "depth"): (
        "darsia.presets.workflows.setup.setup_depth",
        "setup_depth_map",
    ),
    ("setup", "segmentation"): (
        "darsia.presets.workflows.setup.setup_labeling",
        "segment_colored_image",
    ),
    ("setup", "facies"): (
        "darsia.presets.workflows.setup.setup_facies",
        "setup_facies",
    ),
    # Calibration leaf mappings
    ("calibration", "color"): (
        "darsia.presets.workflows.calibration.calibration_color_paths",
        "calibration_color_paths_from_context",
    ),
    ("calibration", "mass"): (
        "darsia.presets.workflows.calibration.calibration_color_to_mass_analysis",
        "calibration_color_to_mass_analysis_from_context",
    ),
    # Analysis leaf mappings — each mode has its own entry point with per-mode sections
    ("analysis", "cropping"): (
        "darsia.presets.workflows.analysis.analysis_context",
        "analysis_cropping_entry",
    ),
    ("analysis", "fingers"): (
        "darsia.presets.workflows.analysis.analysis_context",
        "analysis_fingers_entry",
    ),
    ("analysis", "mass"): (
        "darsia.presets.workflows.analysis.analysis_context",
        "analysis_mass_entry",
    ),
    ("analysis", "segmentation"): (
        "darsia.presets.workflows.analysis.analysis_context",
        "analysis_segmentation_entry",
    ),
    ("analysis", "thresholding"): (
        "darsia.presets.workflows.analysis.analysis_context",
        "analysis_thresholding_entry",
    ),
    ("analysis", "volume"): (
        "darsia.presets.workflows.analysis.analysis_context",
        "analysis_volume_entry",
    ),
    # Helper leaf mappings — each helper action has its own entry point with
    # per-action sections
    ("helper", "color"): (
        "darsia.presets.workflows.helper.helper_color",
        "helper_color",
    ),
    ("helper", "roi"): (
        "darsia.presets.workflows.helper.helper_roi",
        "helper_roi",
    ),
    ("helper", "roi_viewer"): (
        "darsia.presets.workflows.helper.helper_roi_viewer",
        "helper_roi_viewer",
    ),
    ("helper", "results"): (
        "darsia.presets.workflows.helper.helper_result_reader",
        "helper_result_reader",
    ),
    # Comparison leaf mappings
    ("comparison", "events"): (
        "darsia.presets.workflows.comparison.comparison_events",
        "comparison_events",
    ),
    ("comparison", "wasserstein_compute"): (
        "darsia.presets.workflows.comparison.comparison_wasserstein",
        "comparison_wasserstein",
    ),
    ("comparison", "wasserstein_assemble"): (
        "darsia.presets.workflows.comparison.comparison_wasserstein",
        "comparison_wasserstein",
    ),
    # Utils leaf mappings
    ("utils", "build_media"): (
        "darsia.presets.workflows.utils.utils_media",
        "build_media",
    ),
    ("utils", "download_data"): (
        "darsia.presets.workflows.utils.utils_download",
        "download_data",
    ),
    ("utils", "export_calibration"): (
        "darsia.presets.workflows.utils.calibration_bundle",
        "export_calibration_bundle",
    ),
    ("utils", "import_calibration"): (
        "darsia.presets.workflows.utils.calibration_bundle",
        "import_calibration_bundle",
    ),
}

# Tab visibility override: limit which sections are shown for specific workflows.
# If a (action, checkbox_id) key is absent, all required sections are shown.
# Used for workflows where some required sections are always pre-populated by
# an earlier step (e.g., Setup) and would just add visual clutter here. An entry
# "<section>.<part>" shows only that part of the section (see SECTION_PARTS in
# dataclass_introspection).
TAB_VISIBILITY = {
    # Preprocessing
    ("preprocessing", "protocols"): ("data", "protocols"),
    ("preprocessing", "experiment_start"): ("protocols.experiment_start",),
    ("preprocessing", "crop"): ("rig", "corrections", "options"),
    # Setup > Full setup
    ("setup", "all"): (
        "rig",
        "depth",
        "labeling",
        "facies",
        "image_porosity",
        "corrections",
        "options",
    ),
    # Setup > Single steps
    ("setup", "depth"): ("depth", "options"),
    ("setup", "segmentation"): ("labeling", "options"),
    ("setup", "facies"): ("facies", "options"),
    ("setup", "rig"): ("rig", "corrections", "image_porosity", "options"),
    ("setup", "image_porosity"): ("image_porosity", "options"),
    # Calibration > Color & Mass. The color registry is edited under the Registry
    # sidebar category; it is only force-shown here while it is still missing.
    ("calibration", "color"): ("calibration", "options"),
    ("calibration", "mass"): ("calibration", "options"),
    # Analysis
    ("analysis", "cropping"): ("analysis", "options"),
    ("analysis", "fingers"): ("analysis", "options"),
    ("analysis", "mass"): ("analysis", "options"),
    ("analysis", "segmentation"): ("analysis", "options"),
    ("analysis", "thresholding"): ("analysis", "options"),
    ("analysis", "volume"): ("analysis", "options"),
    # Helper
    ("helper", "color"): ("helper", "options"),
    ("helper", "roi"): ("helper", "options"),
    ("helper", "roi_viewer"): ("helper", "options"),
    ("helper", "results"): ("helper", "options"),
    # Comparison
    ("comparison", "events"): ("events",),
    ("comparison", "wasserstein_compute"): ("wasserstein",),
    ("comparison", "wasserstein_assemble"): ("wasserstein",),
    # Utils — "workflow_utils" is force-included here (not part of either
    # calibration-bundle function's @required_sections, since the bundle
    # path is GUI-only plumbing passed in as an argument) so the bundle-path
    # file choosers actually appear.
    ("utils", "build_media"): ("protocols", "video"),
    ("utils", "download_data"): ("download",),
    ("utils", "export_calibration"): ("data", "workflow_utils"),
    ("utils", "import_calibration"): ("data", "workflow_utils"),
}


def get_required_sections(action: str, checkbox_id: str) -> tuple[str, ...] | None:
    """Get the required config sections for a checkbox.

    Handles both leaf entries (decorated functions) and composite entries (recursively
    resolve a list of other checkbox IDs and union their sections).

    Parameters
    ----------
    action : str
        Workflow action (setup, calibration, analysis).
    checkbox_id : str
        Checkbox ID (e.g., depth, color, fingers).

    Returns
    -------
        Tuple of section names, or None if checkbox is not registered.

    Raises
    ------
    ValueError
        If a registered function is missing the @required_sections
        decorator or if the decorator is misconfigured.
    """
    key = (action, checkbox_id)

    if key not in CHECKBOX_TO_SECTIONS:
        return None

    entry = CHECKBOX_TO_SECTIONS[key]

    # Composite entry: list of other (action, checkbox_id) keys
    if isinstance(entry, list):
        all_sections = []
        seen = set()
        for sub_action, sub_id in entry:
            sub_sections = get_required_sections(sub_action, sub_id)
            if sub_sections:
                for section in sub_sections:
                    if section not in seen:
                        all_sections.append(section)
                        seen.add(section)
        return tuple(all_sections) if all_sections else None

    # Leaf entry: (module_path, function_name) — get sections from decorated function
    module_path, function_name = entry
    try:
        import importlib

        from darsia.presets.workflows.config.sections import gui_display_sections

        module = importlib.import_module(module_path)
        func = getattr(module, function_name, None)
        if func is None:
            raise ValueError(f"Function {function_name} not found in {module_path}")
        sections = gui_display_sections(func)
        return sections
    except (ImportError, AttributeError, ValueError) as e:
        # Re-raise ValueError as-is (includes missing decorator), wrap others
        if isinstance(e, ValueError):
            raise
        raise ValueError(f"Error loading sections for {action}.{checkbox_id}: {e}")


def _is_section_satisfied(config_dict: dict, section: str) -> bool:
    """Check whether a section already has a non-empty value in the GUI's
    TOML-parsed config dict.

    Parameters
    ----------
    config_dict : dict
        The GUI's raw config dict (main_window.config_dict).
    section : str
        Section name (e.g., "rig", "calibration.color").

    Returns
    -------
        True if the section key path resolves to a non-empty dict or value;
        False otherwise.
    """
    if not isinstance(config_dict, dict):
        return False
    try:
        value = config_dict
        for key in section.split("."):
            if not isinstance(value, dict) or key not in value:
                return False
            value = value[key]
        # Section is satisfied if the final value is non-empty dict or non-None
        return bool(value) if isinstance(value, dict) else value is not None
    except Exception as e:
        logger.debug(f"Error checking section {section}: {e}")
        return False


def filter_visible_sections(
    action: str,
    checkbox_id: str,
    required_sections: tuple[str, ...],
    config_dict: dict,
) -> tuple[str, ...]:
    """Filter visible sections based on customization, force-showing unmet ones.

    Ensures no required section is hidden if it's not yet satisfied in the
    config. When TAB_VISIBILITY is defined, its tuple order determines display
    order; only displays sections listed in TAB_VISIBILITY unless they are
    currently unsatisfied (missing/empty). A listed part of a section
    ("<section>.<part>") replaces the whole section once it is satisfied.

    Parameters
    ----------
    action : str
        Workflow action (e.g., "calibration").
    checkbox_id : str
        Checkbox ID (e.g., "color").
    required_sections : tuple[str, ...]
        Tuple of required sections from the decorator.
    config_dict : dict
        The GUI's raw TOML-parsed config dict
        (main_window.config_dict).

    Returns
    -------
        Filtered tuple of section names to display (always includes unmet ones).
        Order follows TAB_VISIBILITY's declared sequence (if set).
    """
    wanted = TAB_VISIBILITY.get((action, checkbox_id))

    # No customization for this action/checkbox; show all required sections
    if wanted is None:
        return required_sections

    wanted_bases = {entry.split(".")[0] for entry in wanted}

    def _include(section: str) -> bool:
        base = section.split(".")[0]
        return base in wanted_bases or not _is_section_satisfied(config_dict, section)

    visible: list[str] = []
    seen: set[str] = set()

    # Pass 1: order by `wanted`'s declared sequence, matching sections by base. A
    # dotted entry (e.g. "protocols.experiment_start") shows only that part of a
    # required section, once the section is satisfied.
    for entry in wanted:
        base = entry.split(".")[0]
        for section in required_sections:
            section_base = section.split(".")[0]
            if section_base == base and section not in seen and _include(section):
                narrow = (
                    entry != base
                    and section == base
                    and _is_section_satisfied(config_dict, section)
                )
                visible.append(entry if narrow else section)
                seen.add(section)

    # Pass 2: append any remaining sections not yet added (preserve original order)
    for section in required_sections:
        if section not in seen and _include(section):
            visible.append(section)
            seen.add(section)

    return tuple(visible)
