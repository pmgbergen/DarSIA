"""Central registry of help text for sidebar items, organized by category."""

HELP_TEXT_SETUP = {
    "depth": (
        "Create the depth map of the rig: a constant depth, or measurements "
        "interpolated onto the rig."
    ),
    "segmentation": "Segment colored images to identify fluid phases and interfaces.",
    "facies": "Define and configure geological layers (facies) for analysis.",
    "rig": "Initialize experimental rig geometry and hardware parameters.",
    "image_porosity": (
        "Mark the pixels of the baseline that show the usual colour of their "
        "facies (image porosity), after the rig setup."
    ),
    "all": "Execute all setup steps in sequence.",
    "show_plots": "Display visualization plots during setup execution.",
}

HELP_TEXT_PREPROCESSING = {
    "protocols": "Configure imaging protocols, timing, and data collection schedules.",
    "experiment_start": (
        "Store the start of the experiment, and the injection protocol, again from "
        "the protocol files as they are, after changing the rule or its inputs; no "
        "protocol file of yours is overwritten. The protocol setup stores them as "
        "well."
    ),
    "crop": (
        "Interactively select the four corners of the FluidFlower region "
        "for crop correction using matplotlib point-picker."
    ),
    "all": (
        "Generate protocol CSV files (not crop correction, which is always "
        "interactive and opt-in)."
    ),
    "show_plots": "Display visualization plots during preprocessing execution.",
}

HELP_TEXT_REGISTRY = {
    "data": "Named image selections (folders, times) that the steps refer to.",
    "format": "Named export formats (file type, colormap, value range) for results.",
    "roi": "Named regions of interest for calibration, analysis and helpers.",
    "color": "Color embeddings (color paths) and their key colors per label.",
}

HELP_TEXT_CALIBRATION = {
    "color": "Calibrate color paths for RGB image analysis using color targets.",
    "mass": (
        "Calibrate the interpretation of the color path (color to signal to fields). "
        "Anchored on the injected mass for CO₂ and the injected volume for tracer."
    ),
    "default_mass": "Set default interpretation parameters for analysis.",
    "delete": "Remove all existing calibration data (cannot be undone).",
    "reset": "Reset the interpretation calibration to default values.",
    "show": "Display calibration plots and verification figures.",
}

HELP_TEXT_ANALYSIS = {
    "cropping": "Crop images to region of interest for focused analysis.",
    "segmentation": "Segment images to identify and map fluid phases.",
    "fingers": "Analyze viscous fingering features at fluid interfaces.",
    "mass": (
        "Dense per-pixel field maps of the configured interpretation (concentration, "
        "saturation, mass density) and their integrals (volume, mass)."
    ),
    "volume": "Calculate volume metrics from segmented phases.",
    "thresholding": "Apply intensity thresholding for phase separation.",
    "show": "Display analysis results and plots.",
}

HELP_TEXT_HELPER = {
    "color": "Helper tool for color embedding and analysis.",
    "roi": "Define and manage regions of interest for analysis.",
    "roi_viewer": "Visualize and inspect defined regions of interest.",
    "results": "Read and display analysis results.",
    "show": "Display helper tool plots.",
}

HELP_TEXT_UTILS = {
    "build_media": "Create time-series MP4/GIF media from image sequence.",
    "download_data": "Download and cache experimental data locally.",
    "export_calibration": "Export calibration settings to a shareable bundle.",
    "import_calibration": "Import calibration from an external bundle file.",
}

HELP_TEXT_COMPARISON = {
    "events": "Determine earliest occurrence times of configured events across runs.",
    "wasserstein_compute": "Compute Wasserstein (W1) distances over time between runs.",
    "wasserstein_assemble": "Assemble computed Wasserstein distance results across runs.",
}

# Mapping of action -> help text dictionary
_HELP_TEXT_BY_ACTION = {
    "setup": HELP_TEXT_SETUP,
    "preprocessing": HELP_TEXT_PREPROCESSING,
    "registry": HELP_TEXT_REGISTRY,
    "calibration": HELP_TEXT_CALIBRATION,
    "analysis": HELP_TEXT_ANALYSIS,
    "helper": HELP_TEXT_HELPER,
    "utils": HELP_TEXT_UTILS,
    "comparison": HELP_TEXT_COMPARISON,
}


def get_help_text(action: str, checkbox_id: str, label: str = "") -> str:
    """Get help text for a checkbox_id within a category, with fallback to placeholder.

    Parameters
    ----------
    action : str
        The category/action (e.g. "setup", "preprocessing", "calibration").
    checkbox_id : str
        The checkbox identifier key.
    label : str
        Fallback label if no text found in registry.

    Returns
    -------
        Help text string, or a placeholder if not found.
    """
    help_dict = _HELP_TEXT_BY_ACTION.get(action, {})
    return help_dict.get(checkbox_id, f"Help for {label}. TBC")
