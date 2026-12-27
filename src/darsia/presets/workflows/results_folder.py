"""Layout of the analysis results, and results-folder helpers for workflow GUIs.

The analyses write to standard folders below `[data].results`; they are defined here
only (see "Standard layout"), and writers, readers and GUI suggestions use these
functions instead of building the paths themselves.

Also pure, framework-independent logic shared by GUI frontends (e.g. the Qt GUI
under ``darsia.gui``) for inferring a workflow run's results folder and
opening it in the OS file explorer.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

# ! ---- STANDARD LAYOUT OF THE ANALYSIS RESULTS ----

ANALYSIS_FOLDERS = ("cropping", "segmentation", "thresholding", "fingers")
"""Analyses with one output folder of their name."""

INTEGRATED_MASS = "integrated_mass"
"""Integrated values of the field maps (mass) analysis."""
INTEGRATED_VOLUME = "integrated_volume"
"""Integrated volumes of the volume analysis."""
THRESHOLDING_EXTENT = "thresholding_extent"
"""Extents of the thresholding analysis."""

DEFAULT_MASS_FORMATS = ["npz", "jpg"]
"""Export formats of the mass analysis if `[analysis.mass] formats` is not set."""

VOLUME_FIELDS = ("saturation_g", "concentration_aq")
"""Fields written by the volume analysis (as field map folders)."""

PRESSURE_TEMPERATURE = "pressure_temperature"
"""Pressure/temperature protocol as used by the analyses."""
INJECTION = "injection"
"""Injection protocol as used by the analyses."""


def analysis_folder(results: Path, name: str) -> Path:
    """Output folder of an analysis with a folder of its own.

    Parameters
    ----------
    results : Path
        The results folder (`[data].results`).
    name : str
        One of `ANALYSIS_FOLDERS`.

    Returns
    -------
    Path
        `<results>/<name>`.

    """
    if name not in ANALYSIS_FOLDERS:
        raise ValueError(f"No standard folder for analysis '{name}'.")
    return Path(results) / name


def field_map_folder(results: Path, mode: str) -> Path:
    """Folder of a field map: an export mode of the mass analysis (e.g. `mass`,
    `rescaled_saturation_g`) or a field of the volume analysis.

    Images are written to `<field map folder>/<format name>/`.

    Parameters
    ----------
    results : Path
        The results folder (`[data].results`).
    mode : str
        Export mode or field.

    Returns
    -------
    Path
        `<results>/<mode>`.

    """
    return Path(results) / mode


def sparse_data_csv(results: Path, name: str) -> Path:
    """Table of integrated values, e.g. `INTEGRATED_MASS`.

    Parameters
    ----------
    results : Path
        The results folder (`[data].results`).
    name : str
        Name of the table without suffix.

    Returns
    -------
    Path
        `<results>/sparse_data/<name>.csv`.

    """
    return Path(results) / "sparse_data" / f"{name}.csv"


def image_porosity_root(results: Path) -> Path:
    """Folder of the setup step "Image porosity".

    Parameters
    ----------
    results : Path
        The results folder (`[data].results`).

    Returns
    -------
    Path
        `<results>/setup/image_porosity`.

    """
    return Path(results) / "setup" / "image_porosity"


def image_porosity_folder(results: Path, method: str) -> Path:
    """Folder of the image porosity of one detection method.

    Each method has its own folder, so maps of several methods can be kept.

    Parameters
    ----------
    results : Path
        The results folder (`[data].results`).
    method : str
        Method (`[image_porosity] method`, e.g. `"none"`, `"kmeans"`).

    Returns
    -------
    Path
        `<results>/setup/image_porosity/<method>`.

    """
    return image_porosity_root(results) / method


def protocol_csv(results: Path, name: str) -> Path:
    """Protocol as used by the analyses, e.g. `PRESSURE_TEMPERATURE`.

    The protocol setup stores it from the inputs in `[protocols]` (constant values
    or a file of the user); the analyses read only this file.

    Parameters
    ----------
    results : Path
        The results folder (`[data].results`).
    name : str
        Name of the protocol without suffix.

    Returns
    -------
    Path
        `<results>/setup/protocols/<name>.csv`.

    """
    return Path(results) / "setup" / "protocols" / f"{name}.csv"


def experiment_json(results: Path) -> Path:
    """Start of the experiment, as stored by the protocol setup.

    The file holds the start (`"start"`, an ISO date) and the rule that chose it
    (`"defined_by"`). Relative times count from this start: `[[data_interval]]` and
    the `time` of images and results.

    Parameters
    ----------
    results : Path
        The results folder (`[data].results`).

    Returns
    -------
    Path
        `<results>/setup/protocols/experiment.json`.

    """
    return Path(results) / "setup" / "protocols" / "experiment.json"


# ! ---- GUI HELPERS ----

_ANALYSIS_MODE_ACTIONS = {
    "cropping",
    "segmentation",
    "mass",
    "volume",
    "fingers",
    "thresholding",
}


def _load_workflow_config(config_path: Path) -> dict[str, Any]:
    """Load a workflow TOML config file."""
    return tomllib.loads(config_path.read_text())


def _results_folder_from_merged_config(merged: dict[str, Any]) -> Path | None:
    """Extract configured [data].results folder from merged config."""
    data = merged.get("data")
    if not isinstance(data, dict):
        return None
    results_raw = data.get("results")
    if not isinstance(results_raw, str) or not results_raw.strip():
        return None
    return Path(results_raw).expanduser()


_FIELD_MAPS_DEFAULT_EXPORT = ["mass"]
"""Default export modes of the field maps (mass) analysis (see analysis_mass.py)."""

FIELD_MAPS_CSV = sparse_data_csv(Path(), INTEGRATED_MASS)
"""Integrated values of the field maps analysis, relative to [data].results."""


def _is_non_empty_dir(path: Path) -> bool:
    try:
        return path.is_dir() and any(path.iterdir())
    except OSError:
        return False


def _field_maps_results_folder(analysis: Any, results: Path) -> Path:
    """Output folder of the field maps (mass) analysis.

    The analysis writes one folder per export mode (`<results>/<mode>`, e.g. `mass` for
    CO2 or `concentration_aq` for tracer) and the integrated values to
    `<results>/sparse_data/integrated_mass.csv`. Returns the first non-empty export
    folder, else the sparse data folder if the CSV exists, else the first export folder.
    """
    section = analysis.get("mass") if isinstance(analysis, dict) else None
    export = section.get("export") if isinstance(section, dict) else None
    if isinstance(export, str):
        export = [export]
    if not isinstance(export, list) or not export:
        export = _FIELD_MAPS_DEFAULT_EXPORT
    folders = [field_map_folder(results, str(mode)) for mode in export]
    for folder in folders:
        if _is_non_empty_dir(folder):
            return folder
    csv = sparse_data_csv(results, INTEGRATED_MASS)
    if csv.exists():
        return csv.parent
    return folders[0]


def _volume_results_folder(results: Path) -> Path:
    """Output folder of the volume analysis.

    The analysis writes its fields (`VOLUME_FIELDS`) as field maps and the integrated
    volumes to the table `INTEGRATED_VOLUME`. Returns the first non-empty field folder,
    else the sparse data folder.
    """
    for name in VOLUME_FIELDS:
        if _is_non_empty_dir(field_map_folder(results, name)):
            return field_map_folder(results, name)
    return sparse_data_csv(results, INTEGRATED_VOLUME).parent


def suggested_analysis_results_folder(
    config_path: Path, actions: list[str]
) -> Path | None:
    """Return suggested analysis results folder for completed runs."""
    merged = _load_workflow_config(config_path)
    results = _results_folder_from_merged_config(merged)
    if results is None:
        return None

    mode_actions = [action for action in actions if action in _ANALYSIS_MODE_ACTIONS]
    if len(mode_actions) != 1:
        return results

    mode = mode_actions[0]
    if mode == "mass":
        return _field_maps_results_folder(merged.get("analysis"), results)
    if mode == "volume":
        return _volume_results_folder(results)
    return analysis_folder(results, mode)


def _color_path_embedding_root(
    merged: dict[str, Any], results: Path, embedding_id: str
) -> Path:
    """Resolve a [[color_path]] embedding's root folder from merged config.

    Mirrors parse_color_path_embedding's own default
    (<results>/color/color_path/<embedding_id>), honoring an explicit
    per-entry `root =` override the same way that function does.
    """
    color_path_entries = merged.get("color_path")
    if isinstance(color_path_entries, list):
        for entry in color_path_entries:
            if isinstance(entry, dict) and entry.get("name") == embedding_id:
                root_raw = entry.get("root")
                if isinstance(root_raw, str) and root_raw.strip():
                    return Path(root_raw).expanduser()
                break
    return results / "color" / "color_path" / embedding_id


def suggested_workflow_results_folder(
    workflow: str, config_path: Path, actions: list[str]
) -> Path | None:
    """Return suggested output folder for successful GUI workflow runs.

    NOTE: No "preprocessing" branch here, as all preprocessing steps currently
    have no default output.
    """
    merged = _load_workflow_config(config_path)
    results = _results_folder_from_merged_config(merged)
    if results is None:
        return None

    if workflow == "analysis":
        return suggested_analysis_results_folder(config_path, actions)

    selected_actions = {action.strip().lower().replace("_", " ") for action in actions}

    if workflow == "setup":
        setup_candidates: list[Path] = []
        if "depth" in selected_actions:
            setup_candidates.append(results / "setup" / "depth")
        if "segmentation" in selected_actions:
            setup_candidates.append(results / "setup" / "labels")
        if "facies" in selected_actions:
            setup_candidates.append(results / "setup" / "facies")
        if "rig" in selected_actions:
            setup_candidates.append(results / "setup" / "rig")
        if "image porosity" in selected_actions:
            setup_candidates.append(image_porosity_root(results))
        if "protocols" in selected_actions:
            setup_candidates.append(results / "setup")
        if "all" in selected_actions:
            setup_candidates.append(results / "setup")
        if len(setup_candidates) == 0:
            return None
        all_setup_same = all(path == setup_candidates[0] for path in setup_candidates)
        return setup_candidates[0] if all_setup_same else results / "setup"

    if workflow == "calibration":
        if "color embedding" in selected_actions:
            calibration = merged.get("calibration")
            color_section = (
                calibration.get("color") if isinstance(calibration, dict) else None
            )
            embedding_id = (
                color_section.get("embedding")
                if isinstance(color_section, dict)
                else None
            )
            if isinstance(embedding_id, str) and embedding_id.strip():
                return _color_path_embedding_root(merged, results, embedding_id.strip())
            return None
        if "mass" in selected_actions or "default mass" in selected_actions:
            calibration = merged.get("calibration")
            mass_section = (
                calibration.get("mass") if isinstance(calibration, dict) else None
            )
            embedding_id = (
                mass_section.get("embedding")
                if isinstance(mass_section, dict)
                else None
            )
            if isinstance(embedding_id, str) and embedding_id.strip():
                physics = merged.get("physics")
                fluid = "co2"
                if isinstance(physics, dict):
                    fluid = str(physics.get("fluid", "co2")).lower()
                # Mirrors the quantity of `INTERPRETATIONS` in `config/physics.py`
                # (not imported: keeps this module light).
                folder_name = "mass" if fluid == "co2" else "concentration_aq"
                return (
                    _color_path_embedding_root(merged, results, embedding_id.strip())
                    / "interpolation"
                    / folder_name
                )
            return None
        return None

    if workflow == "comparison":
        has_events = "events" in selected_actions
        has_wasserstein = (
            "wasserstein compute" in selected_actions
            or "wasserstein assemble" in selected_actions
        )
        if has_events and has_wasserstein:
            return results
        if has_events:
            events = merged.get("events")
            if isinstance(events, dict):
                events_path_raw = events.get("path")
                if isinstance(events_path_raw, str) and events_path_raw.strip():
                    return Path(events_path_raw).expanduser().parent
            return results / "events"
        if has_wasserstein:
            wasserstein = merged.get("wasserstein")
            if isinstance(wasserstein, dict):
                wasserstein_results_raw = wasserstein.get("results")
                if (
                    isinstance(wasserstein_results_raw, str)
                    and wasserstein_results_raw.strip()
                ):
                    return Path(wasserstein_results_raw).expanduser()
            return results / "wasserstein"
        return None

    if workflow == "utils":
        utils_candidates: list[Path] = []
        if "media" in selected_actions:
            utils_candidates.append(results / "videos")
        if "export calibration" in selected_actions:
            utils_candidates.append(results / "calibration")
        if "import calibration" in selected_actions:
            utils_candidates.append(results / "calibration")
        if "download" in selected_actions:
            download = merged.get("download")
            if isinstance(download, dict):
                folder_raw = download.get("folder")
                if isinstance(folder_raw, str) and folder_raw.strip():
                    utils_candidates.append(Path(folder_raw).expanduser())
                else:
                    utils_candidates.append(results / "raw_data")
            else:
                utils_candidates.append(results / "raw_data")
        if len(utils_candidates) == 0:
            return None
        all_utils_same = all(path == utils_candidates[0] for path in utils_candidates)
        return utils_candidates[0] if all_utils_same else results

    return None


def _protocol_target_path(value: Any) -> Path | None:
    """Resolve one [protocols] entry to its target file path, or None.

    Mirrors protocols.py's _parse_protocol_value value-shape handling (a plain
    string, or a [file, sheet] pair) without importing that heavier module,
    matching this file's existing light, dependency-free TOML introspection
    (see _color_path_embedding_root).
    """
    if isinstance(value, (list, tuple)) and value:
        return Path(str(value[0])).expanduser()
    if isinstance(value, str) and value.strip():
        return Path(value).expanduser()
    return None


def _has_configured_protocol_files(merged: dict[str, Any]) -> bool:
    """Whether every configured imaging protocol file, the stored pressure-temperature
    and injection protocols (`protocol_csv`; injection unless `injection_mode` is
    'none') and the stored start of the experiment (`experiment_json`) already exist
    on disk.

    Imaging protocol paths are arbitrary user-configured locations, not necessarily
    anywhere near <results>/setup, so this checks the actual configured paths
    directly rather than guessing a subfolder and looking for "any" file in it.
    """
    protocols = merged.get("protocols")
    if not isinstance(protocols, dict):
        return False

    targets: list[Path] = []
    imaging = protocols.get("imaging")
    if isinstance(imaging, dict):
        for value in imaging.values():
            target = _protocol_target_path(value)
            if target is not None:
                targets.append(target)
    # The protocols and the start, as stored by the protocol setup
    results = _results_folder_from_merged_config(merged)
    if results is not None:
        targets.append(protocol_csv(results, PRESSURE_TEMPERATURE))
        if str(protocols.get("injection_mode", "none")).lower() != "none":
            targets.append(protocol_csv(results, INJECTION))
        targets.append(experiment_json(results))

    if not targets:
        return False
    return all(target.exists() for target in targets)


def _has_preprocessing_output(config_path: Path, actions: list[str]) -> bool:
    """Whether the preprocessing action(s) already produced their configured
    output file(s). See _has_configured_protocol_files for why this checks actual
    file paths instead of a guessed subfolder.

    "experiment start" is done once the stored start of the experiment
    (`experiment_json`) exists. "crop" has no single known output file (it writes
    crop corners straight into [corrections.curvature] in the config, not a
    separate artifact), so it always reports "not done" here — same as before this
    file distinguished preprocessing from setup at all.
    """
    merged = _load_workflow_config(config_path)
    selected = {action.strip().lower().replace("_", " ") for action in actions}

    checks = []
    if "protocols" in selected or "all" in selected:
        checks.append(_has_configured_protocol_files(merged))
    if "experiment start" in selected:
        results = _results_folder_from_merged_config(merged)
        checks.append(results is not None and experiment_json(results).exists())

    if not checks:
        return False
    return all(checks)


def has_workflow_output(workflow: str, config_path: Path, actions: list[str]) -> bool:
    """Return whether a workflow step already has non-empty output on disk.

    Drives the GUI sidebar's per-step completion dot. Best-effort: any failure
    to resolve or read the config is treated as "not started" rather than
    raised, since this powers a passive visual hint, not a gate.
    """
    if workflow == "preprocessing":
        try:
            return _has_preprocessing_output(config_path, actions)
        except (OSError, ValueError, tomllib.TOMLDecodeError):
            return False

    try:
        folder = suggested_workflow_results_folder(workflow, config_path, actions)
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return False
    if folder is None:
        return False
    try:
        return folder.exists() and any(folder.iterdir())
    except OSError:
        return False


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def _resolve_output_images(
    workflow: str, config_path: Path, actions: list[str]
) -> list[Path]:
    """Return every image file under the resolved results folder for this
    workflow step, in arbitrary order, or [] if no folder resolves, the
    folder does not exist yet, or it contains no image file.

    Recursively globs for an image rather than encoding each step's own
    subfolder convention: those conventions vary a lot across steps (flat,
    mode/fmt/stem, fmt/layer/stem, nested plot-kind trees) and shift
    whenever a workflow's export logic changes, so this stays
    low-maintenance at the cost of not knowing which image variant it
    picked among several a step might produce.
    """
    try:
        folder = suggested_workflow_results_folder(workflow, config_path, actions)
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return []
    if folder is None:
        return []
    try:
        if not folder.exists():
            return []
        return [
            path
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        ]
    except OSError:
        return []


def list_workflow_output_images(
    workflow: str, config_path: Path, actions: list[str]
) -> list[Path]:
    """Return every image file for this workflow step, sorted by filename.
    Drives the GUI's View panel's Results-mode browsing.
    """
    images = _resolve_output_images(workflow, config_path, actions)
    return sorted(images, key=lambda path: path.name)


def open_in_file_explorer(path: Path) -> None:
    """Open path in the OS file explorer."""
    target = path.expanduser().resolve()
    if not target.exists():
        for parent in target.parents:
            if parent.exists():
                target = parent
                break
        else:
            raise FileNotFoundError(f"Path does not exist: {path}")
    if target.is_file():
        target = target.parent

    if os.name == "nt":
        os.startfile(str(target))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        try:
            subprocess.run(["open", str(target)], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            raise RuntimeError("Failed to open folder with 'open'.") from e
    else:
        try:
            subprocess.run(["xdg-open", str(target)], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            raise RuntimeError("Failed to open folder with 'xdg-open'.") from e
