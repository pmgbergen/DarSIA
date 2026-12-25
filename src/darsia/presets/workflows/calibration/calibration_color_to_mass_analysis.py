import json
import logging
from pathlib import Path

import numpy as np

import darsia
from darsia.multiphase.flash import new_flash
from darsia.presets.workflows.analysis.analysis_context import (
    AnalysisContext,
    build_fluid_model,
    select_image_paths,
)
from darsia.presets.workflows.basis import label_ids_from_image
from darsia.presets.workflows.calibration.metadata import (
    read_calibration_metadata,
    validate_basis_metadata,
)
from darsia.presets.workflows.config.fluidflower_config import FluidFlowerConfig
from darsia.presets.workflows.config.sections import (
    list_required_sections,
    required_sections,
)
from darsia.presets.workflows.heterogeneous_color_to_mass_analysis import (
    HeterogeneousColorToMassAnalysis,
)
from darsia.presets.workflows.utils.images import load_images_with_cache
from darsia.signals.color import ColorPathEmbedding
from darsia.utils.figure_window import ask_yes_no

logger = logging.getLogger(__name__)


def _stored_ignore_mask(mass_folder: Path) -> str | None:
    """Ignore mask of the stored calibration (None without stored calibration)."""
    files = sorted((mass_folder / "color_path_interpretation").glob("*.json"))
    if len(files) == 0:
        return None
    try:
        with open(files[0], "r") as f:
            return json.load(f).get("ignore_mode", "norm")
    except (OSError, ValueError):
        return None


def _load_baseline_color_spectrum_for_color_to_mass(
    *,
    baseline_color_spectrum_folder: Path,
    required_labels: set[int],
) -> darsia.LabelColorSpectrumMap | None:
    """Load baseline colour spectrum for color-to-mass calibration if present."""

    spectrum_files = list(baseline_color_spectrum_folder.glob("color_spectrum_*.json"))
    if len(spectrum_files) == 0:
        return None

    baseline_color_spectrum = darsia.LabelColorSpectrumMap.load(
        baseline_color_spectrum_folder
    )

    missing_labels = sorted(
        required_labels.difference(set(baseline_color_spectrum.keys()))
    )
    if len(missing_labels) > 0:
        raise FileNotFoundError(
            "Baseline colour spectrum is incomplete for color-to-mass calibration. "
            f"Missing labels: {missing_labels}. Folder: "
            f"{baseline_color_spectrum_folder}."
        )

    return baseline_color_spectrum


def _resolve_evaluation_mode(
    color_analysis: HeterogeneousColorToMassAnalysis,
    configured_mode: darsia.EvaluationMode,
    interactive: bool,
) -> None:
    """Keep the stored evaluation mode unless the user confirms switching.

    The configured mode is the initial mode of a new calibration. A stored calibration
    keeps its mode (and parameters); switching to the configured one keeps the signal
    values and is overwritten when saving.

    """
    stored_mode = color_analysis.evaluation_mode
    if configured_mode.same_as(stored_mode):
        return
    answer = None
    if interactive:
        answer = ask_yes_no(
            "Evaluation mode differs",
            "The stored mass calibration uses the evaluation mode\n"
            f"    {stored_mode.describe()}\n"
            "but the config requests\n"
            f"    {configured_mode.describe()}.\n\n"
            "Switch to the configured mode? The signal values are kept; the mode is "
            "overwritten when saving.",
            default=False,
        )
    if answer:
        color_analysis.set_evaluation_mode(configured_mode)
    else:
        logger.warning(
            "Keeping the stored evaluation mode %s; the config requests %s. Confirm "
            "the switch when asked, or reset the calibration, to change it.",
            stored_mode.describe(),
            configured_mode.describe(),
        )


@required_sections("calibration.mass")
@darsia.timed("mass calibration")
def calibration_color_to_mass_analysis_from_context(
    ctx: AnalysisContext,
    ref_path: Path | None = None,
    reset: bool = False,
    show: bool = False,
    default: bool = False,
):
    """Calibration of color to mass analysis.

    This function calibrates the color to mass analysis based on the provided configuration.

    Parameters
    ----------
    ctx : AnalysisContext
        Analysis context, providing the config, experiment, and rig.
    ref_path : Path | None
        The path to the reference configuration file (if any).
    reset : bool
        Whether to reset existing calibration data.
    show : bool
        Whether to perform a final test run to demonstrate the calibration results.
    default : bool
        Whether to perform default calibration without interactive steps.
    """
    # ! ---- LOAD FROM CONTEXT ----

    config = ctx.config
    experiment = ctx.experiment
    fluidflower = ctx.fluidflower
    restoration = ctx.restoration
    expert_knowledge_adapter = ctx.expert_knowledge_adapter

    # Mypy type checking
    config.check(
        *list_required_sections(calibration_color_to_mass_analysis_from_context)
    )
    assert config.data is not None
    assert config.protocols is not None
    assert config.color is not None
    assert config.calibration is not None
    assert config.calibration.mass is not None
    assert config.rig is not None
    interpretation = config.physics.interpretation
    if not default:
        # The interactive calibration matches the injected quantity: the mass for CO2
        # (with flash parameters), the volume for a single-phase tracer; without an
        # injection protocol it shows the detected amounts only. Fail before loading
        # anything else.
        config.physics.require(
            "Interactive mass calibration", supported=("co2", "tracer")
        )
        if (
            not config.physics.system.is_multiphase
            and experiment.injection_protocol is not None
            and not experiment.injection_protocol.has_volume
        ):
            raise ValueError(
                "The tracer calibration needs a volumetric injection rate "
                "(rate_mL/s, rate_mL/min or rate_mL/hr) in the injection protocol: it "
                "matches the integrated concentration to the injected volume."
            )
    mass_cfg = config.calibration.mass
    if not mass_cfg.expert_knowledge:
        expert_knowledge_adapter = None
    embedding = mass_cfg.embedding
    assert embedding is not None
    if not isinstance(embedding, ColorPathEmbedding):
        raise NotImplementedError(
            "calibration.mass currently supports only color path embeddings."
        )

    # ! ---- LOAD COLOR PATHS ----

    selected_basis = embedding.basis
    selected_labels = embedding.get_labels(fluidflower)
    current_label_ids = label_ids_from_image(selected_labels)

    color_paths_metadata = read_calibration_metadata(embedding.metadata_file)
    validate_basis_metadata(
        metadata=color_paths_metadata,
        expected_basis=selected_basis,
        expected_label_ids=current_label_ids,
        artifact="color_paths",
    )

    calibration_ignore_labels = (
        color_paths_metadata.get("ignore_labels", []) if color_paths_metadata else []
    )

    color_paths = darsia.LabelColorPathMap.load_csv(embedding.color_paths_csv_file)

    # Reference color path: colormap of the calibration plots, and scale for the
    # start values of a new calibration (Util 2 below). A stored calibration does
    # not depend on it.
    reference_label = embedding.reference_label
    reference_color_path = color_paths[reference_label]
    custom_cmap = reference_color_path.get_color_map()

    baseline_color_spectrum = _load_baseline_color_spectrum_for_color_to_mass(
        baseline_color_spectrum_folder=embedding.baseline_color_spectrum_folder,
        required_labels=set(color_paths.keys()),
    )

    # ! ---- LOAD IMAGES ----

    # Resolve calibration image paths from mass config's data_selection field
    calibration_image_paths = select_image_paths(
        config,
        experiment,
        all=False,
        sub_config=mass_cfg,
    )

    # Cache calibration images for performance
    with darsia.timed("read images"):
        calibration_images: list[darsia.Image] = load_images_with_cache(
            rig=fluidflower,
            paths=calibration_image_paths,
            use_cache=config.data.use_cache,
            cache_dir=config.data.cache,
            # All calibration images are held at full resolution: keep them in the
            # type of the corrections (integers of the files without type correction).
            native=True,
        )

    # ! ---- ALLOCATE EMPTY INTERPOLATIONS ----

    color_path_interpolation = {
        label: darsia.ColorPathInterpolation(
            color_path=color_path,
            color_mode=embedding.mode,
            values=color_path.relative_distances,
            ignore_spectrum=(
                baseline_color_spectrum[label]
                if baseline_color_spectrum is not None
                else None
            ),
        )
        for label, color_path in color_paths.items()
    }

    # ! ---- DEACTIVATE INSENSITIVE COLOR PATHS ----

    # TODO move this to another calibration function.

    # Util 1.
    threshold = mass_cfg.threshold

    # Determine distance from color path to baseline spectrum (consider the furthest
    # away color to measure sensitivity)
    if baseline_color_spectrum is None:
        distances = {label: 1.0 for label in color_paths}
        reference_distance = 1.0
    else:
        distances = {
            label: max(
                [
                    float(baseline_color_spectrum[label].distance(c))
                    for c in color_path.colors
                ]
            )
            for label, color_path in color_paths.items()
        }
        reference_distance = max(distances.values())

    # Decide which labels to ignore based on the two metrics
    ignore_labels = []
    for label in np.unique(selected_labels.img):
        relative_distance = distances[label] / reference_distance
        if relative_distance < threshold:
            ignore_labels.append(label)
    logger.info(f"\033[93mIgnoring labels based on distance: {ignore_labels}\033[0m")

    # Illustrate the ignored labels for the calibration images through grayscaling
    if show and len(ignore_labels) > 0:
        for img in calibration_images[-1:]:
            _img = img.as_float().copy()  # images may hold integers (native type)
            for mask, label in darsia.Masks(selected_labels, return_label=True):
                if label not in ignore_labels:
                    continue
                _img.img[mask.img] = np.mean(_img.img[mask.img], axis=1, keepdims=True)
            _img.show(cmap=custom_cmap, title="Ignored labels")

    # Util 2. Adapt the interpolation values based on the reference color path

    # Rescale color paths based on reference interpolation.
    # Determine distance from color path to reference color path.
    reference_interpolation = color_path_interpolation[reference_label]
    interpolation_values = {
        label: max(
            [
                max(0.0, float(reference_interpolation(c)))
                for c in color_path.relative_colors
            ]
        )
        for label, color_path in color_paths.items()
    }
    for label in color_path_interpolation:
        if interpolation_values[label] > 0:
            color_path_interpolation[label].values *= interpolation_values[label]

    # ! ---- COLOR PATH INTERPRETATION ---- ! #

    # The nodes of each interpretation are the selected key colors of the label's
    # color path. Their abscissas are merely numbered uniformly on [0, 1]
    # (equidistant_distances), independent of the number of key colors. All labels
    # thereby share one domain, which the clip model of the signal functions relies on.
    # Arc-length distances (relative_distances) are only used for initial value guesses.

    color_path_interpretation = {
        label: darsia.ColorPathInterpolation(
            color_path=color_path,
            color_mode=embedding.mode,
            values=color_path.equidistant_distances,
            ignore_spectrum=(
                baseline_color_spectrum[label]
                if baseline_color_spectrum is not None
                else None
            ),
            ignore_mode=mass_cfg.ignore_mask,
        )
        for label, color_path in color_paths.items()
    }

    # ! ---- FROM COLOR PATH TO MASS ----

    fluid_model = build_fluid_model(config, experiment, fluidflower)
    mass_folder = embedding.calibration_folder(interpretation.quantity)

    # The ignore mask of the config applies; a stored calibration tuned with the other
    # one keeps its values, which then belong to slightly different signals.
    stored_ignore_mask = _stored_ignore_mask(mass_folder)
    if (
        not reset
        and baseline_color_spectrum is not None
        and stored_ignore_mask is not None
        and stored_ignore_mask != mass_cfg.ignore_mask
    ):
        logger.warning(
            "The stored calibration was tuned with the ignore mask '%s', the config "
            "asks for '%s' ([calibration.mass] ignore_mask), which is used now. The "
            "detected mass changes slightly; check the calibration before saving.",
            stored_ignore_mask,
            mass_cfg.ignore_mask,
        )

    contour_smoother = mass_cfg.contour_smoother
    evaluation_mode = darsia.EvaluationMode.from_name(
        mass_cfg.evaluation_mode, mass_cfg.evaluation_parameters()
    )

    # Whether the calibration at the start of the window is the stored one (otherwise,
    # closing the window asks whether to save it)
    stored = False

    # Fetch signal functions from reference calibration.
    if not reset and ref_path is not None:
        # Start from reference calibration if available
        ref_config = FluidFlowerConfig(
            ref_path, require_data=False, require_results=False
        )
        assert ref_config.color is not None
        ref_embedding = ref_config.color.resolve(embedding.embedding_id)
        if not isinstance(ref_embedding, ColorPathEmbedding):
            raise NotImplementedError(
                "Reference mass calibration currently supports only color path embeddings."
            )
        ref_folder = ref_embedding.calibration_folder(interpretation.quantity)
        assert ref_folder.exists(), "Reference calibration folder does not exist."
        color_analysis = HeterogeneousColorToMassAnalysis.load(
            folder=ref_folder,
            baseline=fluidflower.baseline,
            labels=selected_labels,
            interpretation=interpretation,
            fluid_model=fluid_model,
            geometry=fluidflower.geometry,
            restoration=restoration,
            basis=selected_basis,
            expert_knowledge_adapter=expert_knowledge_adapter,
            contour_smoother=contour_smoother,
            mass_unit=mass_cfg.mass_unit,
            volume_unit=mass_cfg.volume_unit,
            time_unit=mass_cfg.time_unit,
            color_path_interpretation=color_path_interpretation,
        )

    elif not reset and mass_folder.exists():
        # Start from existing calibration if available
        stored = True
        color_analysis = HeterogeneousColorToMassAnalysis.load(
            folder=mass_folder,
            baseline=fluidflower.baseline,
            labels=selected_labels,
            interpretation=interpretation,
            fluid_model=fluid_model,
            geometry=fluidflower.geometry,
            restoration=restoration,
            basis=selected_basis,
            expert_knowledge_adapter=expert_knowledge_adapter,
            contour_smoother=contour_smoother,
            mass_unit=mass_cfg.mass_unit,
            volume_unit=mass_cfg.volume_unit,
            time_unit=mass_cfg.time_unit,
            color_path_interpretation=color_path_interpretation,
        )
    else:
        # Start from scratch. Signal functions live on the same abscissas as the
        # color path interpretation (selected key colors as nodes, see above).
        signal_functions = {}
        for label in color_path_interpolation:
            if label in calibration_ignore_labels or label in ignore_labels:
                signal_functions[label] = evaluation_mode.signal_function(
                    color_paths[label],
                    embedding.mode,
                    color_paths[label].equidistant_distances,
                    np.zeros(len(color_paths[label].equidistant_distances)),
                    label=label,
                )
                continue
            try:
                signal_functions[label] = evaluation_mode.signal_function(
                    color_paths[label],
                    embedding.mode,
                    color_paths[label].equidistant_distances,
                    color_path_interpolation[label].values,
                    label=label,
                )
            except Exception as e:
                signal_functions[label] = evaluation_mode.signal_function(
                    color_paths[label],
                    embedding.mode,
                    color_paths[label].equidistant_distances,
                    np.zeros(len(color_paths[label].equidistant_distances)),
                    label=label,
                )
                ignore_labels.append(label)
                logger.warning(f"Error processing label {label}: {e}")
        color_analysis = HeterogeneousColorToMassAnalysis(
            baseline=fluidflower.baseline,
            labels=selected_labels,
            color_mode=embedding.mode,
            color_path_interpretation=color_path_interpretation,
            signal_functions=signal_functions,
            flash=new_flash(interpretation.closure),
            fluid_model=fluid_model,
            geometry=fluidflower.geometry,
            restoration=restoration,
            ignore_labels=calibration_ignore_labels + ignore_labels,
            basis=selected_basis,
            expert_knowledge_adapter=expert_knowledge_adapter,
            contour_smoother=contour_smoother,
            mass_unit=mass_cfg.mass_unit,
            volume_unit=mass_cfg.volume_unit,
            time_unit=mass_cfg.time_unit,
            evaluation_mode=evaluation_mode,
        )

    # A stored evaluation mode is kept unless the user confirms the configured one
    mode_before = color_analysis.evaluation_mode
    _resolve_evaluation_mode(
        color_analysis, evaluation_mode, interactive=show and not default
    )
    # A switched evaluation mode or another ignore mask differ from what is stored
    if not color_analysis.evaluation_mode.same_as(mode_before) or (
        stored_ignore_mask is not None
        and baseline_color_spectrum is not None
        and stored_ignore_mask != mass_cfg.ignore_mask
    ):
        stored = False

    # ! ---- INTERACTIVE CALIBRATION ---- ! #

    rois: dict[str, darsia.CoordinateArray] = {}
    if len(mass_cfg.rois) > 0:
        if config.roi_registry is None:
            raise ValueError(
                "calibration.mass.rois is configured, but no ROI registry is available. "
                "Define ROIs in top-level [roi.*] sections."
            )
        roi_entries = config.roi_registry.resolve_rois(mass_cfg.rois)
        rois = {key: roi_cfg.roi for key, roi_cfg in roi_entries.items()}
        if len(rois) == 0:
            raise ValueError(
                "calibration.mass.rois did not resolve to any plain ROI rectangles. "
                "Use keys pointing to [roi.*] entries with corner_1/corner_2 (plain "
                "RoiConfig entries)."
            )

    if len(rois) == 0:
        rois["full"] = darsia.CoordinateArray(
            [fluidflower.baseline.origin, fluidflower.baseline.opposite_corner]
        )

    # Perform local calibration
    if default:
        logger.info(
            "\033[93mSkipping interactive calibration. "
            "Using default signal functions.\033[0m"
        )
        color_analysis.save(mass_folder, interpretation)
    else:
        # The window saves (Save button, or on closing if the user wants to keep
        # unsaved changes). The time of this stage includes the user's work.
        with darsia.timed("calibration window (with interaction)"):
            saved = color_analysis.manual_calibration(
                images=calibration_images,
                experiment=experiment,
                rois=rois,
                cmap=custom_cmap,
                save=lambda: color_analysis.save(mass_folder, interpretation),
                resolution_level=mass_cfg.resolution_level,
                stored=stored,
            )
        if not saved:
            logger.info(
                "The calibration in the window was not saved; the stored calibration "
                "is unchanged."
            )
            return

    # Test run on the calibration images; after the interactive calibration, ask
    run_test = show
    if show and not default:
        answer = ask_yes_no(
            "Analyze calibration images",
            "The calibration has been saved.\n\n"
            "Analyze the calibration images with it now?",
        )
        run_test = run_test if answer is None else answer
    if run_test:
        for img in calibration_images:
            result = color_analysis(img)
            if color_analysis.has_gas:
                result.mass.show(
                    title=f"Mass image {img.time}", cmap=custom_cmap, delay=False
                )
            else:
                result.concentration_aq.show(
                    title=f"Concentration image {img.time}",
                    cmap=custom_cmap,
                    delay=False,
                )
