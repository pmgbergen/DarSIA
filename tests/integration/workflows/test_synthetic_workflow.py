"""End-to-end run of the FluidFlower workflows on a small synthetic experiment.

Setup (depth, labels, facies, rig, image porosity) -> colour calibration (automatic colour
paths, default mass calibration) -> analysis (mass, thresholding), through the same entry
points as the CLI and the GUI, on 64 x 128 pixel images (`synthetic.py`), for CO2
(with a constant and with a changing pressure/temperature, dated and in time since the
start; with the injection dated, in time since the start, and without; with the imaging
protocol in time since the start, also from uniform time steps), for a tracer,
and for CO2 under uneven light. The results are compared with the painted ground truth, and the
integrated masses with reference values.

Run alone with `uv run pytest -m workflow`. With the environment variable
`DARSIA_SYNTHETIC_KEEP=<folder>` the experiment and its results are written there (and
kept) instead of a temporary folder, e.g. to open `<folder>/config.toml` in the GUI.
"""

import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import darsia
from darsia.presets.workflows.analysis.analysis_context import (
    prepare_analysis_context,
)
from darsia.presets.workflows.calibration.calibration_color_paths import (
    calibration_color_paths_from_context,
)
from darsia.presets.workflows.calibration.calibration_color_to_mass_analysis import (
    calibration_color_to_mass_analysis_from_context,
)
from darsia.presets.workflows.results_folder import experiment_json
from darsia.presets.workflows.rig import Rig
from darsia.presets.workflows.setup.setup_depth import setup_depth_map
from darsia.presets.workflows.setup.setup_facies import setup_facies
from darsia.presets.workflows.setup.setup_image_porosity import setup_image_porosity
from darsia.presets.workflows.setup.setup_labeling import segment_colored_image
from darsia.presets.workflows.setup.setup_protocols import setup_imaging_protocol
from darsia.presets.workflows.setup.setup_rig import setup_rig
from darsia.presets.workflows.user_interface_analysis import run_analysis

from .synthetic import (
    SAND,
    SEAL,
    START,
    SyntheticExperiment,
    make_synthetic_experiment,
)

pytestmark = pytest.mark.workflow

KEEP = "DARSIA_SYNTHETIC_KEEP"

REFERENCE_FOLDER = Path(__file__).parent / "reference"
"""Fixed colour paths per fluid, for the reference masses."""


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


SCENARIOS = {
    "co2": dict(crop=True, fluid="co2", pressure_temperature="constant"),
    "co2_relative_injection": dict(
        crop=True, fluid="co2", pressure_temperature="constant", injection="relative"
    ),
    "co2_without_injection": dict(
        crop=True, fluid="co2", pressure_temperature="constant", injection="none"
    ),
    "co2_relative_imaging": dict(
        crop=True, fluid="co2", pressure_temperature="constant", imaging="relative"
    ),
    "co2_uniform_time_steps": dict(
        crop=True, fluid="co2", pressure_temperature="constant", imaging="uniform"
    ),
    "co2_changing": dict(crop=False, fluid="co2", pressure_temperature="changing"),
    "co2_changing_relative": dict(
        crop=False, fluid="co2", pressure_temperature="changing relative"
    ),
    "tracer": dict(crop=False, fluid="tracer", pressure_temperature="constant"),
    "illumination": dict(illumination=True),
    "illumination_no_rois": dict(illumination=True, checker=True),
    "illumination_quantiles": dict(illumination=True, quantiles=(10, 50, 90)),
    "illumination_axis": dict(illumination=True, axis=True),
}
"""Synthetic experiments: CO2 with a curvature crop of the full image, also with the
injection protocol in time since the start or without an injection protocol (time zero
is then the baseline), or with the imaging protocol in time since the start, also one
the protocol setup writes from uniform time steps; CO2 without a
crop (the physical size then comes from `[rig]` alone) and with a pressure/temperature
protocol that changes over time; a tracer without a crop; CO2 (with crop) under uneven
light and the illumination correction from colour statistics, also with a red block in
the top sand left out of the fit by `no_rois`, or fitted on the quantiles 10, 50 and
90 % of each layer, weighted by their sampling noise, or with a light that also mixes
the channels and the axis-based correction after it."""


def _fluid(scenario: str) -> str:
    return SCENARIOS[scenario].get("fluid", "co2")


def _injection(scenario: str) -> str:
    return SCENARIOS[scenario].get("injection", "dated")


@pytest.fixture(scope="module", params=list(SCENARIOS))
def scenario(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def experiment(scenario, tmp_path_factory) -> SyntheticExperiment:
    """The synthetic experiment of the scenario (files and ground truth)."""
    keep = os.environ.get(KEEP)
    folder = (
        Path(keep) / scenario
        if keep
        else tmp_path_factory.mktemp(f"synthetic_{scenario}")
    )
    return make_synthetic_experiment(folder, **SCENARIOS[scenario])


@pytest.fixture(scope="module")
def results(experiment) -> Path:
    """Protocol preprocessing (stores the pressure/temperature protocol), then the
    setup steps in the order of `user_interface_setup --all`."""
    config = experiment.config
    setup_imaging_protocol(config)
    setup_depth_map(config, key="depth")
    segment_colored_image(config)
    setup_facies(Rig, config)
    setup_rig(Rig, config)
    setup_image_porosity(Rig, config)
    return experiment.folder / "results"


@pytest.fixture(scope="module")
def calibrated(scenario, experiment, results) -> Path:
    """Colour calibration without interaction: automatic colour paths, default mass.

    For the scenarios with reference masses (`REFERENCE`), the automatic colour paths
    are then replaced by fixed ones (`reference/`): the automatic colour path
    (`LocallyLinearEmbedding` of scikit-learn) depends on the library versions.
    """
    ctx = prepare_analysis_context(
        cls=Rig,
        path=experiment.config,
        all=False,
        require_color_to_mass=False,
        section="calibration",
        require_results=False,
    )
    calibration_color_paths_from_context(ctx, False)
    if scenario in REFERENCE:
        fixed = REFERENCE_FOLDER / f"color_paths_{_fluid(scenario)}.csv"
        (results / "color" / "color_path" / "path" / "color_paths.csv").write_bytes(
            fixed.read_bytes()
        )
    calibration_color_to_mass_analysis_from_context(ctx, default=True)
    return results


@pytest.fixture(scope="module")
def analysed(experiment, calibrated) -> Path:
    """Mass and thresholding analysis of all images (as `user_interface_analysis`)."""
    args = SimpleNamespace(
        config=[experiment.config],
        cropping=False,
        mass=True,
        volume=False,
        segmentation=False,
        fingers=False,
        thresholding=True,
        all=False,
        show=False,
        stream=False,
        stream_cache_dir=None,
        progress=False,
        info=False,
    )
    run_analysis(Rig, args)
    return calibrated


def test_start_of_the_experiment(scenario, results):
    """The protocol setup stores the start with its rule: the injection start of a
    dated injection protocol, else the baseline (the default, at the same date)."""
    rule = "injection start" if _injection(scenario) == "dated" else "baseline"
    stored = json.loads(experiment_json(results).read_text())
    assert stored == {"start": START.isoformat(), "defined_by": rule}


def test_labels_and_facies(experiment, results):
    """Each painted layer is one label; both sand layers form facies 1, the seal 2."""
    labels = darsia.imread(results / "setup" / "rig" / "labels.npz").img
    facies = darsia.imread(results / "setup" / "rig" / "facies.npz").img
    assert labels.shape == experiment.layers.shape
    assert sorted(np.unique(labels).tolist()) == [1, 2, 3]
    for label in (1, 2, 3):
        mask = labels == label
        layer = np.bincount(experiment.layers[mask]).argmax()
        assert _iou(mask, experiment.layers == layer) > 0.95
    for layer, expected in ((0, 1), (1, 2), (2, 1)):
        assert np.unique(facies[experiment.layers == layer]).tolist() == [expected]


def test_rig_round_trip(experiment, results):
    """The stored rig loads with all fields on the grid of the baseline."""
    rig = Rig.load(results / "setup" / "rig")
    shape = rig.baseline.img.shape[:2]
    assert shape == experiment.layers.shape
    # The physical size of `[rig]`, with or without a crop correction
    assert rig.baseline.dimensions == pytest.approx(list(experiment.size))
    for name in ("labels", "facies", "global"):
        regions = rig.regions(name)
        assert regions.img.shape == shape
    assert np.all(rig.regions("global").img == 0)
    assert rig.depth.img.shape == shape


def test_illumination_correction(experiment, results):
    """Uneven light is removed from the rig baseline, the facies contrast is kept.

    The gain of the light varies by up to 20 % between the left and the right edge; after
    the correction, the median colour of each layer is the same on both sides within
    2 %, and the ratio of sand to seal colour is the painted one within 3 %. A red block
    covering most of the top sand of a patch would be read as light there; left out of
    the fit by a `no_rois` box, it changes nothing (it is left out of the check too).
    Fitted on quantiles, the correction has one reference colour per layer and level;
    the light is a product, so all levels agree and the tolerances are the same.
    """
    if experiment.illumination is None:
        pytest.skip("Even light.")
    rig = Rig.load(results / "setup" / "rig")
    corrections = [
        c
        for c in rig.color_corrections
        if isinstance(c, darsia.ColorStatisticsIlluminationCorrection)
    ]
    assert len(corrections) == 1
    table = corrections[0].region_table()
    levels = experiment.quantiles or (50,)
    expected = {f"q{level:g}" for level in levels}
    for region, rows in table.groupby("region"):
        assert set(rows["reference"]) == expected, f"region {region}"
    width = experiment.layers.shape[1]
    left = np.zeros(experiment.layers.shape, dtype=bool)
    right = left.copy()
    left[:, : width // 4] = True
    right[:, -width // 4 :] = True
    clean = ~experiment.grains
    if experiment.checker is not None:
        clean &= ~experiment.checker
    raw = darsia.imread(experiment.images[0]).img
    for layer in (0, 1, 2):
        mask = (experiment.layers == layer) & clean
        for image, tol in ((raw, None), (rig.baseline.img, 0.02)):
            ratio = np.median(image[mask & left], axis=0) / np.median(
                image[mask & right], axis=0
            )
            if tol is None:
                assert np.all(ratio < 0.95), f"layer {layer}: light not uneven"
            else:
                assert ratio == pytest.approx(np.ones(3), abs=tol), f"layer {layer}"
    sand = np.median(rig.baseline.img[(experiment.layers == 0) & clean], axis=0)
    seal = np.median(rig.baseline.img[(experiment.layers == 1) & clean], axis=0)
    assert sand / seal == pytest.approx(SAND / SEAL, rel=0.03)


def test_axis_illumination_correction(experiment, results):
    """A light that mixes the channels is removed by the axis-based correction.

    Blue leaks into red, differently from left to right; the seal is bluer for its red
    than the sand, so no gain per channel removes it: after the correction from colour
    statistics alone, the red of the seal differs by about 11 % between the left and the
    right quarter. After the axis-based correction (chained, fitted on the baseline as
    the first leaves it), every layer is the same on both sides within 2 %, and the
    points along the axis of each region vary less over the patches than before.
    """
    if experiment.mixing is None:
        pytest.skip("No channel mixing.")
    rig = Rig.load(results / "setup" / "rig")
    assert [type(c) for c in rig.color_corrections] == [
        darsia.ColorStatisticsIlluminationCorrection,
        darsia.AxisIlluminationCorrection,
    ]
    width = experiment.layers.shape[1]
    left = np.zeros(experiment.layers.shape, dtype=bool)
    right = left.copy()
    left[:, : width // 4] = True
    right[:, -width // 4 :] = True
    clean = ~experiment.grains

    def mismatch(image: np.ndarray, layer: int) -> np.ndarray:
        """Left over right median colour of a layer, minus 1, per channel."""
        mask = (experiment.layers == layer) & clean
        return (
            np.median(image[mask & left], axis=0)
            / np.median(image[mask & right], axis=0)
            - 1
        )

    gain_only = rig.color_corrections[0](rig.shape_corrected_baseline).img
    assert np.abs(mismatch(gain_only, 1)).max() > 0.05, "mixing removed by the gain"
    for layer in (0, 1, 2):
        assert np.abs(mismatch(rig.baseline.img, layer)).max() < 0.02, f"layer {layer}"
    segments = pd.read_csv(
        results / "setup" / "rig" / "figures" / "axis_illumination_segments.csv"
    )
    for region, rows in segments.groupby("region"):
        misfit = rows.set_index("baseline")["misfit_median"]
        assert misfit["after"] < misfit["before"], f"region {region}"


def test_image_porosity(experiment, results):
    """Grains are not porous; most of the clean sand is.

    By construction, colours between the noise (90) and the key percentile (99.5) of the
    local distances score below 1, i.e. about 10 % of the typical pixels, plus the
    boundary band; hence 75 % for the clean sand.
    """
    porosity = darsia.imread(
        results / "setup" / "image_porosity" / "color_statistics" / "image_porosity.npz"
    ).img
    assert np.mean(porosity[experiment.grains] <= 0.9) > 0.95
    assert np.mean(porosity[~experiment.grains] > 0.9) > 0.75


def test_colour_calibration(scenario, calibrated):
    """Automatic colour paths and the default mass calibration are stored, under the
    calibrated quantity of the fluid."""
    quantity = "mass" if _fluid(scenario) == "co2" else "concentration_aq"
    folder = calibrated / "color" / "color_path" / "path"
    assert (folder / "color_paths.csv").exists()
    assert (folder / "interpolation" / quantity / "metadata.json").exists()


def test_thresholding_finds_the_gas_cap(scenario, experiment, analysed):
    """The white colour range finds the painted gas cap in every image."""
    if _fluid(scenario) == "tracer":
        pytest.skip("A tracer experiment has no gas cap.")
    for k, gas in enumerate(experiment.gas):
        detected = darsia.imread(
            analysed / "thresholding" / "npz" / "gas" / f"image_{k:03d}.npz"
        ).img.astype(bool)
        assert _iou(detected, gas) > 0.8, f"image {k}"


def test_gas_extent_in_metres(scenario, experiment, analysed):
    """The horizontal extent of the gas cap is reported in metres of the rig."""
    if _fluid(scenario) == "tracer":
        pytest.skip("A tracer experiment has no gas cap.")
    extent = pd.read_csv(analysed / "sparse_data" / "thresholding_extent.csv")
    pixel_width = experiment.size[1] / experiment.layers.shape[1]
    for k, gas in enumerate(experiment.gas):
        columns = np.flatnonzero(gas.any(axis=0))
        painted = 0.0 if len(columns) == 0 else len(columns) * pixel_width
        assert extent["gas_extent_x"][k] == pytest.approx(
            painted, abs=2 * pixel_width
        ), f"image {k}"


def test_mass_grows_with_the_injection(scenario, experiment, analysed):
    """No mass in the baseline; the detected mass grows, as the painted plume does in
    every image, while the injection pauses and stops before the last image.

    The default mass calibration is not fitted, so the amount is only checked to the
    order of magnitude (catches unit errors), not quantitatively.
    """
    if _injection(scenario) == "none":
        pytest.skip("No injection protocol; the reference pins the detected masses.")
    mass = pd.read_csv(analysed / "sparse_data" / "integrated_mass.csv")
    assert len(mass) == len(experiment.images)
    detected = mass["detected_mass_total"].to_numpy()
    exact = mass["exact_mass_total"].to_numpy()
    assert detected[0] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.diff(detected) > 0)
    ratio = detected[1:] / exact[1:]
    assert np.all((ratio > 0.2) & (ratio < 5.0)), ratio


REFERENCE = {
    "co2": {
        "detected_mass_total": [
            0, 0.0006487756349, 0.001142229965, 0.001657523047,
        ],
        "exact_mass_total": [
            0, 0.001, 0.0015, 0.002,
        ],
        "rig_detected_mass_g": [
            0, 0.0002611175634, 0.0005112504481, 0.0007599636457,
        ],
        "rig_detected_mass_aq": [
            0, 0.0003876580715, 0.0006309795172, 0.0008975594015,
        ],
    },
    "co2_changing": {
        "detected_mass_total": [
            0, 0.0006131465737, 0.001035939619, 0.001421768013,
        ],
        "exact_mass_total": [
            0, 0.001, 0.0015, 0.002,
        ],
        "rig_detected_mass_g": [
            0, 0.0002711889054, 0.0005562343687, 0.0008632589407,
        ],
        "rig_detected_mass_aq": [
            0, 0.0003419576683, 0.0004797052499, 0.0005585090727,
        ],
    },
    "tracer": {
        "detected_mass_total": [
            0, 0.3966648188, 0.690461887, 1.00144086,
        ],
        "exact_mass_total": [
            0, 0.399284, 0.598926, 0.798568,
        ],
        "rig_detected_mass_aq": [
            0, 0.3966648188, 0.690461887, 1.00144086,
        ],
        "detected_volume_total_m3": [
            0, 0.0003973761221, 0.0006917000301, 0.001003236654,
        ],
    },
}
"""Integrated masses (kg) and volumes (m3) per image of `integrated_mass.csv`, for the
scenarios with even light (the illumination scenarios have none)."""
# Without an injection protocol, the detected masses are those with it
REFERENCE["co2_without_injection"] = {
    column: values
    for column, values in REFERENCE["co2"].items()
    if not column.startswith("exact")
}
# The same injections in time since the start give the same masses
REFERENCE["co2_relative_injection"] = REFERENCE["co2"]
# The same images in time since the start give the same masses
REFERENCE["co2_relative_imaging"] = REFERENCE["co2"]
# Uniform time steps give the images the same times, so the same masses
REFERENCE["co2_uniform_time_steps"] = REFERENCE["co2"]
# The same protocol in time since the start gives the same masses
REFERENCE["co2_changing_relative"] = REFERENCE["co2_changing"]


def test_detected_amounts_only_without_injection(scenario, analysed):
    """Without an injection protocol, the mass analysis writes the detected amounts
    only: no exact amounts and no rescaling."""
    if _injection(scenario) != "none":
        pytest.skip("With an injection protocol.")
    columns = pd.read_csv(analysed / "sparse_data" / "integrated_mass.csv").columns
    found = [c for c in columns if "exact" in c or "rescaled" in c or "scaling" in c]
    assert found == []


def test_times_and_dates_of_the_results(experiment, analysed):
    """Each image has its time since the start (seconds) and its date in the results:
    the date of a dated imaging protocol, or the start plus the time of one in time
    since the start ("co2_relative_imaging", "co2_uniform_time_steps"); both agree
    here."""
    mass = pd.read_csv(analysed / "sparse_data" / "integrated_mass.csv")
    seconds = [3600 * t for t in experiment.times]
    assert mass["time"].tolist() == pytest.approx(seconds)
    assert pd.to_datetime(mass["datetime"]).tolist() == [
        START + timedelta(seconds=s) for s in seconds
    ]


def test_masses_match_the_reference(scenario, analysed):
    """The integrated masses per image match the reference values.

    The reference pins the numbers of the chain on fixed colour paths (setup, mass
    calibration, mass analysis), including the gas/aqueous split of CO2 (ROI "rig")
    and a pressure/temperature protocol that changes over time ("co2_changing"; same
    colour paths as "co2"; dated, and in time since the start in
    "co2_changing_relative"); "co2_relative_injection" has the injections of "co2"
    in time since the start, "co2_relative_imaging" its imaging protocol, and
    "co2_uniform_time_steps" that protocol from uniform time steps. Change it
    only for a deliberate change of the numbers,
    named in the commit: run with
    `DARSIA_SYNTHETIC_KEEP=<folder>` and copy the columns from
    `<folder>/<scenario>/results/sparse_data/integrated_mass.csv`.
    """
    if scenario not in REFERENCE:
        pytest.skip("No reference masses under uneven light.")
    mass = pd.read_csv(analysed / "sparse_data" / "integrated_mass.csv")
    for column, reference in REFERENCE[scenario].items():
        # The reference has 10 significant digits
        assert mass[column].tolist() == pytest.approx(
            reference, rel=1e-8, abs=1e-15
        ), column
