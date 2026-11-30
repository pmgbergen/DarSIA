"""End-to-end run of the FluidFlower workflows on a small synthetic experiment.

Setup (depth, labels, facies, rig, image porosity) -> colour calibration (automatic colour
paths, default mass calibration) -> analysis (mass, thresholding), through the same entry
points as the CLI and the GUI, on 64 x 128 pixel images (`synthetic.py`), for CO2
(with a constant and with a changing pressure/temperature) and for a tracer. The
results are compared with the painted ground truth, and the integrated masses with
reference values.

Run alone with `uv run pytest -m workflow`. With the environment variable
`DARSIA_SYNTHETIC_KEEP=<folder>` the experiment and its results are written there (and
kept) instead of a temporary folder, e.g. to open `<folder>/config.toml` in the GUI.
"""

import os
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
from darsia.presets.workflows.rig import Rig
from darsia.presets.workflows.setup.setup_depth import setup_depth_map
from darsia.presets.workflows.setup.setup_facies import setup_facies
from darsia.presets.workflows.setup.setup_image_porosity import setup_image_porosity
from darsia.presets.workflows.setup.setup_labeling import segment_colored_image
from darsia.presets.workflows.setup.setup_protocols import setup_imaging_protocol
from darsia.presets.workflows.setup.setup_rig import setup_rig
from darsia.presets.workflows.user_interface_analysis import run_analysis

from .synthetic import SyntheticExperiment, make_synthetic_experiment

pytestmark = pytest.mark.workflow

KEEP = "DARSIA_SYNTHETIC_KEEP"

REFERENCE_FOLDER = Path(__file__).parent / "reference"
"""Fixed colour paths per fluid, for the reference masses."""


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


SCENARIOS = {
    "co2": dict(crop=True, fluid="co2", pressure_temperature="constant"),
    "co2_changing": dict(crop=False, fluid="co2", pressure_temperature="changing"),
    "tracer": dict(crop=False, fluid="tracer", pressure_temperature="constant"),
}
"""Synthetic experiments: CO2 with a curvature crop of the full image; CO2 without a
crop (the physical size then comes from `[rig]` alone) and with a pressure/temperature
protocol that changes over time; a tracer without a crop."""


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

    The automatic colour paths are then replaced by fixed ones (`reference/`), the
    automatic ones of darsia's environment on 2026-11-30: the automatic colour path
    (`LocallyLinearEmbedding` of scikit-learn) depends on the library versions, and
    the masses are compared with reference values (`test_masses_match_the_reference`).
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
    fixed = REFERENCE_FOLDER / f"color_paths_{SCENARIOS[scenario]['fluid']}.csv"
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
    quantity = "mass" if SCENARIOS[scenario]["fluid"] == "co2" else "concentration_aq"
    folder = calibrated / "color" / "color_path" / "path"
    assert (folder / "color_paths.csv").exists()
    assert (folder / "interpolation" / quantity / "metadata.json").exists()


def test_thresholding_finds_the_gas_cap(scenario, experiment, analysed):
    """The white colour range finds the painted gas cap in every image."""
    if SCENARIOS[scenario]["fluid"] == "tracer":
        pytest.skip("A tracer experiment has no gas cap.")
    for k, gas in enumerate(experiment.gas):
        detected = darsia.imread(
            analysed / "thresholding" / "npz" / "gas" / f"image_{k:03d}.npz"
        ).img.astype(bool)
        assert _iou(detected, gas) > 0.8, f"image {k}"


def test_gas_extent_in_metres(scenario, experiment, analysed):
    """The horizontal extent of the gas cap is reported in metres of the rig."""
    if SCENARIOS[scenario]["fluid"] == "tracer":
        pytest.skip("A tracer experiment has no gas cap.")
    extent = pd.read_csv(analysed / "sparse_data" / "thresholding_extent.csv")
    pixel_width = experiment.size[1] / experiment.layers.shape[1]
    for k, gas in enumerate(experiment.gas):
        columns = np.flatnonzero(gas.any(axis=0))
        painted = 0.0 if len(columns) == 0 else len(columns) * pixel_width
        assert extent["gas_extent_x"][k] == pytest.approx(
            painted, abs=2 * pixel_width
        ), f"image {k}"


def test_mass_grows_with_the_injection(experiment, analysed):
    """No mass in the baseline; the detected mass grows with the injected one.

    The default mass calibration is not fitted, so the amount is only checked to the
    order of magnitude (catches unit errors), not quantitatively.
    """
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
            0, 0.001, 0.002, 0.003,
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
            0, 0.001, 0.002, 0.003,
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
            0, 0.399284, 0.798568, 1.197852,
        ],
        "rig_detected_mass_aq": [
            0, 0.3966648188, 0.690461887, 1.00144086,
        ],
        "detected_volume_total_m3": [
            0, 0.0003973761221, 0.0006917000301, 0.001003236654,
        ],
    },
}
"""Integrated masses (kg) and volumes (m3) per image of `integrated_mass.csv`."""


def test_masses_match_the_reference(scenario, analysed):
    """The integrated masses per image match the reference values.

    The reference pins the numbers of the chain on fixed colour paths (setup, mass
    calibration, mass analysis), including the gas/aqueous split of CO2 (ROI "rig")
    and a pressure/temperature protocol that changes over time ("co2_changing"; same
    colour paths as "co2"). Change it only for a deliberate change of the numbers,
    named in the commit: run with
    `DARSIA_SYNTHETIC_KEEP=<folder>` and copy the columns from
    `<folder>/<scenario>/results/sparse_data/integrated_mass.csv`.
    """
    mass = pd.read_csv(analysed / "sparse_data" / "integrated_mass.csv")
    for column, reference in REFERENCE[scenario].items():
        # Windows and Linux agree to 1e-11 (2026-11-30); the reference has 10 digits
        assert mass[column].tolist() == pytest.approx(
            reference, rel=1e-8, abs=1e-15
        ), column
