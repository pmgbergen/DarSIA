"""End-to-end run of the FluidFlower workflows on a small synthetic experiment.

Setup (depth, labels, facies, rig, image porosity) -> colour calibration (automatic colour
paths, default mass calibration) -> analysis (mass, thresholding), through the same entry
points as the CLI and the GUI, on 64 x 128 pixel images (`synthetic.py`). The results are
compared with the painted ground truth.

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

from .synthetic import SAND, SEAL, SyntheticExperiment, make_synthetic_experiment

pytestmark = pytest.mark.workflow

KEEP = "DARSIA_SYNTHETIC_KEEP"


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


@pytest.fixture(
    scope="module",
    params=[
        "crop",
        "no_crop",
        "illumination",
        "illumination_no_rois",
        "illumination_quantiles",
        "illumination_axis",
    ],
)
def experiment(request, tmp_path_factory) -> SyntheticExperiment:
    """The synthetic experiment (files and ground truth), with a curvature crop of the
    full image, or without (the physical size then comes from `[rig]` alone), or with
    uneven light and the illumination correction from colour statistics (with crop),
    also with a red block in the top sand left out of the fit by `no_rois`, or fitted
    on the quantiles 10, 50 and 90 % of each layer, weighted by their sampling noise, or
    with a light that also mixes the channels and the axis-based correction after it."""
    keep = os.environ.get(KEEP)
    folder = (
        Path(keep) / request.param
        if keep
        else tmp_path_factory.mktemp(f"synthetic_{request.param}")
    )
    return make_synthetic_experiment(
        folder,
        crop=request.param != "no_crop",
        illumination=request.param.startswith("illumination"),
        checker=request.param == "illumination_no_rois",
        quantiles=(10, 50, 90) if request.param == "illumination_quantiles" else None,
        axis=request.param == "illumination_axis",
    )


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
def calibrated(experiment, results) -> Path:
    """Colour calibration without interaction: automatic colour paths, default mass."""
    ctx = prepare_analysis_context(
        cls=Rig,
        path=experiment.config,
        all=False,
        require_color_to_mass=False,
        section="calibration",
        require_results=False,
    )
    calibration_color_paths_from_context(ctx, False)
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


def test_colour_calibration(calibrated):
    """Automatic colour paths and the default mass calibration are stored."""
    folder = calibrated / "color" / "color_path" / "path"
    assert (folder / "color_paths.csv").exists()
    assert (folder / "interpolation" / "mass" / "metadata.json").exists()


def test_thresholding_finds_the_gas_cap(experiment, analysed):
    """The white colour range finds the painted gas cap in every image."""
    for k, gas in enumerate(experiment.gas):
        detected = darsia.imread(
            analysed / "thresholding" / "npz" / "gas" / f"image_{k:03d}.npz"
        ).img.astype(bool)
        assert _iou(detected, gas) > 0.8, f"image {k}"


def test_gas_extent_in_metres(experiment, analysed):
    """The horizontal extent of the gas cap is reported in metres of the rig."""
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
