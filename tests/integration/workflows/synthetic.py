"""Synthetic FluidFlower experiment for end-to-end workflow tests.

A small rig (default 64 x 128 pixels, 2 m x 1 m) with three layers with curved
interfaces: a blue sand on top, a dark blue seal, and the same blue sand below (3 labels,
2 facies). CO2 is injected below the seal; the injection images show a growing white gas
cap under the seal and a yellow aqueous halo around it, mixed linearly with the sand
colour. A tracer experiment instead shows the yellow dye over the same plume region,
without a gas cap. Static dark grains, as in real sand, are the same in every image; a
little Gaussian noise differs per image. Optionally, the light is uneven: a smooth gain per
colour channel (`ILLUMINATION`) multiplies every image, corrected by the illumination
correction from colour statistics; it may also mix the channels (`MIXING`), corrected by
the axis-based illumination correction after it; and a red block (`CHECKER`, as a colour
checker) inside the top sand of every image is left out of that fit by a `no_rois` box.

Everything is written by `make_synthetic_experiment` (no binary files in the repository):
images (PNG, lossless), the coloured segmentation, the imaging protocol (unless the
protocol setup writes it, from uniform time steps), the injection protocol (if any),
the pressure/temperature protocol if it changes over time (else constant
in the config), the facies properties and the config TOML (constant depth). The
ground truth (layers, grains, gas and aqueous masks per image) is returned for the
assertions of the tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage

SAND = np.array([0.25, 0.45, 0.75])
"""Colour of the sand (both sand layers, facies 1)."""
SEAL = np.array([0.10, 0.18, 0.42])
"""Colour of the seal (facies 2)."""
GRAIN = np.array([0.05, 0.05, 0.08])
"""Colour of the dark grains."""
GAS = np.array([0.95, 0.95, 0.95])
"""Colour of CO2(g) (white)."""
AQUEOUS = np.array([0.90, 0.80, 0.15])
"""Colour of CO2(aq) (yellow)."""
CHECKER = np.array([0.85, 0.20, 0.20])
"""Colour of a foreign block in the top sand, e.g. a colour checker (red)."""

GAS_SATURATION = 0.8
"""Fraction of the gas colour in the gas cap (linear mixing with the sand)."""
AQUEOUS_CONCENTRATION = 0.8
"""Fraction of the aqueous colour in the halo."""

START = datetime(2026, 1, 1, 10, 0, 0)
"""Date of the baseline and start of the first injection."""
STEP = timedelta(minutes=10)
"""Time between images."""
INJECTIONS = (
    (timedelta(0), timedelta(minutes=10)),
    (timedelta(minutes=15), timedelta(minutes=25)),
)
"""Injections as (start, end) since `START`: two with a pause, both ending before the
last image (30 min with the default 3 images)."""


def illumination_gain(shape: tuple[int, int]) -> np.ndarray:
    """Uneven light: a smooth gain per colour channel (H, W, 3), between 0.85 and 1.05.

    Brighter to the right and (in green) to the bottom, differently per channel.
    """
    y, x = np.meshgrid(
        np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij"
    )
    return np.stack(
        [0.85 + 0.20 * x, 0.88 + 0.12 * x + 0.05 * y, 0.90 + 0.10 * x], axis=-1
    )


MIXING = 0.06
"""Largest share of the blue channel seen in the red channel (`illumination_mixing`)."""


def illumination_mixing(shape: tuple[int, int]) -> np.ndarray:
    """Light that mixes the channels: a colour map per pixel (H, W, 3, 3).

    Blue leaks into red, from -`MIXING` at the left edge to +`MIXING` at the right
    (as two lamps of different spectra seen through camera channels with overlapping
    sensitivities). The seal is bluer for its red than the sand, so the red of the two
    changes by different factors: no gain per channel removes it.
    """
    x = np.linspace(-1, 1, shape[1])
    mixing = np.broadcast_to(np.eye(3), (*shape, 3, 3)).copy()
    mixing[..., 0, 2] = MIXING * x[None, :]
    return mixing


# Pure colours of the coloured segmentation (see `darsia.label_image`).
_SEGMENTATION_COLOURS = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]


@dataclass
class SyntheticExperiment:
    """Files and ground truth of a synthetic experiment."""

    folder: Path
    """Root folder (images, metadata, results, config)."""
    config: Path
    """Config TOML."""
    images: list[Path]
    """Baseline first, then the injection images (time order)."""
    times: list[float]
    """Hours since the start of the injection, per image."""
    layers: np.ndarray
    """Painted layers (H, W): 0 top sand, 1 seal, 2 bottom sand."""
    grains: np.ndarray
    """Dark grains (H, W), bool; the same in every image."""
    gas: list[np.ndarray] = field(default_factory=list)
    """Gas cap per image (H, W), bool; empty for the baseline."""
    aqueous: list[np.ndarray] = field(default_factory=list)
    """Aqueous halo per image (H, W), bool, without the gas cap."""
    size: tuple[float, float] = (1.0, 1.0)
    """Physical size (height, width) of the rig in metres."""
    illumination: np.ndarray | None = None
    """Gain of the uneven light (H, W, 3), if any (`illumination_gain`)."""
    mixing: np.ndarray | None = None
    """Channel mixing of the light (H, W, 3, 3), after the gain, if any
    (`illumination_mixing`)."""
    checker: np.ndarray | None = None
    """Red block (H, W), bool, if any; the same in every image."""
    quantiles: tuple[float, ...] | None = None
    """Quantile levels of the illumination fit, if not the default median."""


def _interfaces(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the top and bottom interface of the seal per column."""
    height, width = shape
    x = np.arange(width) / width
    top = height * (0.30 + 0.06 * np.sin(2 * np.pi * x) + 0.05 * x)
    bottom = top + height * (0.16 + 0.03 * np.cos(3 * np.pi * x))
    return top, bottom


def _plume(
    shape: tuple[int, int], bottom: np.ndarray, step: int
) -> tuple[np.ndarray, np.ndarray]:
    """Gas cap under the seal and aqueous halo around it after `step` time steps."""
    height, width = shape
    rows, cols = np.mgrid[:height, :width]
    centre = width / 2
    half_width = width * 0.08 * step
    depth = height * 0.10
    below_seal = rows >= bottom[None, :]
    gas = (
        below_seal
        & (rows < bottom[None, :] + depth)
        & (np.abs(cols - centre) < half_width)
    )
    # Halo: within a growing distance of the gas cap, and a rising column above the
    # injection point at the bottom centre.
    distance = scipy.ndimage.distance_transform_edt(~gas)
    column = (np.abs(cols - centre) < width * 0.03) & (rows > bottom[None, :])
    aqueous = below_seal & ((distance < 1.5 + 1.5 * step) | column) & ~gas
    return gas, aqueous


def _write_png(path: Path, rgb: np.ndarray) -> None:
    """8-bit RGB PNG."""
    data = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(data, cv2.COLOR_RGB2BGR))


def _toml_path(path: Path) -> str:
    return path.as_posix()


def _hh_mm_ss(delta: timedelta) -> str:
    seconds = int(delta.total_seconds())
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def make_synthetic_experiment(
    folder: Path,
    shape: tuple[int, int] = (64, 128),
    num_images: int = 3,
    seed: int = 0,
    noise: float = 0.01,
    grain_fraction: float = 0.02,
    crop: bool = True,
    fluid: str = "co2",
    pressure_temperature: str = "constant",
    injection: str = "dated",
    imaging: str = "dated",
    illumination: bool = False,
    checker: bool = False,
    quantiles: tuple[float, ...] | None = None,
    axis: bool = False,
) -> SyntheticExperiment:
    """Write a synthetic experiment to `folder`.

    Parameters
    ----------
    folder : Path
        Root folder; created if missing.
    shape : tuple[int, int]
        Image size (rows, cols).
    num_images : int
        Injection images after the baseline.
    seed : int
        Seed of grains and noise.
    noise : float
        Standard deviation of the Gaussian noise (colours in [0, 1]).
    grain_fraction : float
        Fraction of pixels showing a dark grain.
    crop : bool
        Whether the config has a curvature crop of the full image (which sets the
        physical size); without it, the size comes from `[rig]` alone.
    fluid : str
        "co2" (gas cap and aqueous halo, mass rate) or "tracer" (yellow dye over the
        plume region, no gas, volume rate).
    pressure_temperature : str
        "constant" (1.013 bar, 20 C in the config), "changing" (a dated protocol file
        from 1.0 bar, 20 C at the start to 1.2 bar, 30 C at the last image) or
        "changing relative" (the same, in time since the start, `time_hh:mm:ss`).
    injection : str
        The injection protocol of `INJECTIONS`: "dated" (dates under `start` and
        `end`; time zero is the start of the first injection), "relative" (the same,
        in time since the start, `start_hh:mm:ss` and `end_hh:mm:ss`; time zero is
        the baseline, the default) or "none" (no protocol; the config keeps the
        defaults). The baseline is also the start of the first injection: the same
        time axis in all three.
    imaging : str
        The imaging protocol: "dated" (dates under `datetime`, as the modes exif and
        ctime write), "relative" (the same images in time since the start,
        `time_hh:mm:ss`) or "uniform" (no file: the mode "Uniform time steps", with
        the first image at time 0 and `STEP` between images; the protocol setup writes
        the protocol, in time since the start). A relative or uniform imaging protocol
        needs the dated injection: its rule "injection start" (`START`) defines the
        start, since the rules that read dates of images ("baseline", the default
        otherwise) refuse times since the start.
    illumination : bool
        Whether the light is uneven (`illumination_gain` multiplies every image) and the
        config has an illumination correction from colour statistics.
    checker : bool
        Whether a red block (`CHECKER`) covers most of the top sand in the top left
        patch of the illumination fit, in every image; with `illumination`, a `no_rois`
        box (`[[roi]] checker`) leaves it out of the fit.
    quantiles : tuple[float, ...], optional
        With `illumination`, quantile levels (percent) the light is fitted on, weighted
        by their sampling noise (`quantile_weights = "normal"`); default: the median.
    axis : bool
        With `illumination`, whether the light also mixes the channels
        (`illumination_mixing`, after the gain) and the config has the axis-based
        illumination correction after the one from colour statistics.

    Returns
    -------
    SyntheticExperiment
        Paths and ground truth.

    """
    if axis and not illumination:
        raise ValueError("axis requires illumination.")
    folder = Path(folder)
    images_folder = folder / "images"
    meta = folder / "meta"
    results = folder / "results"
    for f in (images_folder, meta, results):
        f.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    height, width = shape

    # Layers and the clean background.
    top, bottom = _interfaces(shape)
    rows = np.arange(height)[:, None]
    layers = np.where(rows < top[None, :], 0, np.where(rows < bottom[None, :], 1, 2))
    background = np.where((layers == 1)[..., None], SEAL, SAND)
    grains = rng.random(shape) < grain_fraction
    block = None
    if checker:
        block = np.zeros(shape, dtype=bool)
        block[
            int(0.03 * height) : height // 4, int(0.03 * width) : int(0.23 * width)
        ] = 1
        grains &= ~block
        background[block] = CHECKER
    background[grains] = GRAIN

    # Coloured segmentation (pure colours per layer).
    segmentation = np.zeros((height, width, 3))
    for layer, colour in enumerate(_SEGMENTATION_COLOURS):
        segmentation[layers == layer] = colour
    _write_png(meta / "segmentation.png", segmentation)

    # Images: baseline and injection images.
    experiment = SyntheticExperiment(
        folder=folder,
        config=folder / "config.toml",
        images=[],
        times=[],
        layers=layers,
        grains=grains,
        illumination=illumination_gain(shape) if illumination else None,
        mixing=illumination_mixing(shape) if axis else None,
        checker=block,
        quantiles=quantiles,
    )
    for k in range(num_images + 1):
        image = background.copy()
        if k == 0:
            gas = np.zeros(shape, dtype=bool)
            aqueous = np.zeros(shape, dtype=bool)
        else:
            gas, aqueous = _plume(shape, bottom, k)
            if fluid == "tracer":
                # The dye fills the whole plume region; there is no gas phase.
                aqueous = gas | aqueous
                gas = np.zeros(shape, dtype=bool)
            # Grains stay visible; the fluids fill the pore space around them.
            gas &= ~grains
            aqueous &= ~grains
            image[gas] = (1 - GAS_SATURATION) * image[gas] + GAS_SATURATION * GAS
            image[aqueous] = (1 - AQUEOUS_CONCENTRATION) * image[
                aqueous
            ] + AQUEOUS_CONCENTRATION * AQUEOUS
        if experiment.illumination is not None:
            image = image * experiment.illumination
        if experiment.mixing is not None:
            image = np.einsum("hwij,hwj->hwi", experiment.mixing, image)
        image = image + rng.normal(0, noise, image.shape)
        path = images_folder / f"image_{k:03d}.png"
        _write_png(path, image)
        experiment.images.append(path)
        experiment.times.append(k * STEP.total_seconds() / 3600)
        experiment.gas.append(gas)
        experiment.aqueous.append(aqueous)

    # Protocols.
    stamp = "%Y-%m-%d %H:%M:%S"
    imaging_csv = meta / "imaging.csv"
    if imaging == "uniform":
        # No file: the protocol setup writes it, and would not overwrite one.
        imaging_mode = "Uniform time steps"
    else:
        imaging_mode = "Load from CSV"
        if imaging == "dated":
            header = "datetime"
            values = [(START + k * STEP).strftime(stamp) for k in range(num_images + 1)]
        else:
            header = "time_hh:mm:ss"
            values = [_hh_mm_ss(k * STEP) for k in range(num_images + 1)]
        imaging_csv.write_text(
            f"path,{header}\n"
            + "".join(f"{p.name},{v}\n" for p, v in zip(experiment.images, values))
        )
    end = START + num_images * STEP
    if injection == "none":
        injection_config = ""
    else:
        injection_csv = meta / "injection.csv"
        # A mass rate for CO2; a volume rate for the tracer (its mass is matched by
        # volume), about the pore volume the painted dye fills per 10 minutes.
        rate = "rate_g/min\n0.1" if fluid == "co2" else "rate_ml/min\n40.0"
        rate_column, rate_value = rate.split("\n")
        if injection == "dated":
            columns = "start,end"
            times = [
                ((START + a).strftime(stamp), (START + b).strftime(stamp))
                for a, b in INJECTIONS
            ]
            rule = 'experiment_start = "injection start"\n'
        else:
            columns = "start_hh:mm:ss,end_hh:mm:ss"
            times = [(_hh_mm_ss(a), _hh_mm_ss(b)) for a, b in INJECTIONS]
            # The default rule, the baseline: also the start of the first injection
            rule = ""
        injection_csv.write_text(
            f"id,location_x,location_y,{columns},{rate_column}\n"
            + "".join(
                f"{i},1.0,0.1,{a},{b},{rate_value}\n"
                for i, (a, b) in enumerate(times, start=1)
            )
        )
        injection_config = (
            'injection_mode = "Load from CSV"\n'
            + rule
            + f'injection = "{_toml_path(injection_csv)}"'
        )
    if pressure_temperature in ("changing", "changing relative"):
        if pressure_temperature == "changing":
            header, first = "datetime", START.strftime(stamp)
            last = end.strftime(stamp)
        else:
            header, first = "time_hh:mm:ss", "00:00:00"
            last = _hh_mm_ss(end - START)
        protocol = meta / "pressure_temperature.csv"
        protocol.write_text(
            f"{header},pressure_bar,temperature_celsius,pressure_gradient_bar,"
            "temperature_gradient_celsius\n"
            f"{first},1.0,20.0,0.0,0.0\n"
            f"{last},1.2,30.0,0.0,0.0\n"
        )
        pressure_temperature_config = (
            'pressure_temperature_mode = "Load from CSV"\n'
            f'pressure_temperature = "{_toml_path(protocol)}"'
        )
    else:
        pressure_temperature_config = (
            'pressure_temperature_mode = "constant"\n'
            "pressure_bar = 1.013\n"
            "temperature_celsius = 20.0"
        )

    # Rig metadata: facies properties (the depth is constant, in the config).
    rig_width, rig_height = 2.0, 1.0
    facies_props = meta / "facies.csv"
    facies_props.write_text("id,porosity,permeability\n1,0.44,1e-9\n2,0.30,1e-11\n")

    # Config.
    images = _toml_path(images_folder)
    uniform_section = (
        f"""
[protocols.imaging_first_image_time]
"{images}" = "0"

[protocols.imaging_time_step]
"{images}" = "{_hh_mm_ss(STEP)}"
"""
        if imaging == "uniform"
        else ""
    )
    last = f"00:{10 * num_images:02d}:00"
    active = (
        ["curvature"]
        + (["color_statistics_illumination"] if illumination else [])
        + (["axis_illumination"] if axis else [])
    )
    active_toml = ", ".join(f'"{name}"' for name in active)
    # The no_rois box covers the block (physical x to the right, y up from the bottom).
    checker_section = (
        f"""no_rois = ["checker"]

[[roi]]
name = "checker"
corner_1 = [0.0, 0.7]
corner_2 = [{0.25 * rig_width}, {rig_height}]
"""
        if checker
        else ""
    )
    quantiles_section = (
        f"""quantiles = {list(quantiles)}
quantile_weights = "normal"
"""
        if quantiles
        else ""
    )
    # The image is small (patches of a few raster cells at the default map resolution):
    # evaluate the maps at every pixel.
    illumination_section = (
        f"""
[corrections.color_statistics_illumination]
patches = [2, 4]
min_cover = 0.1
map_resolution = 1.0
{quantiles_section}{checker_section}"""
        if illumination
        else ""
    )
    # Axis patches finer than the gain's, a small cover: the thin seal then has points
    # of its own in most patches. A patch of the sand alone fixes the map only along the
    # sand colours and would turn the seal colour.
    if axis:
        illumination_section += """
[corrections.axis_illumination]
patches = [4, 4]
min_cover = 0.06
map_resolution = 1.0
"""
    corrections = (
        f"""
[corrections]
active = [{active_toml}]

[corrections.curvature]
active = ["crop"]

[corrections.curvature.crop]
top_left = [0, 0]
bottom_left = [{height - 1}, 0]
bottom_right = [{height - 1}, {width - 1}]
top_right = [0, {width - 1}]
width = {rig_width}
height = {rig_height}
in_meters = true
{illumination_section}"""
        if crop
        else ""
    )
    experiment.size = (rig_height, rig_width)
    experiment.config.write_text(
        f"""
[data]
folders = ["{images}"]
format = "png"
baseline = "{_toml_path(experiment.images[0])}"
results = "{_toml_path(results)}"

[[data_interval]]
name = "all"
start = "00:00:00"
end = "{last}"
step = "00:10:00"
tol = "00:01:00"

[[data_interval]]
name = "injection"
start = "00:10:00"
end = "{last}"
step = "00:10:00"
tol = "00:01:00"

[protocols]
imaging_mode = "{imaging_mode}"
{injection_config}
{pressure_temperature_config}

[protocols.imaging]
"{images}" = "{_toml_path(imaging_csv)}"
{uniform_section}
[physics]
fluid = "{fluid}"

[rig]
dim = 2
width = {rig_width}
height = {rig_height}
{corrections}
[depth]
measurements_mode = "constant"
constant_depth = 0.01

[labeling]
colored_image = "{_toml_path(meta / "segmentation.png")}"

[facies]
props = "{_toml_path(facies_props)}"

[facies.1]
labels = [1, 3]

[facies.2]
labels = [2]

[image_porosity]
method = "color_statistics"
regions = "labels"
boundary_band = 1

[image_porosity.color_statistics]
patches = [2, 4]
min_cover = 0.1

[[color_path]]
name = "path"
basis = "facies"
reference_label = 1

[[roi]]
name = "rig"
corner_1 = [0.0, 0.0]
corner_2 = [{rig_width}, {rig_height}]

[[color_range]]
name = "white"
color_space = "HSV"
basis = "global"
range = [[0.0, 1.0], [0.0, 0.25], [0.7, 1.0]]

[calibration.color]
embedding = "path"
data_selection = ["injection"]

[calibration.color.color_path]
calibration_mode = "auto"

[calibration.mass]
embedding = "path"
data_selection = ["injection"]

[analysis.mass]
color = "path"
data_selection = ["all"]
roi = ["rig"]
formats = []

[analysis.thresholding]
data_selection = ["all"]
formats = ["npz"]

[[analysis.thresholding.layers]]
name = "gas"
mode = "white"
threshold_min = 0.5
"""
    )
    return experiment
