"""
Image porosity: which pixels show the pore space
================================================

A photo of a sand-packed rig shows the colour of the pore space, which a pH indicator
changes when CO2 dissolves, but also sand grains of other colours, reflections, and
pixels at layer boundaries that mix two sands. The *image porosity* marks each pixel of
the baseline image between 1 (the typical colour of its layer: pore space) and 0 (a
grain, a reflection, a mixed pixel). Under linear colour mixing, a value is roughly one
minus the fraction of the pixel covered by grains.

The workflows use it, when asked to, as a mask for the colour calibration and the legacy
illumination correction (``[corrections.illumination]``), and as a mask or weight for
the restoration. It is configured in the
``[image_porosity]`` section and computed by the setup step "Image porosity". This
example walks through its options on the baseline of the example images.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import darsia
from darsia.presets.workflows.config.image_porosity import ImagePorosityConfig
from darsia.presets.workflows.processing.color_statistics import (
    build_color_statistics,
)
from darsia.presets.workflows.processing.image_porosity import (
    boolean_image_porosity,
    compute_image_porosity,
)
from darsia.signals.color.statistics import ChannelQuantiles, PatchwiseColorStatistics

BRIGHTEN = 2.5
"""Display gain for the dark photo (display only)."""
SAND_TOP = 0.18
"""Fraction of the height below which the photo shows only sand: below the water
above the sand and the color checker."""


def porosity(
    options: dict,
    regions: darsia.Image | None = None,
    full: bool = False,
    photo: darsia.Image | None = None,
) -> np.ndarray:
    """Image porosity for the ``[image_porosity]`` options, of the reduced baseline or,
    with `full`, of the full-resolution one, unless another photo on the reduced grid
    is given."""
    config = ImagePorosityConfig()._load_dict(options)
    default, layers = (image, labels_full) if full else (baseline, labels)
    photo = default if photo is None else photo
    regions = layers if regions is None else regions
    return compute_image_porosity(photo, regions, layers, config).img


def share_below_one(values: np.ndarray) -> float:
    """Share of the pixels outside the boundary band that score below 1."""
    return float(np.mean(values[outside_band] < 1))


def show_photo(ax, photo, title="baseline (brightened)"):
    """A photo, brightened for display."""
    ax.imshow(np.clip(BRIGHTEN * photo, 0, 1))
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


def show_maps(maps: dict, close_up: bool = False, rows: int = 1) -> None:
    """Porosity maps side by side in one color scale, row by row.

    Overviews (reduced baseline) are drawn with averaging; close-ups (full-resolution
    maps, cut to the detail, after the photo of the detail) pixel by pixel.
    """
    panels = len(maps) + int(close_up)
    columns = -(-panels // rows)
    figsize = (4.2 * columns, 2.8 + 2.4 * (rows - 1))
    fig, axes = plt.subplots(rows, columns, figsize=figsize, layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    if close_up:
        show_photo(axes[0], image.img[detail], "baseline (detail, brightened)")
    for ax, (title, values) in zip(axes[int(close_up) :], maps.items()):
        if close_up:
            im = ax.imshow(values[detail], vmin=0, vmax=1, interpolation="nearest")
        else:
            im = ax.imshow(values, vmin=0, vmax=1, interpolation="antialiased")
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    fig.colorbar(im, ax=axes, shrink=0.9, label="image porosity")


# %%
# The baseline and its layers
# ---------------------------
# The baseline is cropped to the rig. The overview maps below are computed on a copy
# reduced to 30 % of its size, which keeps this page fast, and there single grains are
# averaged with their surroundings. The close-ups are computed at full resolution, as
# the workflows do. The layers come from the gradient-based segmentation (see
# :ref:`examples_segmentation`); in the workflows they are the ``labels`` of the rig.

image = darsia.imread(Path("..") / "images" / "baseline.jpg", dim=2)
image = image.subregion((slice(0, None), slice(55, 3140)))
baseline = darsia.resize(image, fx=0.3, fy=0.3)

labels = darsia.segment(
    baseline,
    markers_method="gradient_based",
    edges_method="gradient_based",
    verbosity=False,
    **{
        "median disk radius": 6,
        "rescaling factor": 1.0,
        "markers disk radius": 3,
        "threshold": 20,
        "gradient disk radius": 1,
    },
)

# The same layers on the full-resolution grid, for the close-ups.
labels_full = darsia.resize(
    labels, shape=image.img.shape[:2], interpolation="inter_nearest"
)

fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained")
show_photo(axes[0], baseline.img)
axes[1].imshow(labels.img, cmap="tab20", interpolation="nearest")
axes[1].set_title(f"labels ({len(np.unique(labels.img))} layers)", fontsize=10)
axes[1].set_axis_off()

# A detail inside a coarse layer with bright and dark grains, for the close-ups
# (full-resolution pixels).
detail = (slice(1433, 1700), slice(1500, 1967))

# %%
# No detection: the boundary band only
# ------------------------------------
# With ``method = "none"`` every pixel counts as porous, except the ``boundary_band``:
# pixels within that many pixels of a layer boundary, on both sides, mix the colours
# of two sands and represent neither. The band applies with every method.

no_detection = porosity({"method": "none", "boundary_band": 5})
outside_band = no_detection > 0
show_maps(
    {
        'method "none", boundary_band 0': porosity(
            {"method": "none", "boundary_band": 0}
        ),
        'method "none", boundary_band 5': no_detection,
    }
)

# %%
# Colour statistics: axial and isotropic distance
# -----------------------------------------------
# ``method = "color_statistics"`` compares each pixel with the colour distribution of
# its layer *at its location*. Per layer, the typical (median) colour and the spread
# around it are measured. A pixel closer to the typical colour than the
# ``noise_percentile`` of the distances counts as typical (1), one farther than the
# ``key_percentile`` as not (0), linear in between.
#
# * ``statistic = "axial"`` measures the distance along the main colour axis of the
#   layer, darker (``dark``) or brighter (``bright``), and off it (``side``: another
#   hue), each against its own percentiles. The three kinds of grains are judged on
#   their own scales, and each term can be switched off (``dark``, ``bright``,
#   ``side``).
# * ``statistic = "isotropic"`` measures the distance in any direction: one scale for all
#   deviations.
#
# On this image both find the same grains; axial scores more pixels below 1, mostly
# faint ones (printed: the share of the pixels outside the boundary band).

statistics = {"patches": [6, 10], "min_cover": 0.06}
axial = porosity({"method": "color_statistics", "color_statistics": statistics})
isotropic = porosity(
    {
        "method": "color_statistics",
        "color_statistics": {**statistics, "statistic": "isotropic"},
    }
)
show_maps({'statistic "axial"': axial, 'statistic "isotropic"': isotropic})
for name, values in {"axial": axial, "isotropic": isotropic}.items():
    print(f"{name:9s} below 1: {share_below_one(values):.1%} of the pixels")

# %%
# The close-up, at full resolution, shows single grains: bright specks in the photo
# become dark pixels of the image porosity.

axial_options = {"method": "color_statistics", "color_statistics": statistics}
axial_full = porosity(axial_options, full=True)
isotropic_full = porosity(
    {
        "method": "color_statistics",
        "color_statistics": {**statistics, "statistic": "isotropic"},
    },
    full=True,
)
show_maps({"axial": axial_full, "isotropic": isotropic_full}, close_up=True)

# %%
# What counts as typical: the percentiles
# ---------------------------------------
# The percentiles are in percent (0-100) of the distances in each patch and layer.
# They are relative: the image porosity marks the least typical pixels of each patch
# and layer, not the pixels beyond a fixed color difference. So a share of every patch
# scores below 1, grains or not; the map says which pixels of a patch are least
# typical, not how many grains it holds. Lower values mark more pixels. With
# ``isotropic``, about 100 minus ``noise_percentile`` percent of the pixels score below
# 1; with ``axial`` more, as the dark side, the bright side and the distance off the
# axis each have their own tail (printed: the shares at 80 and 95 on the reduced
# photo; those of the defaults, 90 and 99.5, are printed above).

for name in ("axial", "isotropic"):
    values = porosity(
        {
            "method": "color_statistics",
            "color_statistics": {
                **statistics,
                "statistic": name,
                "noise_percentile": 80,
                "key_percentile": 95,
            },
        }
    )
    print(f"{name:9s} noise 80, key 95: below 1 {share_below_one(values):.1%}")

show_maps(
    {
        "noise 90, key 99.5 (default)": axial_full,
        "noise 80, key 95": porosity(
            {
                "method": "color_statistics",
                "color_statistics": {
                    **statistics,
                    "noise_percentile": 80,
                    "key_percentile": 95,
                },
            },
            full=True,
        ),
    },
    close_up=True,
)

# %%
# Patches and the light
# ---------------------
# The light is not uniform over a rig. The statistics are therefore fitted per patch
# and layer, ``patches = [rows, cols]``, and interpolated smoothly over the image, so
# the typical color and the spread around it follow the light. The fitted typical
# brightness of the largest layer shows the trend.

fitted = build_color_statistics(
    ImagePorosityConfig()
    ._load_dict({"method": "color_statistics", "color_statistics": statistics})
    .color_statistics
)
fitted.fit(baseline, labels)
largest = np.bincount(labels.img.ravel()).argmax()
rows = np.arange(labels.img.shape[0])
cols = np.arange(labels.img.shape[1])
brightness = np.mean(
    [field(rows, cols) for field in fitted.model.median(fitted.fields[largest])], axis=0
)
brightness[labels.img != largest] = np.nan

fig, ax = plt.subplots(figsize=(5, 2.8), layout="constrained")
im = ax.imshow(brightness, cmap="gray")
ax.set_title(f"typical brightness of layer {largest}, patches [6, 10]", fontsize=10)
ax.set_axis_off()
fig.colorbar(im, ax=ax, shrink=0.9, label="mean of R, G, B")

# %%
# To check, the photo is lit by an additional, known gradient, as on the page of the
# illumination correction
# (:ref:`sphx_glr_auto_examples_corrections_plot_illumination_correction.py`): 30 %
# darker on the left, once alike in all channels (gray) and once less in green and
# blue (colored). Printed is the share of the pixels whose boolean porosity (``tol``,
# default 0.9, see below) changes. A gray light scales the distances in a patch alike,
# and the percentiles of the patch scale with them; what changes is the light within a
# patch, between the patch centers. A colored light also turns the main color axis,
# which ``axial`` fits once per layer for the whole image, so the axial score changes
# a little more.
#
# In the workflows the image porosity is computed on the baseline of the rig after its
# color corrections, so after the illumination correction
# (``[corrections.color_statistics_illumination]``) if it is active. Fitted here on the
# sand below the water and the color checker, as on that page, it takes out most of
# the colored light before the score sees it.
#
# The maps show ``axial``: the top row on the photo as taken and with the colored
# light, the bottom row on the same two photos after the illumination correction. The
# score is always computed on a photo; the correction acts on the photo, not on the
# map. The printed changes compare the two maps of a row.

height, width = labels.img.shape
y, x = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij")
lights = {
    "gray": np.repeat((0.7 + 0.3 * x)[..., None], 3, axis=-1),
    "colored": np.stack(
        [0.7 + 0.3 * x, 0.8 + 0.2 * x, 0.85 + 0.1 * x + 0.05 * y], axis=-1
    ),
}
lit = {
    name: darsia.OpticalImage(baseline.img * light, color_space="RGB")
    for name, light in lights.items()
}
sand = darsia.roi_to_mask(
    darsia.VoxelArray([[int(SAND_TOP * height), 0], [height, width]]),
    labels,
    mode="voxels",
)


def corrected(photo: darsia.Image) -> darsia.Image:
    """The photo after the illumination correction fitted on its sand."""
    medians = PatchwiseColorStatistics(
        ChannelQuantiles((50,)), patches=(6, 10), min_cover=0.06
    )
    correction = darsia.ColorStatisticsIlluminationCorrection().setup(
        photo, labels, medians, mask=sand
    )
    return correction(photo)


def changed(values: np.ndarray, other: np.ndarray, tol: float = 0.9) -> float:
    """Share of the pixels outside the boundary band whose boolean porosity differs."""
    return float(np.mean(((values > tol) != (other > tol))[outside_band]))


axial_lit = {name: porosity(axial_options, photo=photo) for name, photo in lit.items()}
for name, values in axial_lit.items():
    print(f"axial, {name} light: changed {changed(axial, values):.1%} of the pixels")
baseline_corrected = corrected(baseline)
axial_corrected = porosity(axial_options, photo=baseline_corrected)
axial_lit_corrected = porosity(axial_options, photo=corrected(lit["colored"]))
print(
    "axial, colored light, both photos corrected: changed "
    f"{changed(axial_corrected, axial_lit_corrected):.1%} of the pixels"
)
show_maps(
    {
        "photo": axial,
        "photo + colored light": axial_lit["colored"],
        "photo, illumination-corrected": axial_corrected,
        "photo + colored light, illumination-corrected": axial_lit_corrected,
    },
    rows=2,
)

# %%
# With ``patches = [1, 1]`` one typical color holds for a whole layer: where the layer
# is darker or brighter than on average, e.g. towards the left and right ends, its sand
# counts as atypical. The illumination correction does not make one patch enough: it
# takes out the light, not the variation of the sand itself (packing, grain size).
# Printed is how the share below 1 varies over the patches (6 x 10) of the largest
# layer.


def patch_shares(values: np.ndarray, layer: int) -> np.ndarray:
    """Share below 1 of the pixels of a layer outside the boundary band, per patch of
    a 6 x 10 grid (patches with at least 500 such pixels)."""
    shares = []
    for r in np.array_split(np.arange(height), 6):
        for c in np.array_split(np.arange(width), 10):
            block = np.s_[r[0] : r[-1] + 1, c[0] : c[-1] + 1]
            pixels = (labels.img[block] == layer) & outside_band[block]
            if pixels.sum() >= 500:
                shares.append(np.mean(values[block][pixels] < 1))
    return np.array(shares)


one_patch = {**axial_options, "color_statistics": {**statistics, "patches": [1, 1]}}
maps = {
    "patches [1, 1]": porosity(one_patch),
    "patches [1, 1], illumination-corrected": porosity(
        one_patch, photo=baseline_corrected
    ),
    "patches [6, 10]": axial,
}
show_maps(maps)
for name, values in maps.items():
    shares = patch_shares(values, largest)
    print(
        f"{name:38s} below 1 per patch of layer {largest}: "
        f"{shares.min():.0%} to {shares.max():.0%}"
    )

# %%
# Regions: labels, facies or global
# ---------------------------------
# ``regions`` decides which pixels are compared with each other: the ``labels``
# (default), the ``facies`` (the labels of one sand type grouped, from the ``[facies]``
# section), or one ``global`` region for the whole image. Facies give more pixels per
# patch and the same result as long as the grouped labels are the same sand. With one
# global region all sands are compared with each other, and layers of a less common
# colour drop out as a whole.

global_region = darsia.zeros_like(labels, dtype=np.uint8)
options = {"method": "color_statistics", "color_statistics": statistics}
show_maps(
    {
        'regions "labels"': axial,
        'regions "global"': porosity(options, global_region),
    }
)

# %%
# The legacy k-means method
# -------------------------
# ``method = "kmeans"`` clusters the colours per patch and layer and interpolates
# between the dominant colour (1) and an outlier colour (0). It is kept for comparison:
# it is slower, and its patches show as a patchwork.

show_maps(
    {
        'method "kmeans", patches [4, 4]': porosity(
            {"method": "kmeans", "kmeans": {"patches": [4, 4]}}
        ),
        'method "color_statistics", axial': axial,
    }
)

# %%
# Cutoff and the boolean porosity
# -------------------------------
# Values below ``cutoff`` are set to 0. The *boolean porosity*, the image porosity
# above ``tol``, is what the colour calibration and the legacy illumination correction
# (``[corrections.illumination]``) use with ``mask = "boolean_porosity"``. ``tol``
# applies when the stored porosity is read, so it changes without a new setup.

config = ImagePorosityConfig()._load_dict({**options, "tol": 0.9})
boolean = boolean_image_porosity(
    compute_image_porosity(baseline, labels, labels, config), config
)
fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained")
show_photo(axes[0], baseline.img)
axes[1].imshow(boolean.img.astype(float), cmap="gray", interpolation="antialiased")
axes[1].set_title(
    f"boolean porosity, tol 0.9: {boolean.img.mean():.0%} porous", fontsize=10
)
axes[1].set_axis_off()

# %%
# A configuration to start from
# -----------------------------
# Colour statistics with the axial distance, per label, are the recommended start. The
# setup step "Image porosity" (GUI: Setup > Image porosity) computes and stores the map:
#
# .. code-block:: toml
#
#     [image_porosity]
#     method = "color_statistics"
#     regions = "labels"
#     tol = 0.9
#     cutoff = 0.3
#     boundary_band = 5
#
#     [image_porosity.color_statistics]
#     statistic = "axial"
#     patches = [20, 20]
#     noise_percentile = 90
#     key_percentile = 99.5

# sphinx_gallery_thumbnail_number = 4
