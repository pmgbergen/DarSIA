"""
Illumination correction from colour statistics
==============================================

The light on a rig is rarely even: lamps, reflections and the camera lens make one part
of the photo brighter than another. A colour calibration then sees two colours for the
same sand, and the same CO2 concentration looks different across the rig.

One layer (facies) of sand has one true colour everywhere, so its *local* median colour,
measured per patch, follows the light; and the light does not depend on the layer. The
colour of every layer and the light of every patch are fitted together; patches that
contain two layers tie their colours together, so the light is found across layer
boundaries, not only within layers. The inverse light, one smooth gain per colour
channel, multiplies every image.
:class:`~darsia.ColorStatisticsIlluminationCorrection` does this; in the workflows it
is ``[corrections.color_statistics_illumination]``. This page shows what it does; the
model, the fit and its assumptions are written out in the Notes of the class.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import darsia
from darsia.signals.color.statistics import ArmStatistics, PatchedColorStatistics

BRIGHTEN = 2.5
"""Display gain for the dark photo (display only)."""
PATCHES = (6, 10)
"""Patches (rows, cols) of the colour statistics."""
SAND_TOP = 0.18
"""Fraction of the height below which the photo shows only sand: below the water
above the sand and the colour checker."""
SAME_SAND_POINTS = ((0.2, 0.5), (0.66, 0.6), (0.76, 0.05))
"""A point (fraction of height, width) in each of the three bright layers, which are
the same sand: the top layer and the two middle ones on either side of the fault."""


def show_photo(ax, photo, title):
    """A photo, brightened for display."""
    ax.imshow(np.clip(BRIGHTEN * photo, 0, 1))
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


def correction_for(
    photo: darsia.Image,
    regions: darsia.Image | None = None,
    references: tuple = (darsia.MedianColours(),),
) -> darsia.ColorStatisticsIlluminationCorrection:
    """Illumination correction fitted on the sand of a photo, with the layers as regions
    unless other regions are given, and the median colours unless other references are
    given."""
    statistics = PatchedColorStatistics(
        ArmStatistics(channel_quantiles=(10, 90)), patches=PATCHES, min_pixels=500
    )
    return darsia.ColorStatisticsIlluminationCorrection().setup(
        photo,
        labels if regions is None else regions,
        statistics,
        references=references,
        mask=sand,
    )


def same_sand_brightness(photo: np.ndarray) -> list[float]:
    """Median brightness (mean of R, G, B) of each of the three bright layers."""
    return [float(np.median(photo[labels.img == k].mean(axis=-1))) for k in same_sand]


def same_sand_report(name: str, photo: np.ndarray) -> None:
    """Print the brightness of the three bright layers and the ratio of the brightest
    to the darkest (1 if the same sand looks the same everywhere)."""
    values = same_sand_brightness(photo)
    print(
        f"{name:24s} bright layers {', '.join(f'{v:.3f}' for v in values)}, "
        f"brightest / darkest {max(values) / min(values):.2f}"
    )


def gain_of(correction) -> np.ndarray:
    """The gain of a correction on every pixel of the baseline grid, (H, W, 3)."""
    ones = np.ones(baseline.img.shape, dtype=np.float32)
    return correction.correct_array(ones)


def spread(photo: np.ndarray) -> float:
    """Spread of the layer colours over the rig: the median over the layers of the
    relative standard deviation of the patch medians (mean of R, G, B), in percent."""
    statistics = PatchedColorStatistics(
        ArmStatistics(), patches=PATCHES, min_pixels=500
    ).fit(darsia.OpticalImage(photo, color_space="RGB"), labels, mask=sand)
    values = []
    for k, grid in statistics.grids.items():
        own = statistics.counts[k] >= statistics.min_pixels
        if own.sum() < 3:
            continue
        medians = grid[0:3][:, own]
        values.append(np.mean(np.std(medians, axis=1) / np.mean(medians, axis=1)))
    return 100 * float(np.median(values))


# %%
# The baseline and its layers
# ---------------------------
# The baseline of the example images, cropped to the rig and reduced to 30 % of its
# size to keep this page fast. The layers come from the gradient-based segmentation
# (see :ref:`examples_segmentation`); in the workflows they are the ``labels`` of the
# rig.
#
# Only the sand tells the light: the water above it (the black band at the top) and the
# colour checker are other materials, whose colour need not follow the light alone.
# The fit is restricted to the area below them (``mask``, outlined): a box turned into
# a mask with :func:`~darsia.roi_to_mask`. Unlike leaving out labels, this does not
# depend on how well the segmentation separates them from the sand.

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

height, width = labels.img.shape
same_sand = [
    int(labels.img[int(r * height), int(c * width)]) for r, c in SAME_SAND_POINTS
]
sand = darsia.roi_to_mask(
    darsia.VoxelArray([[int(SAND_TOP * height), 0], [height, width]]),
    labels,
    mode="voxels",
)

fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained")
show_photo(axes[0], baseline.img, "baseline (brightened), fitted area outlined")
axes[0].contour(sand.img, levels=[0.5], colors="white", linewidths=1)
axes[1].imshow(labels.img, cmap="tab20", interpolation="nearest")
axes[1].set_title(f"labels ({len(np.unique(labels.img))} layers)", fontsize=10)
axes[1].set_axis_off()

# %%
# The light on the baseline
# -------------------------
# Fitted on the baseline itself, the gain shows how the light varies over this rig:
# above 1 where the photo is darker than typical, below 1 where it is brighter. The
# median colour is robust to grains as long as the pore colour dominates a patch, so
# no porosity mask is needed.

correction = correction_for(baseline)
gain = gain_of(correction)
corrected = correction(baseline)

fig, axes = plt.subplots(1, 3, figsize=(13, 2.8), layout="constrained")
show_photo(axes[0], baseline.img, "baseline")
im = axes[1].imshow(gain.mean(axis=-1), cmap="coolwarm", vmin=0.8, vmax=1.2)
axes[1].set_title("gain (mean of R, G, B)", fontsize=10)
axes[1].set_axis_off()
fig.colorbar(im, ax=axes[1], shrink=0.9)
show_photo(axes[2], corrected.img, "corrected")
print(
    f"spread of the layer colours: {spread(baseline.img):.1f} % before, "
    f"{spread(corrected.img):.1f} % after"
)

# %%
# The spread above measures each layer on its own. It does not say whether different
# layers of the *same* sand end up with the same colour. Here the three bright layers
# (the top one, and the two in the middle on either side of the fault) are one sand:

same_sand_report("uncorrected", baseline.img)
same_sand_report("corrected, layers", corrected.img)

# %%
# Same sand, one region
# ---------------------
# The light is one field, shared by all layers; each layer only has its own colour.
# Within a layer, its local medians differ only by the light, so a layer fixes the
# light between all of its patches. A patch with two layers gives both the same
# light, and so puts their light on one scale. The layers here are horizontal bands,
# so the light from top to bottom is fixed through a chain: the top bright layer is
# tied to the thick dark layer below it, that layer from its top to its bottom, and
# its bottom to the middle bright layers. The middle step assumes the dark layer has
# one true colour throughout. A real trend inside it (packing, grain size, water) is
# read as light, and the correction darkens the top bright layer, instead of matching
# it to the middle ones.
#
# Telling the fit that the three bright layers are one sand, one region with one
# colour, links the top and the middle of the rig directly. In the workflows this is
# ``regions = "facies"``: the facies group the layers by sand type. Merging is right
# only for layers of the same material in the same state; otherwise their true
# difference is read as light.

merged = labels.copy()
merged.img = np.where(np.isin(labels.img, same_sand), same_sand[0], labels.img)
corrected_merged = correction_for(baseline, merged)(baseline)
same_sand_report("corrected, merged", corrected_merged.img)

fig, axes = plt.subplots(1, 3, figsize=(13, 2.8), layout="constrained")
axes[0].imshow(merged.img, cmap="tab20", interpolation="nearest")
axes[0].set_title("regions: bright layers merged", fontsize=10)
axes[0].set_axis_off()
show_photo(axes[1], corrected.img, "corrected, layers")
show_photo(axes[2], corrected_merged.img, "corrected, bright layers merged")

# %%
# Reading the fit
# ---------------
# The fit of the layers above draws its light per patch, in percent from the mean, and
# the remaining mismatch per patch (in the workflows: ``illumination_light.jpg`` and
# ``illumination_regions.csv`` in the rig figures). The light per patch is data: each
# layer reports the light in its own patches, and a patch with several layers gets
# their weighted mean. Nothing ties neighbouring patches together, so the map may show
# steps; the gain applied to the images is the smooth interpolation of these values,
# the same for all layers.
#
# A patch with a single layer always fits exactly (zero mismatch): the light there is
# whatever the layer reports, and a true colour trend inside the layer is read as
# light. Only patches shared by layers test the model: a mismatch there means the
# layers disagree about the light, and it is the colour error left in these layers
# after the correction. A few percent is usual; a mismatch that follows the layer
# boundaries means a layer is not one colour, or the layers respond differently to
# the light.

correction.fit_figure()
print(correction.region_table().round(3).to_string(index=False))

# %%
# Only the layers inside the outlined area are fitted; the water and the colour
# checker no longer appear. Regions can also be left out by label (``ids``, in the
# workflows ``labels``); either way the gain applies to the whole image.

# %%
# A known gradient of light
# -------------------------
# To see that the correction finds the light and not the geology, the baseline is lit
# by an additional, known gradient: 30 % darker on the left in red, less in green and
# blue, and slightly darker at the top. The correction fitted on the darkened photo
# should return the baseline, i.e. its gain should be the inverse of the gradient
# times the gain of the baseline itself, up to a constant: the correction keeps the
# overall brightness of the photo it is fitted on. The ratio below is divided by its
# median; what remains is the error of the correction (largest at the borders, where
# the gain is extrapolated, and where layers fill a patch only partly).

rows, cols = np.meshgrid(
    np.linspace(0, 1, baseline.img.shape[0]),
    np.linspace(0, 1, baseline.img.shape[1]),
    indexing="ij",
)
light = np.stack(
    [0.7 + 0.3 * cols, 0.8 + 0.2 * cols, 0.85 + 0.1 * cols + 0.05 * rows], axis=-1
)
lit = darsia.OpticalImage(baseline.img * light, color_space="RGB")
lit_gain = gain_of(correction_for(lit))
recovered = lit_gain * light / gain
recovered /= np.median(recovered, axis=(0, 1))

fig, axes = plt.subplots(1, 3, figsize=(13, 2.8), layout="constrained")
show_photo(axes[0], lit.img, "baseline under the gradient")
im = axes[1].imshow(light[..., 0], cmap="coolwarm", vmin=0.6, vmax=1.4)
axes[1].set_title("gradient (red)", fontsize=10)
axes[1].set_axis_off()
fig.colorbar(im, ax=axes[1], shrink=0.9)
im = axes[2].imshow(recovered[..., 0], cmap="coolwarm", vmin=0.9, vmax=1.1)
axes[2].set_title("error: fitted / expected gain (red)", fontsize=10)
axes[2].set_axis_off()
fig.colorbar(im, ax=axes[2], shrink=0.9)
for c, name in enumerate("RGB"):
    low, high = np.percentile(recovered[..., c], [1, 99])
    print(f"{name}: fitted / expected gain between {low:.3f} and {high:.3f} (1-99 %)")

# %%
# More reference colours: the grains
# ----------------------------------
# The median is one colour per layer. The darker and brighter grains of a layer are the
# same material in every patch too, so their colours follow the same light and can
# serve as further reference colours (``references``), each with its own colour and
# all with the same light. Per-channel quantiles
# (:class:`~darsia.QuantileColours`, here the 10 % and 90 % levels) follow a light per
# channel exactly, like the median. The ends of the arms (:class:`~darsia.ArmColours`)
# lie on one colour axis per layer, which a light of changing colour turns, so they
# follow it only approximately. The gradient above is such a light (30 % in red, 10 %
# in blue), and the error of the recovered gradient shows the difference.

REFERENCES = {
    "median": (darsia.MedianColours(),),
    "median + quantiles": (darsia.MedianColours(), darsia.QuantileColours()),
    "median + arm ends": (darsia.MedianColours(), darsia.ArmColours()),
}

gains = {}
fig, axes = plt.subplots(1, 3, figsize=(13, 2.8), layout="constrained")
for ax, (name, references) in zip(axes, REFERENCES.items()):
    gains[name] = gain_of(correction_for(baseline, references=references))
    error = gain_of(correction_for(lit, references=references)) * light / gains[name]
    error /= np.median(error, axis=(0, 1))
    im = ax.imshow(error[..., 0], cmap="coolwarm", vmin=0.9, vmax=1.1)
    ax.set_title(f"error (red), {name}", fontsize=10)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.9)
    low, high = np.percentile(error[..., 0], [1, 99])
    print(f"{name:20s} red: fitted / expected gain {low:.3f}-{high:.3f} (1-99 %)")

# %%
# The fit with the quantiles reports a mismatch per reference colour (in percent).
# The dark quantiles fit worst: a little added light, such as the black level of the
# camera, is a larger part of a dark colour, so dark colours do not follow a pure
# product (assumption A2 of the class).

table = correction_for(baseline, references=REFERENCES["median + quantiles"])
table = table.region_table()
print(
    table.pivot(index="region", columns="reference", values="residual_percent").round(1)
)

# %%
# On the baseline itself, the three fits differ most in blue, with a tilt from top to
# bottom: the blue gain of the upper layers is about 10 % higher with the quantiles
# and 10-25 % with the arm ends, the middle about the same, and the bottom edge, where
# the gain is extrapolated, 10-30 % lower. Blue is the darkest channel of these sands,
# and an added offset weighs most in dark values, so there the reference colours
# disagree most about the light. Red and green differ by a few percent.

fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained")
for ax, name in zip(axes, ["median + quantiles", "median + arm ends"]):
    ratio = gains[name][..., 2] / gains["median"][..., 2]
    im = ax.imshow(ratio, cmap="coolwarm", vmin=0.8, vmax=1.25)
    ax.set_title(f"gain (blue): {name} / median", fontsize=10)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.9)

# %%
# One target per layer
# --------------------
# The typical colour is taken per layer. A correction that compares every patch with
# one mean colour of the whole image, as
# :class:`~darsia.PatchwiseIlluminationCorrection` does, also removes the difference
# between a dark and a bright layer: a patch with a dark layer is brightened as if it
# were in the shade. The colour statistics keep the layers apart, so their contrast
# survives.

patchwise = darsia.PatchwiseIlluminationCorrection(
    baseline_images=[baseline],
    labels=labels,
    nw=PATCHES[1],
    show_images=False,
)
flattened = patchwise(baseline)

fig, axes = plt.subplots(1, 3, figsize=(13, 2.8), layout="constrained")
show_photo(axes[0], baseline.img, "baseline")
show_photo(axes[1], corrected.img, "colour statistics: layers kept")
show_photo(axes[2], flattened.img, "one global mean: layers flattened")

# %%
# What this model assumes
# -----------------------
# * Each region (layer or facies) has one true colour; a real colour trend inside a
#   region is corrected away as if it were light.
# * The light multiplies each colour channel on its own: brighter or dimmer, and
#   possibly warmer or cooler, but without mixing the channels.
# * The colours the fit knows are those of the baseline. That the gain is also right
#   for other colours, such as a tracer, follows from the previous point, not from the
#   data.
# * The photos record the light as a product: no added light (stray light, black
#   level), and no tone mapping that adapts across the image (the adaptive range or HDR
#   modes of a camera should be off).
#
# The model, the fit, these assumptions and their consequences are written out with
# formulas in the Notes of :class:`~darsia.ColorStatisticsIlluminationCorrection`.

plt.show()
