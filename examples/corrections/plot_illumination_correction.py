"""
Illumination correction from color statistics
==============================================

The light on a rig is rarely even: lamps, reflections and the camera lens make one part
of the photo brighter than another. A color calibration then sees two colors for the
same sand, and the same CO2 concentration looks different across the rig.

One layer (facies) of sand has the same colors everywhere, so its *local* median color,
measured per patch, follows the light; and the light does not depend on the layer. The
color of every layer and the light of every patch are fitted together on the baseline;
patches that contain two layers tie their colors together, so the light is found
across layer boundaries, not only within layers. The inverse light, one smooth gain
per color channel, multiplies every image. As each layer keeps its own color, the
contrast between dark and bright layers survives, unlike with a correction towards one
mean color of the whole image (:class:`~darsia.PatchwiseIlluminationCorrection`).

In the workflows this is ``[corrections.color_statistics_illumination]``
(:class:`~darsia.ColorStatisticsIlluminationCorrection`); a light that also mixes the
color channels is left to ``[corrections.axis_illumination]``
(:class:`~darsia.AxisIlluminationCorrection`, at the end of this page). Each section
shows one aspect on an example photo, with the config keys and the figures the
workflows save in the rig figures (``setup/rig/figures/``); "Settings at a glance"
sums them up. The model, the fit and its assumptions are written out with formulas in
the Notes of the two classes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import darsia
from darsia.corrections.color.axisilluminationcorrection import segment_report
from darsia.signals.color.statistics import (
    AxialDistance,
    AxisQuantiles,
    ChannelQuantiles,
    PatchwiseColorStatistics,
)

BRIGHTEN = 2.5
"""Display gain for the dark photo (display only)."""
PATCHES = (6, 10)
"""Patches (rows, cols) of the color statistics."""
SAND_TOP = 0.18
"""Fraction of the height below which the photo shows only sand: below the water
above the sand and the color checker."""
SAME_SAND_POINTS = ((0.2, 0.5), (0.66, 0.6), (0.76, 0.05))
"""A point (fraction of height, width) in each of the three bright layers, which are
the same sand: the top layer and the two middle ones on either side of the fault."""
AXIS_PATCHES = (4, 6)
"""Patches (rows, cols) of the axis correction: coarser than those of the gain."""
MIXING = 0.06
"""Share of red added to blue by the mixing light, from -6 % (left) to +6 % (right)."""


def show_photo(ax, photo, title):
    """A photo, brightened for display."""
    ax.imshow(np.clip(BRIGHTEN * photo, 0, 1))
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


def correction_for(
    photo: darsia.Image,
    regions: darsia.Image | None = None,
    references: tuple = (darsia.QuantileColors((50,)),),
    model=None,
) -> darsia.ColorStatisticsIlluminationCorrection:
    """Illumination correction fitted on the sand of a photo, with the layers as regions
    unless other regions are given, and the median colors (the 50 % quantiles) unless
    other references are given; the statistic is per-channel quantiles unless another
    model is given."""
    statistics = PatchwiseColorStatistics(
        ChannelQuantiles((10, 25, 50, 75, 90)) if model is None else model,
        patches=PATCHES,
        min_cover=0.06,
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


# %%
# The baseline and the fitted area
# --------------------------------
# The baseline of the example images, cropped to the rig and reduced to 30 % of its
# size to keep this page fast. The layers come from the gradient-based segmentation
# (see :ref:`examples_segmentation`); in the workflows they are the labels of the rig,
# grouped by sand type in the facies (``regions``, see "Same sand, one region").
#
# Only the sand tells the light: the water above it (the black band at the top) and the
# color checker are other materials, whose color need not follow the light alone. The
# fit is restricted to the area below them (outlined). Here this is a box turned into a
# mask with :func:`~darsia.roi_to_mask`; in the workflows it is ``rois`` (fit inside)
# and ``no_rois`` (never fit on), keys of ``[[roi]]`` boxes or polygons. Unlike leaving
# out layers by their IDs (``labels``), this does not depend on how well the
# segmentation separates the water and the checker from the sand. Either way, the gain
# applies to the whole image.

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
# workflows save it as ``illumination_gain.jpg``, and the corrected baseline, with the
# edge of the fitted area, as ``illumination_corrected_baseline.jpg``. The gain follows
# the median color of each layer per patch (``quantiles = [50]``, the default), which is
# robust to grains as long as the pore color dominates a patch, so no porosity mask is
# needed.
#
# How much the correction removes is measured by the spread of each layer's color over
# its patches: before the correction it is the light the layer sees over the rig, after
# it the color error left. Printed is the mean over the layers, weighted by their
# pixels, per channel: here it drops from 12-17 % to 2-4 %. The workflows log the same
# and list it per layer in ``illumination_regions.csv`` (next section).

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
fit_table = correction.region_table()
for c in "rgb":
    before, after = (
        np.average(fit_table[f"{name}_{c}_percent"], weights=fit_table["pixels"])
        for name in ("before", "after")
    )
    print(f"{c.upper()}: spread of the layer colors {before:.1f} % -> {after:.1f} %")

# %%
# Reading the fit
# ---------------
# The workflows save the fit as ``illumination_light.jpg`` (the figure below) and
# ``illumination_regions.csv`` (the table below, its relative columns). The figure
# shows, per channel, the light per patch in percent from the mean, and the remaining
# mismatch per patch. The light per patch is data: each layer reports the light in its
# own patches, and a patch with several layers gets their weighted mean, so the map may
# show steps. The gain applied to the images is the smooth interpolation of these
# values, the same for all layers.
#
# A patch with a single layer always fits exactly (zero mismatch): the light there is
# whatever the layer reports. Only patches shared by layers test the fit: a mismatch
# there means the layers disagree about the light, and it is the color error left in
# them. A few percent is usual. Warning signs are a mismatch that follows the layer
# boundaries, and a layer with a large spread after the correction: the layer is not
# one color (e.g. a color checker inside a facies), or the light is not a pure gain
# there (stray light).
#
# The table lists per layer its pixels, its patches and, per channel, the spread over
# its patches before (``before_r_percent``, ...) and after the correction
# (``after_r_percent``, ...); ``before_r``, ``after_r``, ... give the same in color
# units. As the mismatch is zero in patches with a single layer, the spread after the
# correction is a lower bound of the error for other colors. Only the layers inside the
# fitted area appear: the water and the color checker are not fitted.

correction.fit_figure()
print(
    fit_table.filter(regex="region|pixels|patches|percent")
    .round(1)
    .to_string(index=False)
)

# %%
# Same sand, one region
# ---------------------
# The spread measures each layer on its own. It does not say whether different layers
# of the *same* sand end up with the same color. Here the three bright layers (the top
# one, and the two in the middle on either side of the fault) are one sand:

same_sand_report("uncorrected", baseline.img)
same_sand_report("corrected, layers", corrected.img)

# %%
# The light between two layers is fixed only through the patches they share. The
# layers here are horizontal bands, so the light from the top to the middle passes
# through the thick dark layer in between, which the fit takes as one color throughout.
# A real trend inside it (packing, grain size, water) is read as light: the correction
# darkens the top bright layer further, instead of matching it to the middle ones.
#
# Telling the fit that the three bright layers are one sand, one region with one color,
# links the top and the middle of the rig directly. In the workflows this is
# ``regions = "facies"`` (the default): the facies group the labels by sand type, while
# ``regions = "labels"`` fits each layer on its own. Merge only layers of the same
# material in the same state; otherwise their true difference is read as light.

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
# A known gradient of light
# -------------------------
# To check that the correction finds the light and not the geology, the baseline is lit
# by an additional, known gradient: 30 % darker on the left in red, less in green and
# blue, and slightly darker at the top. The correction fitted on the darkened photo
# should undo it: its gain should be the inverse of the gradient times the gain of the
# baseline itself, up to a constant (the correction keeps the overall brightness). The
# ratio of the two, divided by its median, is the error of the correction: here within
# about 2.5 %, largest at the borders, where the gain is extrapolated, and where layers
# fill a patch only partly.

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
# More reference colors: the grains
# ---------------------------------
# A layer is not one color but one color *distribution*, the same in every patch: pores
# and grains, darker and brighter. The median is one point of it. Further points, the
# darker and brighter grains, follow the same light and can serve as further reference
# colors, each with its own color and all with the same light; each is compared only
# with itself across patches (the 10 % quantile of a layer with its 10 % quantile
# elsewhere). In the workflows they are the ``quantiles``, levels in percent per
# channel; in Python, the ``references`` of the setup (:class:`~darsia.QuantileColors`).
#
# The levels sample the quantile function of a layer, the inverse of its cumulative
# histogram: ``[10, 50, 90]`` is a coarse histogram of the layer, ``[10, 25, 50, 75,
# 90]`` a finer one. A gain moves each quantile with the light, while the count of a
# fixed color bin would not. Matching two distributions in the Wasserstein-2 sense
# compares their quantile functions level by level, so the correction matches the
# histograms of all layers in a patch under one gain: histogram matching under a gain.
#
# Five variants are fitted on the baseline and on the photo under the known gradient;
# shown is the error of the recovered gradient in red:
#
# * ``quantiles = [50]``, the median (default);
# * ``quantiles = [10, 50, 90]``;
# * ``quantiles = [10, 25, 50, 75, 90]``;
# * ``quantiles = [10, 50, 90]`` with ``quantile_weights = "normal"``: the levels count
#   by their sampling noise (0.54 at 10 and 90 %, 1 at the median);
# * the median and points on the main color axis of each layer
#   (:class:`~darsia.AxisColors`), not available in the workflows. They need the axis of
#   :class:`~darsia.signals.color.statistics.AxialDistance` instead of the per-channel
#   quantiles, and follow a light of changing color only approximately, because such a
#   light turns the axis.
#
# All quantile variants recover the gradient as well as the median; the axis points
# less well, as the gradient changes the color of the light (30 % in red, 10 % in blue).

REFERENCES = {
    "quantiles [50] (median)": (darsia.QuantileColors((50,)),),
    "quantiles [10, 50, 90]": (darsia.QuantileColors((10, 50, 90)),),
    "quantiles [10, 25, 50, 75, 90]": (darsia.QuantileColors((10, 25, 50, 75, 90)),),
    "quantiles [10, 50, 90], normal": (
        darsia.QuantileColors((10, 50, 90), weight=darsia.normal_quantile_weight),
    ),
    "median + axis points": (darsia.MedianColors(), darsia.AxisColors()),
}
MODELS = {"median + axis points": AxialDistance()}

gains = {}
fig, axes = plt.subplots(2, 3, figsize=(13, 5.2), layout="constrained")
axes = axes.ravel()
axes[-1].set_axis_off()
for ax, (name, references) in zip(axes, REFERENCES.items()):
    model = MODELS.get(name)
    gains[name] = gain_of(correction_for(baseline, references=references, model=model))
    error = (
        gain_of(correction_for(lit, references=references, model=model))
        * light
        / gains[name]
    )
    error /= np.median(error, axis=(0, 1))
    im = ax.imshow(error[..., 0], cmap="coolwarm", vmin=0.9, vmax=1.1)
    ax.set_title(f"error (red), {name}", fontsize=10)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.9)
    low, high = np.percentile(error[..., 0], [1, 99])
    print(f"{name:30s} red: fitted / expected gain {low:.3f}-{high:.3f} (1-99 %)")

# %%
# With several levels, the fit reports the mismatch per level (column ``reference`` of
# ``illumination_regions.csv``; here the spread after the correction in blue, the
# darkest channel, for ``[10, 50, 90]``). The dark quantiles fit worst, most in the
# thick layers: the levels of a distribution do not quite agree about the light. Here
# the distributions of the thick layers are wider in darker patches, and a gain moves a
# distribution but cannot change its shape.

table = correction_for(baseline, references=REFERENCES["quantiles [10, 50, 90]"])
table = table.region_table()
print(
    table.pivot(index="region", columns="reference", values="after_b_percent").round(1)
)

# %%
# On the baseline itself, the gains differ from that of the median most in blue, with a
# tilt from top to bottom: the blue gain of the top layer is about 10 % higher with the
# quantiles and about 20 % with the axis points, the middle about the same, and the
# bottom edge, where the gain is extrapolated, 10-20 % lower. The finer histogram (five
# levels) gives almost the same gain as the coarse one (three levels): more levels add
# points between those already there, not new information about the light. The normal
# weights move the gain a little back towards that of the median. Red and green differ
# less. The median (default) is the robust choice; more levels tie the gain to the
# darker and brighter grains as well, at the price of a larger mismatch where the
# distributions change their shape.

fig, axes = plt.subplots(2, 2, figsize=(9, 5.2), layout="constrained")
for ax, name in zip(axes.ravel(), list(REFERENCES)[1:]):
    ratio = gains[name][..., 2] / gains["quantiles [50] (median)"][..., 2]
    im = ax.imshow(ratio, cmap="coolwarm", vmin=0.8, vmax=1.25)
    ax.set_title(f"gain (blue): {name} / median", fontsize=10)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.9)

# %%
# Mixing of the channels: the axis correction
# -------------------------------------------
# A gain per channel cannot undo a light that mixes the channels, e.g. a spectrum of
# the light that changes over the rig, seen through the overlapping color bands of the
# camera. The sign is a corrected baseline in which the same sand still changes its hue,
# not only its brightness, across the rig. Here the gradient above is joined by such a
# light: blue picks up red, 6 % of it on the right and -6 % on the left. Within a patch
# this turns the color cloud of every layer the same way, so the main color axes of the
# layers tilt across the rig.
#
# In the workflows, ``[corrections.axis_illumination]``
# (:class:`~darsia.AxisIlluminationCorrection`) corrects this. It runs after
# ``[corrections.color_statistics_illumination]`` if that is active, or alone; it works
# best after the gain, which takes the bulk of an uneven light, because its map is
# fitted to first order. Per patch it takes points along the main color axis of each
# layer (``levels``, default ``[10, 50, 90]`` % of the positions along the axis;
# :class:`~darsia.signals.color.statistics.AxisQuantiles`), which follow any affine map
# of line-shaped colors, and fits a small affine map :math:`c \mapsto \exp(\Lambda) c +
# b` that takes them to the typical points of the layer. Here it is fitted on the mixed
# photo after its gain; it should bring the colors back to those of the baseline after
# its own gain and axis map (up to a constant per channel). Shown is the error in blue,
# the channel the mixing changes.

x = 2 * cols - 1
mixed = lit.img.copy()
mixed[..., 2] += MIXING * x * mixed[..., 0]
mixed = darsia.OpticalImage(mixed, color_space="RGB")


def axis_correction_for(photo: darsia.Image):
    """Axis correction fitted on a photo after its gain, and its statistics."""
    statistics = PatchwiseColorStatistics(
        AxisQuantiles(), patches=AXIS_PATCHES, min_cover=0.024
    )
    axis = darsia.AxisIlluminationCorrection().setup(
        photo, labels, statistics, mask=sand
    )
    return axis, statistics


def color_error(photo: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Relative error of a photo against a target, up to a constant per channel."""
    ratio = photo / np.maximum(target, 1e-3)
    return ratio / np.median(ratio[sand.img], axis=0) - 1


axis_baseline, _ = axis_correction_for(corrected)
target = axis_baseline(corrected).img
mixed_gain = correction_for(mixed)(mixed)
axis_mixed, axis_statistics = axis_correction_for(mixed_gain)
mixed_axis = axis_mixed(mixed_gain)
errors = {
    "gain": color_error(mixed_gain.img, corrected.img),
    "gain + axis": color_error(mixed_axis.img, target),
}

fig, axes = plt.subplots(1, 3, figsize=(13, 2.8), layout="constrained")
show_photo(axes[0], mixed.img, "baseline under gradient and mixing")
for ax, (name, error) in zip(axes[1:], errors.items()):
    im = ax.imshow(
        np.where(sand.img, error[..., 2], np.nan),
        cmap=plt.get_cmap("coolwarm").with_extremes(bad="0.8"),
        vmin=-0.1,
        vmax=0.1,
    )
    ax.set_title(f"error (blue), {name}; gray: not fitted", fontsize=10)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.9)
for name, error in errors.items():
    median, p95 = np.percentile(np.abs(error[sand.img][:, 2]), [50, 95])
    print(
        f"{name:12s} blue: error {100 * median:.1f} % (median), {100 * p95:.1f} % (95 %)"
    )

# %%
# The axis correction cuts the large errors (95 %) by about 40 %; the typical error was
# small already. It recovers only part of the light: the map is fitted to first order,
# and the typical points of each layer are its medians over the patches, which keep
# light that goes with where the layer lies. The segment report measures what is left
# per layer, from the statistics fitted before and after the correction: the tilt
# (degrees) of the segment from the 10 % to the 90 % point against the typical segment,
# and the misfit of the points (% of their norm), as medians over the patches of the
# layer. The workflows save it as ``axis_illumination_segments.csv``, with the 90th
# percentiles as well.

after = PatchwiseColorStatistics(
    AxisQuantiles(), patches=AXIS_PATCHES, min_cover=0.024
).fit(mixed_axis, labels, mask=sand)
report = segment_report(axis_statistics).merge(
    segment_report(after), on=["region", "patches"], suffixes=("_before", "_after")
)
print(
    report[
        [
            "region",
            "patches",
            "tilt_median_before",
            "tilt_median_after",
            "misfit_median_before",
            "misfit_median_after",
        ]
    ]
    .round(2)
    .to_string(index=False)
)

# %%
# Tilt and misfit shrink for most layers; where one grows, it was small before or grows
# little: the map of a patch is shared by all its layers and fits them together.
#
# The size of the log map, :math:`|\Lambda|`, shows where the correction acts (in the
# workflows: ``axis_illumination_map.jpg``; the corrected baseline is
# ``axis_illumination_corrected_baseline.jpg``). Fitted on the baseline itself, it is
# what this rig shows after the gain, largest at the borders, where the map is
# extrapolated. The difference of the maps fitted on the mixed photo and on the
# baseline is the added mixing as the correction sees it: it grows from the center to
# the left and right, most in the corners (extrapolated).
#
# The map is fitted on the colors of the baseline, which are those of the sand and
# spread over a narrow range in each patch; a tracer changes the colors much more. So
# the map is extrapolated to tracer colors, and a map that changes from patch to patch
# shows as ripples in them (seen in a live test with axis patches as fine as those of
# the gain; four times coarser per direction cut the ripples to a third). Keep the axis
# patches coarse, the frame and other materials out of the fitted area (``rois``,
# ``no_rois``), and the damping (``damping``, default 1) between 1 and 3: a larger
# damping corrects less, and disturbs the tracer colors less. Outside the fitted area
# (gray above: the water and the color checker) the map is extrapolated as well and
# need not fit these materials. Baselines with more colors than those of the sand would
# pin the map down for other colors.


def log_map(axis: darsia.AxisIlluminationCorrection) -> np.ndarray:
    """The log map (9 entries) on every pixel of the baseline grid, (9, H, W)."""
    rows, cols = np.arange(baseline.img.shape[0]), np.arange(baseline.img.shape[1])
    return np.stack([f(rows, cols) for f in axis.fields[:9]])


log_baseline = log_map(axis_baseline)
sizes = {
    "|log map|, fitted on the baseline": np.linalg.norm(log_baseline, axis=0),
    "|difference|, mixed photo - baseline": np.linalg.norm(
        log_map(axis_mixed) - log_baseline, axis=0
    ),
}
fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained")
for ax, (name, size), vmax in zip(axes, sizes.items(), (0.2, 0.05)):
    im = ax.imshow(size, cmap="viridis", vmin=0, vmax=vmax)
    ax.set_title(name, fontsize=10)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.9)

# %%
# Settings at a glance
# --------------------
# ``[corrections.color_statistics_illumination]``, the gain per channel:
#
# * ``regions = "facies"`` (default): layers of one sand form one region; ``"labels"``
#   fits each layer on its own. See "Same sand, one region".
# * ``rois``, ``no_rois``, ``labels``: fit on the sand only, without the water, the
#   frame and the color checker. See "The baseline and the fitted area".
# * ``patches`` (default ``[20, 20]``): the gain is interpolated between the patch
#   centers; finer patches follow the light more closely, but hold fewer pixels of each
#   layer. ``min_cover`` (default 0.02): the share of a patch a layer must cover to
#   count there. ``smoothing`` (default 0, in patches): against noisy patches.
# * ``quantiles`` (default ``[50]``, the median) and ``quantile_weights``. See "More
#   reference colors".
# * ``min_median``, ``map_resolution``: numerical; the defaults suit all usual rigs.
# * After the setup, check ``illumination_corrected_baseline.jpg``, and the mismatch in
#   ``illumination_light.jpg`` and ``illumination_regions.csv``. See "Reading the fit".
#
# ``[corrections.axis_illumination]``, if the same sand still changes its hue across
# the corrected baseline:
#
# * ``patches`` (default ``[10, 20]``): coarser than for the gain. ``rois``,
#   ``no_rois``: the sand without the frame and its shadows. ``damping`` (default 1):
#   between 1 and 3, larger if tracer colors ripple. See "Mixing of the channels".
# * ``levels`` (default ``[10, 50, 90]``); ``regions``, ``labels``, ``min_cover``,
#   ``map_resolution`` as above.
# * After the setup, check ``axis_illumination_corrected_baseline.jpg``,
#   ``axis_illumination_map.jpg`` and ``axis_illumination_segments.csv``.

# %%
# What this model assumes
# -----------------------
# * Each region (layer or facies) has one color distribution, the same in every
#   patch; a real color trend inside a region is corrected away as if it were light.
# * The light multiplies each color channel on its own: brighter or dimmer, and
#   possibly warmer or cooler, but without mixing the channels (a mixing is left to
#   the axis correction, see above).
# * The colors the fit knows are those of the baseline. That the gain is also right
#   for other colors, such as a tracer, follows from the previous point, not from the
#   data.
# * The photos record the light as a product: no added light (stray light, black
#   level), and no tone mapping that adapts across the image (the adaptive range or HDR
#   modes of a camera should be off). On this photo the medians follow a product to a
#   few percent; the darker and brighter colors of the thick layers spread more in
#   darker patches, which no gain can correct. Keep the camera settings fixed.
#
# The model, the fit, these assumptions and their consequences are written out with
# formulas in the Notes of :class:`~darsia.ColorStatisticsIlluminationCorrection`; the
# axis map in those of :class:`~darsia.AxisIlluminationCorrection`.

plt.show()
