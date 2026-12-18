"""
Illumination correction from colour statistics
==============================================

The light on a rig is rarely even: lamps, reflections and the camera lens make one part
of the photo brighter than another. A colour calibration then sees two colours for the
same sand, and the same CO2 concentration looks different across the rig.

One layer (facies) of sand has the same colours everywhere, so its *local* median colour,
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
"""Patches (rows, cols) of the colour statistics."""
SAND_TOP = 0.18
"""Fraction of the height below which the photo shows only sand: below the water
above the sand and the colour checker."""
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
    unless other regions are given, and the median colours (the 50 % quantiles) unless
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
# no porosity mask is needed. It is the 50 % quantile of each channel
# (:class:`~darsia.signals.color.statistics.ChannelQuantiles`, read by
# :class:`~darsia.QuantileColors`).
#
# How much the correction removes is measured by the spread of each layer's colour
# over its patches: before the correction it is the light the layer sees over the rig,
# after it the colour error left. Printed is the mean over the layers, weighted by
# their pixels, per channel; the region table below has them per layer.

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
    print(f"{c.upper()}: spread of the layer colours {before:.1f} % -> {after:.1f} %")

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
#
# The region table lists per layer its colour and, per channel, the spread over its
# patches before (``before_r_percent``, ...) and after the correction
# (``after_r_percent``, ...); the columns ``before_r``, ``after_r``, ... give the
# same in colour units. The residual is measured on the colours the light was fitted
# on, and is zero in patches with a single layer, so it is a lower bound of the error
# for other colours. Shown here are the relative columns.

correction.fit_figure()
print(
    fit_table.filter(regex="region|pixels|patches|percent")
    .round(1)
    .to_string(index=False)
)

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
# A layer is not one colour but one colour *distribution*, the same in every patch:
# pores and grains, darker and brighter. The median is one point of it. Further points,
# the darker and brighter grains, follow the same light and can serve as further
# reference colours (``references``), each with its own colour and all with the same
# light; each is compared only with itself across patches (the 10 % quantile of a layer
# with its 10 % quantile elsewhere).
#
# Per channel, the quantiles sample the quantile function of the layer, the inverse of
# its cumulative histogram; the median is the 50 % level. So the levels
# ``(10, 50, 90)`` of :class:`~darsia.QuantileColors` are a coarse histogram of each
# layer, ``(10, 25, 50, 75, 90)`` a finer one. A gain shifts the log colours, so each
# quantile moves with the light, while the count of a fixed colour bin would not.
# Matching two 1-D distributions in the Wasserstein-2 sense compares their quantile
# functions level by level: it gives a score, how far apart they are, and a map, which
# colour goes to which. The correction matches the histograms of all layers in a patch
# under one shift of the log colours: histogram matching under a gain.
#
# Per-channel quantiles follow a light per channel exactly, like the median. Points on
# the main colour axis (:class:`~darsia.AxisColors`) are points of the joint colour
# distribution on one colour axis per layer, which a light of changing colour turns,
# so they follow it only approximately. They need the axis of
# :class:`~darsia.signals.color.statistics.AxialDistance`, fitted for this variant
# instead of the per-channel quantiles, together with its median
# (:class:`~darsia.MedianColors`). The gradient above is such a light (30 % in red,
# 10 % in blue), and the error of the recovered gradient shows the difference.

REFERENCES = {
    "median (q50)": (darsia.QuantileColors((50,)),),
    "quantiles 10, 50, 90": (darsia.QuantileColors((10, 50, 90)),),
    "quantiles 10, 25, 50, 75, 90": (darsia.QuantileColors((10, 25, 50, 75, 90)),),
    "quantiles 10, 50, 90, weighted": (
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
# The fit with the quantiles reports a mismatch per reference colour (in percent, here
# blue, the darkest channel). The dark quantiles fit worst, most in the thick layers:
# the points of a distribution do not quite agree about the light, and the fit splits
# the difference. Why, is the subject of the next section.

table = correction_for(baseline, references=REFERENCES["quantiles 10, 50, 90"])
table = table.region_table()
print(
    table.pivot(index="region", columns="reference", values="after_b_percent").round(1)
)

# %%
# On the baseline itself, the fits differ from the median alone most in blue, with a
# tilt from top to bottom: the blue gain of the upper layers is about 10 % higher with
# the quantiles and 10-25 % with the axis points, the middle about the same, and the bottom
# edge, where the gain is extrapolated, 10-30 % lower. The finer histogram (five levels)
# gives almost the same gain as the coarse one (three levels): more levels add points
# between those already there, not new information about the light. Weighting the
# levels by their sampling noise (:func:`~darsia.normal_quantile_weight`: 0.54 at 10 and
# 90 %, 1 at the median) moves the gain part of the way back to that of the median; on
# the gradient, all quantile fits recover the light equally well. Blue is the darkest
# channel of these sands, and there the reference colours disagree most about the
# light. Red and green differ by a few percent.

fig, axes = plt.subplots(2, 2, figsize=(9, 5.2), layout="constrained")
for ax, name in zip(axes.ravel(), list(REFERENCES)[1:]):
    ratio = gains[name][..., 2] / gains["median (q50)"][..., 2]
    im = ax.imshow(ratio, cmap="coolwarm", vmin=0.8, vmax=1.25)
    ax.set_title(f"gain (blue): {name} / median", fontsize=10)
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.9)

# %%
# Is the light a product?
# -----------------------
# Under a light that multiplies the colours, the whole colour distribution of a layer
# scales with it, so its shape is the same in every patch, and all its points report
# the same light. The correction fitted on the medians alone is tested on the quantiles
# it has not seen: the light of the correction is taken off the log quantiles of each
# layer, patch by patch, and what remains should be one colour per layer. Its scatter
# over the patches (weighted RMS, in percent, per channel R, G, B) is the colour error
# the correction leaves for colours away from the median of a layer, such as a tracer.

statistics = PatchwiseColorStatistics(
    ChannelQuantiles((10, 50, 90)), patches=PATCHES, min_cover=0.06
).fit(baseline, labels, mask=sand)
model = statistics.model
layers = sorted({int(k) for k in correction.region_ids})
for k in layers:
    own = statistics.counts[k] >= statistics.min_pixels
    for level in (10, 90):
        errors = []
        for c in range(3):
            quantile = model.color(statistics.grids[k], level)[c][own]
            report = np.log(quantile) - correction.light[c][own]
            weight = statistics.counts[k][own] * quantile**2
            mean = np.average(report, weights=weight)
            errors.append(np.sqrt(np.average((report - mean) ** 2, weights=weight)))
        print(f"layer {k} q{level}: " + ", ".join(f"{100 * e:4.1f} %" for e in errors))

# %%
# The quantiles miss most in the thick layers, where the light varies most over a
# layer. How they miss shows the position of the 10 % and 90 % quantiles relative to
# the median of a layer, :math:`\log(q / m)`, against the light the medians report in
# the patch, both relative to their mean over the layer (one dot per patch and layer).
# Under a product both are flat. Added light (black level, stray light), a larger part
# of dark colours, would pull the quantiles towards the median in darker patches. The
# opposite is seen: in darker patches the 10 % quantile is darker and the 90 % quantile
# brighter than a product allows; the distribution widens.

fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), layout="constrained", sharey=True)
for c, (ax, channel) in enumerate(zip(axes, "rgb")):
    points = {10: ([], []), 90: ([], [])}
    for k in layers:
        own = statistics.counts[k] >= statistics.min_pixels
        if own.sum() < 3:
            continue
        grid = statistics.grids[k]
        light_k = correction.light[c][own]
        for level, (xs, ys) in points.items():
            median = model.color(grid, 50)[c][own]
            ratio = np.log(model.color(grid, level)[c][own] / median)
            xs.append(light_k - light_k.mean())
            ys.append(ratio - ratio.mean())
    ax.axhline(0, color="0.6", linewidth=1, linestyle="--", label="product")
    for colour, (level, (xs, ys)) in zip(("tab:purple", "tab:orange"), points.items()):
        x, y = 100 * np.concatenate(xs), 100 * np.concatenate(ys)
        slope = np.polyfit(x, y, 1)[0]
        ax.scatter(x, y, s=10, color=colour, label=f"q{level}, slope {slope:+.2f}")
        ax.plot(np.sort(x), slope * np.sort(x), color=colour, linewidth=2)
    ax.set_title(f"{channel.upper()}", fontsize=10)
    ax.set_xlabel("light relative to the layer mean (%)")
    ax.legend(fontsize=8, frameon=False)
axes[0].set_ylabel("log(q / median) relative to\nthe layer mean (%)")

# %%
# So the light here is close to, but not exactly, a product: the medians fit to a few
# percent, the darker and brighter colours of the thick layers spread more in darker
# patches, and added light is not the cause. A gain moves the whole distribution of a
# layer; a change of its shape it cannot correct. One photo cannot tell the possible
# causes apart: a tone curve of the camera with more contrast in its shadows, noise
# (largest in the dark blue), or a true change of the sand inside the thick layers that
# goes with darker medians (assumption A1). The colour checker in the photo, patches of
# known colour from dark to bright, would measure the tone curve; repeated photos of
# the baseline would measure the noise.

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
# Mixing of the channels: the axis correction
# -------------------------------------------
# A gain per channel cannot undo a light that mixes the channels, e.g. a spectrum of
# the light that changes over the rig, seen through the overlapping color bands of the
# camera. Here the gradient above is joined by such a light: blue picks up red, 6 % of
# it on the right and -6 % on the left. Within a patch this turns the color cloud of
# every layer the same way, so the main color axes of the layers tilt across the rig.
#
# :class:`~darsia.AxisIlluminationCorrection` follows the gain (in the workflows:
# ``[corrections.axis_illumination]``, applied after
# ``[corrections.color_statistics_illumination]``). Per patch it takes points along the
# main color axis of each layer
# (:class:`~darsia.signals.color.statistics.AxisQuantiles`: 10, 50 and 90 % of the
# positions along the axis), which follow any affine map of line-shaped colors, and
# fits a small affine map :math:`c \mapsto \exp(\Lambda) c + b` that takes them to the
# typical points of the layer. Fitted on the mixed photo after its gain, it should bring
# the colors back to those of the baseline after its own gain (as above, up to a
# constant per channel). Shown is the error in blue, the channel the mixing changes.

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
# The axis correction removes about half of the large errors; the typical error was
# small already. It recovers only part of the light: the map is fitted to first order,
# and the typical points of each layer are its medians over the patches, which keep
# light that goes with where the layer lies. The segment report measures what is left
# per layer, from the statistics fitted before and after the correction: the tilt
# (degrees) of the segment from the 10 % to the 90 % point against the typical segment,
# and the misfit of the points (% of their norm), as medians over the patches of the
# layer (in the workflows: ``axis_illumination_segments.csv`` in the rig figures).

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
# The tilt and the misfit shrink for most layers. A layer with few pixels in its
# patches weighs little in the maps of these patches, and can end slightly worse.
#
# The size of the log map, :math:`|\Lambda|`, shows where the correction acts. Fitted
# on the baseline itself, it is what this rig shows after the gain, largest at the
# borders, where the map is extrapolated. The difference of the maps fitted on the
# mixed photo and on the baseline is the added mixing as the correction sees it: it
# grows from the centre to the left and right, most in the corners (extrapolated).
#
# The map is fitted on the colors of the baseline, which are those of the sand and
# spread over a narrow range in each patch; a tracer changes the colors much more. So
# the map is extrapolated to tracer colors, and a map that changes from patch to patch
# shows as ripples in them (seen in a live test with axis patches as fine as those of
# the gain; four times coarser per direction cut the ripples to a third). Keep the axis
# patches coarse, the frame and other materials out of the fitted area (``rois``,
# ``no_rois``), and the damping (``damping``, default 1) between 1 and 3: a larger
# damping corrects less, and disturbs the tracer colors less. Outside the fitted area (gray
# above: the water and the color checker) the map is extrapolated as well and need not
# fit these materials. Baselines with more colors than those of the sand would pin the
# map down for other colors.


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
# What this model assumes
# -----------------------
# * Each region (layer or facies) has one colour distribution, the same in every
#   patch; a real colour trend inside a region is corrected away as if it were light.
# * The light multiplies each colour channel on its own: brighter or dimmer, and
#   possibly warmer or cooler, but without mixing the channels (a mixing is left to
#   the axis correction, see above).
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
