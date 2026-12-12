"""
Colour statistics: the colours of a layer, patch by patch
==========================================================

A sand layer in a photo is not one colour: grains of other colours, reflections and
noise spread its pixels around a typical colour, and the light, which varies over the
rig, shifts and scales them. A *colour statistic* describes the colours of a group of
pixels by a few numbers; :class:`~darsia.signals.color.statistics.PatchedColorStatistics`
fits one per patch of the image and layer, and interpolates the numbers smoothly over
the image.

Two users build on them: the image porosity scores each pixel against the statistics
of its layer (see :ref:`examples_porosity`), and the colour-statistics illumination
correction fits the light from the median colours (see
:ref:`sphx_glr_auto_examples_corrections_plot_illumination_correction.py`). The model
and the formulas are in the Notes of
:class:`~darsia.signals.color.statistics.ColorStatistics`,
:class:`~darsia.signals.color.statistics.ArmStatistics` and
:class:`~darsia.signals.color.statistics.PatchedColorStatistics`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import darsia
from darsia.signals.color.statistics import (
    ArmStatistics,
    NormStatistics,
    PatchedColorStatistics,
)

BRIGHTEN = 2.5
"""Display gain for the dark photo (display only)."""

# %%
# The baseline and its layers
# ---------------------------
# The baseline of the example images, cropped to the rig and reduced to 30 % of its
# size, and its layers from the gradient-based segmentation (see
# :ref:`examples_segmentation`); in the workflows they are the ``labels`` of the rig.
# This page follows the largest layer.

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
layer = int(np.bincount(labels.img.ravel()).argmax())

fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained")
axes[0].imshow(np.clip(BRIGHTEN * baseline.img, 0, 1))
axes[0].set_title("baseline (brightened)", fontsize=10)
axes[1].imshow(labels.img == layer, cmap="gray")
axes[1].set_title(f"layer {layer} (white)", fontsize=10)
for ax in axes:
    ax.set_axis_off()

# %%
# Over the image
# --------------
# The image is divided into ``patches = (rows, cols)``. In every patch with at least
# ``min_pixels`` pixels of the layer, the statistic is fitted on these pixels; the
# other patches get no fit of their own. Here the statistic is
# :class:`~darsia.signals.color.statistics.ArmStatistics`, whose first three
# parameters are the median colour, channel by channel.
#
# :meth:`~darsia.signals.color.statistics.PatchedColorStatistics.parameter_figure`
# draws the fitted parameters of one layer per patch, each patch over its pixels.
# Grey patches have no fit of their own. First the median colour in true colours,
# brightened by the same gain as the photo above, next to the pixel counts of the
# layer per patch.

statistics = PatchedColorStatistics(ArmStatistics(), patches=(18, 30), min_pixels=200)
statistics.fit(baseline, labels)

statistics.parameter_figure(layer, ["median_rgb", "pixels"], gain=BRIGHTEN)

# %%
# The same median, channel by channel.

statistics.parameter_figure(layer, ["median_r", "median_g", "median_b"], ncols=3)

# %%
# The median of the layer varies by a factor of about 2 (red 0.11 to 0.22): it is
# bright along the upper edge and at the right end, darkest low in the middle. Part of
# this is the light, part may be the sand itself (packing, fines); the statistics
# record both and do not separate them. Separating them is the task of the
# illumination correction, which compares several layers in the same patches (see
# :ref:`sphx_glr_auto_examples_corrections_plot_illumination_correction.py`). It
# builds on the medians because they follow a light that multiplies each channel
# exactly, :math:`m \mapsto D m` with :math:`D = \operatorname{diag}(L_r, L_g, L_b)`,
# even a coloured one; the distances of the arms follow only a grey light (see the
# Notes of :class:`~darsia.signals.color.statistics.ColorStatistics`).
#
# The brightest patches, at the left end, are of another kind: there the segmentation
# has joined a thin bright stripe of sand, left of the fault, to the layer. These
# patches hold two sands, and their median is the colour of neither. Fine patches show
# such details, at the price of fewer pixels per patch (at most 930 here).
#
# The spread around the median: the noise and key distances (90th and 99.5th
# percentile) of the dark arm, the bright arm and the side distance from the main
# colour axis. The arms are wider than the side: the colours of a sand spread mainly
# in brightness. The mixed patches at the left end have the widest dark arm: their
# median lies in the bright sand, so the dark sand sits far out on the dark arm. The
# single wide side distances near the top come from the dark lines that cross the
# layer there.

statistics.parameter_figure(
    layer,
    ["noise_dark", "key_dark", "noise_bright", "key_bright", "noise_side", "key_side"],
)

# %%
# Between the patches
# -------------------
# Each parameter is interpolated separately, by a cubic spline through the values at
# the patch centres, continued linearly beyond the outer centres (dashed), so trends
# towards the image border are followed. Patches without a fit of their own are first
# filled from their neighbours (a Gaussian average weighted by the pixel counts, open
# circles). Every pixel is then evaluated with the parameters at its location.
#
# The profiles follow the red median along two rows of patch centres: the row with
# the most fits of the layer, and one at its lower edge with few. Between the centres
# the cubic spline may overshoot the fitted values slightly.

own = statistics.counts[layer] >= statistics.min_pixels
fits = own.sum(axis=1)
shown = [int(fits.argmax()), int(np.flatnonzero(fits > 0)[-1])]
columns = np.arange(statistics.shape[1])

fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for i, colour in zip(shown, ("C3", "C0")):
    row = statistics.rows[i]
    values = statistics.grids[layer][0, i]
    profile = statistics.fields[layer][0](np.array([row]), columns)[0]
    ax.plot(columns, profile, color=colour, label=f"row {row:.0f}")
    ax.plot(statistics.cols[own[i]], values[own[i]], "o", color=colour)
    ax.plot(statistics.cols[~own[i]], values[~own[i]], "o", mfc="none", color=colour)
for col in statistics.cols[[0, -1]]:
    ax.axvline(col, color="0.6", ls="--", lw=0.8)
ax.set_xlabel("column (pixels)")
ax.set_ylabel("median, red")
ax.set_title(f"layer {layer}: filled dots own fit, open dots filled", fontsize=10)
ax.legend(fontsize=8)

# %%
# One patch in colour space
# -------------------------
# The maps show numbers; the colours behind them are a cloud in the 3-D colour space.
# Two patches of the layer: a typical one in the middle, and the one with the
# brightest median, at the left end.

counts = statistics.counts[layer]
full = np.argwhere(counts == counts.max())
middle = np.array([(len(statistics.rows) - 1) / 2, (len(statistics.cols) - 1) / 2])
typical = tuple(int(x) for x in full[np.abs(full - middle).sum(axis=1).argmin()])
brightest = np.where(own, statistics.grids[layer][0], -np.inf).argmax()
mixed = tuple(int(x) for x in np.unravel_index(brightest, own.shape))

aspect = baseline.img.shape[1] / baseline.img.shape[0]
fig, axes = plt.subplots(
    1, 3, figsize=(9.5, 2.6), layout="constrained", width_ratios=[aspect, 1, 1]
)
axes[0].imshow(np.clip(BRIGHTEN * baseline.img, 0, 1))
for (i, j), name, colour in ((typical, "typical", "C1"), (mixed, "mixed", "C3")):
    rows, cols = statistics.row_slices[i], statistics.col_slices[j]
    axes[0].add_patch(
        plt.Rectangle(
            (cols.start - 0.5, rows.start - 0.5),
            cols.stop - cols.start,
            rows.stop - rows.start,
            fill=False,
            color=colour,
            lw=1.5,
        )
    )
    ax = axes[1] if name == "typical" else axes[2]
    ax.imshow(np.clip(BRIGHTEN * baseline.img[rows, cols], 0, 1))
    ax.contour(labels.img[rows, cols] == layer, levels=[0.5], colors=colour)
    ax.set_title(f"{name}, patch {(i, j)}", fontsize=10)
for ax in axes:
    ax.set_axis_off()

# %%
# :meth:`~darsia.signals.color.statistics.PatchedColorStatistics.patch_figure` draws
# the colours of one patch and layer: the 2-D histograms of the colour planes (top)
# and of the channels (bottom). Over them, the parameters of the patch: the median
# (black) and the model of the statistic,
# :meth:`~darsia.signals.color.statistics.ArmStatistics.plot_overlay`: the main axis
# with the noise and key distances of the two arms (red), and the strip of the side
# distances around it (orange).
#
# In the typical patch the colours form one thin cloud along the main axis, which
# is close to grey (all three channels alike): the sand varies mainly in brightness.
# The three medians, taken channel by channel, sit together in the core of the cloud.

statistics.patch_figure(baseline, labels, layer, typical)

# %%
# The mixed patch holds the layer and a thin bright stripe of sand, which the
# segmentation has joined to it. Both sands lie on the same axis, at different
# brightness: the channel histograms have two modes. The median follows the larger
# mode, the bright stripe, and the sand of the layer spreads far out on the dark arm.
# A median of a mixture describes neither population; the statistics cannot tell,
# which is why the groups should be clean (one sand per label).

statistics.patch_figure(baseline, labels, layer, mixed)

# %%
# Arms and norm
# -------------
# :class:`~darsia.signals.color.statistics.NormStatistics` measures the distance from
# the median in every direction alike: its noise and key distances are spheres,
# which project onto circles of the same radius in each colour plane.

norm = PatchedColorStatistics(NormStatistics(), patches=(18, 30), min_pixels=200)
norm.fit(baseline, labels)
norm.patch_figure(baseline, labels, layer, typical)

# %%
# The cloud is long and thin. A sphere must reach the end of the bright arm to
# include the bright grains, and so its key distance (about 0.25 here) also accepts
# colours far off the axis, of quite another hue. The arms measure along the axis and
# across it separately: their side distances are several times smaller.
#
# The scores of the layer, for both statistics (1 typical, 0 key colour or beyond).
# The arms are stricter: they mark the dark lines that cross the layer, and more single
# grains; the sphere marks the lines only faintly.
#
# These scores are what the image porosity uses with ``method = "color_statistics"``
# (``statistic = "arms"`` or ``"norm"``); see the section "Colour statistics: arms and
# norm" of :ref:`sphx_glr_auto_examples_porosity_plot_image_porosity.py`.

layer_rows = np.flatnonzero((labels.img == layer).any(axis=1))
window = slice(layer_rows[0], layer_rows[-1] + 1)
fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), layout="constrained")
for ax, fitted in zip(axes, (statistics, norm)):
    score = fitted.evaluate(baseline, labels).img
    shown = np.where(labels.img == layer, score, np.nan)[window]
    drawn = ax.imshow(shown, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(type(fitted.statistics).__name__, fontsize=10)
    ax.set_axis_off()
fig.colorbar(drawn, ax=axes, shrink=0.8, label="score")
