"""
Colour statistics: the colours of a layer, patch by patch
==========================================================

A sand layer in a photo is not one colour: grains of other colours, reflections and
noise spread its pixels around a typical colour, and the light, which varies over the
rig, shifts and scales them. A *colour statistic* describes the colours of a group of
pixels by a few numbers; :class:`~darsia.signals.color.statistics.PatchwiseColorStatistics`
fits one per patch of the image and layer, and interpolates the numbers smoothly over
the image.

Two users build on them: the image porosity scores each pixel against the statistics
of its layer (see :ref:`examples_porosity`), and the colour-statistics illumination
correction fits the light from the median colours (see
:ref:`sphx_glr_auto_examples_corrections_plot_illumination_correction.py`). The model
and the formulas are in the Notes of
:class:`~darsia.signals.color.statistics.ColorStatistics`,
:class:`~darsia.signals.color.statistics.AxialDistance` and
:class:`~darsia.signals.color.statistics.PatchwiseColorStatistics`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import darsia
from darsia.signals.color.statistics import (
    AxialDistance,
    IsotropicDistance,
    PatchwiseColorStatistics,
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
# The image is divided into ``patches = (rows, cols)``. In every patch the layer
# covers by at least ``min_cover`` (a share of the patch), the statistic is fitted on
# these pixels; the other patches get no fit of their own. Here the statistic is
# :class:`~darsia.signals.color.statistics.AxialDistance`, whose first three
# parameters are the median colour, channel by channel.
#
# :meth:`~darsia.signals.color.statistics.PatchwiseColorStatistics.parameter_figure`
# draws the fitted parameters of one layer per patch, each patch over its pixels.
# Grey patches have no fit of their own; they are filled from their neighbours, and
# all parameters are interpolated between the patch centres (see the Notes of
# :class:`~darsia.signals.color.statistics.PatchwiseColorStatistics`; ``filled=True``
# shows the filled values). First the median colour in true colours,
# brightened by the same gain as the photo above, next to the pixel counts of the
# layer per patch.

statistics = PatchwiseColorStatistics(AxialDistance(), patches=(18, 30), min_cover=0.22)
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
# even a coloured one; the distances along and off the axis follow only a grey light
# (see the
# Notes of :class:`~darsia.signals.color.statistics.ColorStatistics`).
#
# The brightest patches, at the left end, are of another kind: there the segmentation
# has joined a thin bright stripe of sand, left of the fault, to the layer. These
# patches hold two sands, and their median is the colour of neither. Fine patches show
# such details, at the price of fewer pixels per patch (at most 930 here).
#
# The spread around the median: the noise and key distances (90th and 99.5th
# percentile) of the distances along the main colour axis, on the dark and on the
# bright side, and of the distance off the axis. Along the axis they are wider than off
# it: the colours of a sand spread mainly in brightness. The mixed patches at the left
# end have the widest dark side: their median lies in the bright sand, so the dark
# sand sits far out on the dark side of the axis. The
# single wide side distances near the top come from the dark lines that cross the
# layer there.

statistics.parameter_figure(
    layer,
    ["noise_dark", "key_dark", "noise_bright", "key_bright", "noise_side", "key_side"],
)

# %%
# One patch in colour space
# -------------------------
# The maps show numbers; the colours behind them are a cloud in the 3-D colour space.
# Two patches (row, column) of the layer, read off the maps above: a typical one in
# the middle, and the one with the brightest median, at the left end.

typical, mixed = (8, 14), (9, 2)

fig, axes = plt.subplots(1, 2, figsize=(6, 3), layout="constrained")
for ax, (name, (i, j)) in zip(axes, {"typical": typical, "mixed": mixed}.items()):
    crop = baseline.img[statistics.row_slices[i], statistics.col_slices[j]]
    ax.imshow(np.clip(BRIGHTEN * crop, 0, 1))
    ax.set_title(f"{name}, patch {(i, j)} (brightened)", fontsize=10)
    ax.set_axis_off()

# %%
# :meth:`~darsia.signals.color.statistics.PatchwiseColorStatistics.patch_figure` draws
# the colours of one patch and layer: the 2-D histograms of the colour planes (top)
# and of the channels (bottom). Over them, the parameters of the patch: the median
# (black) and the model of the statistic,
# :meth:`~darsia.signals.color.statistics.AxialDistance.plot_overlay`: the main axis
# with the noise and key distances along it (red), and the strip of the distances off
# the axis around it (orange).
#
# In the typical patch the colours form one thin cloud along the main axis, which
# is close to grey (all three channels alike): the sand varies mainly in brightness.
# The three medians, taken channel by channel, sit together in the core of the cloud.

statistics.patch_figure(baseline, labels, layer, typical)

# %%
# The mixed patch holds the layer and a thin bright stripe of sand, which the
# segmentation has joined to it. Both sands lie on the same axis, at different
# brightness: the channel histograms have two modes. The median follows the larger
# mode, the bright stripe, and the sand of the layer spreads far out on the dark side.
# A median of a mixture describes neither population; the statistics cannot tell,
# which is why the groups should be clean (one sand per label).

statistics.patch_figure(baseline, labels, layer, mixed)

# %%
# Axial and isotropic distance
# ----------------------------
# :class:`~darsia.signals.color.statistics.IsotropicDistance` measures the distance from
# the median in every direction alike: its noise and key distances are spheres,
# which project onto circles of the same radius in each colour plane.

isotropic = PatchwiseColorStatistics(
    IsotropicDistance(), patches=(18, 30), min_cover=0.22
)
isotropic.fit(baseline, labels)
isotropic.patch_figure(baseline, labels, layer, typical)

# %%
# The cloud is long and thin. A sphere must reach the bright end of the axis to
# include the bright grains, and so its key distance (about 0.25 here) also accepts
# colours far off the axis, of quite another hue. The axial distance measures along
# the axis and across it separately: its side distances are several times smaller.
#
# The scores of the layer, for both statistics (1 typical, 0 key colour or beyond).
# The axial distance is stricter: it marks the dark lines that cross the layer, and
# more single grains; the sphere marks the lines only faintly.
#
# These scores are what the image porosity uses with ``method = "color_statistics"``
# (``statistic = "axial"`` or ``"isotropic"``); see the section "Colour statistics:
# axial and isotropic distance" of
# :ref:`sphx_glr_auto_examples_porosity_plot_image_porosity.py`.

layer_rows = np.flatnonzero((labels.img == layer).any(axis=1))
window = slice(layer_rows[0], layer_rows[-1] + 1)
fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), layout="constrained")
for ax, fitted in zip(axes, (statistics, isotropic)):
    score = fitted.evaluate(baseline, labels).img
    shown = np.where(labels.img == layer, score, np.nan)[window]
    drawn = ax.imshow(shown, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(type(fitted.model).__name__, fontsize=10)
    ax.set_axis_off()
fig.colorbar(drawn, ax=axes, shrink=0.8, label="score")
