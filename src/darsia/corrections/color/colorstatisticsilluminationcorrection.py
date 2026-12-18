"""Illumination correction from patch-wise colour statistics.

One region (facies, label) has one true colour everywhere, so the local median colour of
a region follows the illumination; the illumination does not depend on the region. Per
colour channel, the log of the median of region k in patch p is modelled as the colour
of the region plus the light of the patch, ``log m_k(p) = a_k + l(p)``, and fitted by
weighted least squares. Patches shared by two regions tie their colours together, so
light differences between regions are found as well as within them. The correction
multiplies every image by the gain ``exp(-l)``, normalised to mean 1 over the pixels.
The model, the fit and the assumptions are written out in the Notes of
`ColorStatisticsIlluminationCorrection`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import skimage
from matplotlib.figure import Figure

import darsia
from darsia.signals.color.statistics.patchwise import (
    PatchwiseColorStatistics,
    _smooth_grid,
    _SmoothField,
)
from darsia.utils.augmented_plotting import plot_patch_maps

from .referencecolors import QuantileColors, ReferenceColors

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False

logger = logging.getLogger(__name__)

MIN_MEDIAN = 1e-3
"""Default lower bound of the median colours (colours in [0, 1]; finite log)."""
MAP_RESOLUTION = 0.125
"""Default resolution of the raster the gain is evaluated on before upsampling, as a
fraction of the image resolution (1: every pixel)."""


def _raster(shape: tuple[int, int], resolution: float) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns (pixels) of a raster at `resolution` of an image of `shape`.

    The raster cells are centred as in `cv2.resize`, so that bilinear upsampling lands
    on the pixel positions.
    """
    size = [max(1, round(n * resolution)) for n in shape]
    rows, cols = (
        (np.arange(n) + 0.5) * (full / n) - 0.5 for n, full in zip(size, shape)
    )
    return rows, cols


def fit_light(
    log_medians: np.ndarray, weights: np.ndarray, pixels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares of ``log m_k(p) = a_k + l(p)``, per colour channel.

    Exact solution of the normal equations. The light of a patch is the weighted mean
    of ``log m_k(p) - a_k`` over its regions; inserted into the equations of the colours,
    this leaves the K x K system ``S a = b`` (Schur complement, see the Notes of
    `ColorStatisticsIlluminationCorrection`), solved by least squares (minimum norm).
    The light has mean 0 over the pixels, which fixes the free constant (the overall
    brightness is kept). With regions and patches in several unconnected groups, the
    levels of the groups relative to each other are not determined (see
    `count_components`).

    Parameters
    ----------
    log_medians : np.ndarray
        Log median colours (K, 3, R, C) of K regions per patch.
    weights : np.ndarray
        Weights (K, 3, R, C), 0 where a region has no own fit in a patch.
    pixels : np.ndarray
        Pixels (R, C) of the fitted regions per patch, for the mean of the light.

    Returns
    -------
    np.ndarray
        Log light (3, R, C); 0 in patches without weight.
    np.ndarray
        Log colours (K, 3) of the regions.

    """
    num_regions, channels = weights.shape[:2]
    light = np.zeros(log_medians.shape[1:])
    colour = np.zeros((num_regions, channels))
    for c in range(channels):
        w = weights[:, c].reshape(num_regions, -1)
        y = log_medians[:, c].reshape(num_regions, -1)
        patch_weight = w.sum(axis=0)
        covered = patch_weight > 0
        w, y, patch_weight = w[:, covered], y[:, covered], patch_weight[covered]
        patch_sum = (w * y).sum(axis=0)
        # Schur complement: a weighted graph Laplacian of the regions.
        share = w / patch_weight
        schur = np.diag(w.sum(axis=1)) - share @ w.T
        rhs = (w * y).sum(axis=1) - share @ patch_sum
        colour[:, c] = np.linalg.lstsq(schur, rhs, rcond=None)[0]
        channel = np.zeros(covered.size)
        channel[covered] = (patch_sum - w.T @ colour[:, c]) / patch_weight
        light[c] = channel.reshape(light.shape[1:])
    # Gauge: mean 0 over the pixels, per channel; the colours take the shift.
    mean = (light * pixels).sum(axis=(1, 2)) / max(pixels.sum(), 1e-300)
    covered = weights.sum(axis=0) > 0
    light = np.where(covered, light - mean[:, None, None], 0.0)
    return light, colour + mean[None, :]


def fit_residuals(
    log_medians: np.ndarray,
    weights: np.ndarray,
    light: np.ndarray,
    colour: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted RMS of the residuals ``log m_k(p) - a_k - l(p)`` of `fit_light`.

    A residual is a relative deviation of a median from the model (0.05: about 5 %).
    Large residuals of a region mean that it does not have one colour, or that the
    light is not multiplicative there.

    Parameters
    ----------
    log_medians, weights : np.ndarray
        As in `fit_light`, (K, 3, R, C).
    light : np.ndarray
        Log light (3, R, C) from `fit_light`.
    colour : np.ndarray
        Log colours (K, 3) from `fit_light`.

    Returns
    -------
    np.ndarray
        RMS per region (K,), over its channels and patches.
    np.ndarray
        RMS per patch (R, C), over its regions and channels; NaN without weight.

    """
    squares = weights * (log_medians - colour[..., None, None] - light[None]) ** 2
    region_weight = weights.sum(axis=(1, 2, 3))
    patch_weight = weights.sum(axis=(0, 1))
    per_region = np.sqrt(
        squares.sum(axis=(1, 2, 3)) / np.maximum(region_weight, 1e-300)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        per_patch = np.where(
            patch_weight > 0, np.sqrt(squares.sum(axis=(0, 1)) / patch_weight), np.nan
        )
    return per_region, per_patch


def fit_spreads(
    log_colours: np.ndarray,
    weights: np.ndarray,
    light: np.ndarray,
    colour: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Spread of each reference colour over its patches, before and after the light.

    Per reference colour :math:`k` and channel, over its own patches: before, the RMS
    deviation of its colour :math:`m_k(p)` from its mean; after, the RMS deviation of
    the corrected colour :math:`m_k(p)\, e^{-l(p)}` from :math:`e^{a_k}` (the
    residual). Relative values are in the log, weighted as the fit (pixels x colour^2);
    absolute values in colour units, weighted by pixels. Before is the light the
    reference colour sees over the rig, after the colour error the correction leaves.

    Parameters
    ----------
    log_colours, weights : np.ndarray
        As in `fit_light`, (K, 3, R, C).
    light : np.ndarray
        Log light (3, R, C).
    colour : np.ndarray
        Log colours (K, 3).

    Returns
    -------
    np.ndarray
        Relative spread before (K, 3).
    np.ndarray
        Relative spread after (K, 3).
    np.ndarray
        Absolute spread before (K, 3).
    np.ndarray
        Absolute spread after (K, 3).

    """
    colours = np.exp(log_colours)
    pixels = weights / colours**2

    def rms(
        values: np.ndarray, weight: np.ndarray, centre: np.ndarray | None
    ) -> np.ndarray:
        total = np.maximum(weight.sum(axis=(2, 3)), 1e-300)
        if centre is None:
            centre = (weight * values).sum(axis=(2, 3)) / total
        squares = weight * (values - centre[..., None, None]) ** 2
        return np.sqrt(squares.sum(axis=(2, 3)) / total)

    return (
        rms(log_colours, weights, None),
        rms(log_colours - light[None], weights, colour),
        rms(colours, pixels, None),
        rms(colours * np.exp(-light)[None], pixels, np.exp(colour)),
    )


def count_components(weights: np.ndarray) -> int:
    """Connected parts of the graph of regions and patches that fix the light.

    A region and a patch are linked where the region has an own fit in the patch. On
    each connected part, the light is fixed up to one constant; the gauge (mean light
    0) fixes only one constant in total, so with more than one part the light levels
    of the parts relative to each other are not determined by the data.

    Parameters
    ----------
    weights : np.ndarray
        Weights (K, 3, R, C) as in `fit_light`.

    Returns
    -------
    int
        Number of connected parts that contain at least one region.

    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    links = weights.sum(axis=1).reshape(weights.shape[0], -1) > 0
    num_regions, num_patches = links.shape
    region, patch = np.nonzero(links)
    graph = csr_matrix(
        (np.ones(region.size), (region, num_regions + patch)),
        shape=(num_regions + num_patches,) * 2,
    )
    _, component = connected_components(graph, directed=False)
    return int(np.unique(component[:num_regions]).size)


def _linear_weights(
    num_out: int, num_in: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Neighbours and weight of linear upsampling from `num_in` to `num_out` cells.

    Cell centres as in `cv2.resize`; positions beyond the outer centres take the outer
    value. Returns the lower and upper neighbour (int64) and the weight of the upper one
    (float32), each (num_out,).
    """
    u = np.clip((np.arange(num_out) + 0.5) * num_in / num_out - 0.5, 0, num_in - 1)
    lower = np.minimum(u.astype(np.int64), num_in - 1)
    upper = np.minimum(lower + 1, num_in - 1)
    return lower, upper, (u - lower).astype(np.float32)


if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _multiply_bilinear(img, coarse, r0, r1, rw, c0, c1, cw):  # pragma: no cover
        """Multiply `img` (H, W, C) in place by `coarse` upsampled bilinearly."""
        height, width, channels = img.shape
        for i in prange(height):
            a, b, s = r0[i], r1[i], rw[i]
            for j in range(width):
                p, q, t = c0[j], c1[j], cw[j]
                for k in range(channels):
                    low = (1 - t) * coarse[a, p, k] + t * coarse[a, q, k]
                    high = (1 - t) * coarse[b, p, k] + t * coarse[b, q, k]
                    img[i, j, k] *= (1 - s) * low + s * high


class ColorStatisticsIlluminationCorrection(darsia.BaseCorrection):
    r"""Multiplicative illumination correction per colour channel from colour statistics.

    Setup (`setup`): `PatchwiseColorStatistics` with `ChannelQuantiles` fitted on a
    baseline gives the median colour (or other quantiles) of every region per patch
    (the patches it covers by at least `min_cover`). The light per patch and colour
    channel follows from `fit_light`, weighted by the inverse variance of the log median
    (pixels x median^2: dark channels are noisier). Patches without an own fit of any
    region take the light of their neighbours. The log gain is interpolated smoothly
    (cubic spline through the patch centres, linear beyond the outer centres, as the
    statistics), so the gain stays positive. The gain grid and the diagnostics of the
    fit (colours, residuals, groups) are stored.

    Correction (`correct_array`): the image times the gain, per colour channel, in blocks
    of rows (bounded memory); the gain is upsampled from a raster at `map_resolution`
    of the image resolution, evaluated once.

    Notes
    -----
    Everything below holds per colour channel; the channel index is dropped.

    **Data.** The baseline is divided into patches :math:`p`. For a region :math:`k`
    (facies or label) let :math:`n_k(p)` be its number of pixels in patch :math:`p`,
    :math:`P_k = \{p : n_k(p) \ge n_{\min}\}` its own patches (:math:`n_{\min}`:
    `min_cover` times the mean patch area), and :math:`m_k(p)` the median of its pixel
    values in :math:`p`, bounded below by `min_median`. By default all levels of the
    `ChannelQuantiles` statistic are used, the median (level 50) unless chosen otherwise
    (further colours: Reference colours, below).

    **Model.** A region has one true colour, the light multiplies it:
    :math:`m_k(p) = \rho_k\, L(p)\, e^{\varepsilon_k(p)}`. With :math:`a_k = \log
    \rho_k` and :math:`l(p) = \log L(p)`,

    .. math::

        \log m_k(p) = a_k + l(p) + \varepsilon_k(p), \qquad p \in P_k .

    The log makes the model linear in the unknowns, weighs relative deviations equally
    for dark and bright regions, and keeps the gain positive.

    **Fit.** Weighted least squares with a gauge condition,

    .. math::

        \min_{a, l} \; J(a, l) = \sum_k \sum_{p \in P_k} w_k(p)
        \bigl(\log m_k(p) - a_k - l(p)\bigr)^2
        \quad \text{s.t.} \quad \sum_p N(p)\, l(p) = 0,

    with :math:`N(p) = \sum_{k : p \in P_k} n_k(p)` and weights
    :math:`w_k(p) = n_k(p)\, m_k(p)^2`. These are the inverse variances of the log
    medians for pixel noise of equal size :math:`\sigma` in all regions and channels:
    :math:`\operatorname{Var}(m) \propto \sigma^2 / n`, so
    :math:`\operatorname{Var}(\log m) \approx \sigma^2 / (n\, m^2)`. The gauge fixes
    the free constant: the pixel-weighted mean of :math:`l` is 0, so the overall
    brightness is kept, and :math:`e^{a_k}` is the colour of region :math:`k` under the
    mean light (`region_colours`).

    `fit_light` solves the normal equations exactly. With :math:`y_k(p) = \log m_k(p)`,
    :math:`R_k = \sum_p w_k(p)` and :math:`D(p) = \sum_k w_k(p)` (covered patches,
    :math:`D(p) > 0`), the equation of :math:`l` gives the light of a patch as the
    weighted mean of the reports of its regions,

    .. math::

        l(p) = \frac{1}{D(p)} \sum_k w_k(p) \bigl(y_k(p) - a_k\bigr).

    Inserted into the equations of :math:`a` (Schur complement), this leaves a
    :math:`K \times K` system for the colours,

    .. math::

        S a = b, \qquad
        S_{kj} = \delta_{kj} R_k - c_{kj}, \quad
        c_{kj} = \sum_p \frac{w_k(p)\, w_j(p)}{D(p)}, \qquad
        b_k = \sum_p w_k(p) \Bigl(y_k(p) - \frac{1}{D(p)} \sum_j w_j(p)\, y_j(p)\Bigr).

    :math:`S` is a weighted graph Laplacian of the regions (rows sum to 0): regions are
    linked with the conductance :math:`c_{kj}` through the patches they share. Its
    kernel are the constants on each connected group (see Identifiability), to which
    :math:`b` is orthogonal; the least-squares solution of minimum norm is taken, then
    :math:`l` from the equation above, then the shift to the gauge. :math:`K` is the
    number of regions, so the solve is cheap and exact, without iteration or tolerance.
    Regions linked through few patches (a small spectral gap of :math:`S`) have colours
    that are sensitive to the data: a statistical, not a numerical, limitation.

    **Identifiability.** Let :math:`G` be the bipartite graph of regions and patches
    with an edge for :math:`p \in P_k`. :math:`J` vanishes for :math:`\varepsilon = 0`
    exactly when :math:`a_k + l(p)` is constant along the edges, so on each connected
    component of :math:`G` the data fix :math:`a` and :math:`l` up to one constant
    (:math:`a_k \mapsto a_k + c`, :math:`l \mapsto l - c`). The gauge removes one
    constant in total: with one component the fit is unique, with more the light levels
    of the components relative to each other are not determined (`components`, a
    warning). Within a region, the light between any two of its patches is fixed
    directly, near or far; between regions only through patches they share. Layers of
    the same material given as one region (facies) therefore fix the light between
    them directly, separate layers (labels) only through chains of boundary patches,
    in which a real colour trend inside a layer is read as light.

    **Continuity: data, light, gain.** Three objects are to be told apart. (i) The light
    each region reports, :math:`\hat l_k(p) = \log m_k(p) - a_k` on :math:`P_k`: one
    field per region on its own patches, not continuous across regions, and not required
    to be. (ii) The fitted light, the weighted mean of the reports in a patch,
    :math:`l(p) = \sum_k w_k(p)\, \hat l_k(p) / \sum_k w_k(p)` (from the normal equation
    of :math:`l`); nothing couples neighbouring patches. (iii) The gain :math:`G` below:
    continuous, and the same for all regions. With the residuals
    :math:`\varepsilon_k(p) = \hat l_k(p) - l(p)`, the normal equations of :math:`l`
    and :math:`a` read

    .. math::

        \sum_k w_k(p)\, \varepsilon_k(p) = 0 \quad \text{per patch}, \qquad
        \sum_{p \in P_k} w_k(p)\, \varepsilon_k(p) = 0 \quad \text{per region}.

    Hence :math:`\varepsilon = 0` in a patch with a single region: there, the light is
    whatever the region reports, and only patches shared by regions test the model. In a
    patch shared by regions :math:`A` and :math:`B` with the disagreement
    :math:`d(p) = \hat l_A(p) - \hat l_B(p)` and :math:`W = w_A + w_B`,

    .. math::

        \varepsilon_A = \frac{w_B}{W}\, d, \qquad
        \varepsilon_B = -\frac{w_A}{W}\, d, \qquad
        \text{RMS}(p) = |d|\, \frac{\sqrt{w_A w_B}}{w_A + w_B} \le \frac{|d|}{2},

    and for two regions the per-region equation gives :math:`\sum_p (w_A w_B / W)\,
    d(p) = 0` over their shared patches: the colours are placed such that the
    disagreement vanishes on average, and only its variation along the boundaries
    remains. After the correction, region :math:`k` in patch :math:`p` is off its colour
    :math:`e^{a_k}` by :math:`\varepsilon_k(p)` (relative, up to the interpolation): the
    residuals are the colour errors left by the correction. A pattern in :math:`d`
    points to its cause: random signs are noise; a sign that follows the position or the
    layer means a region with more than one colour (A1); a :math:`d` that follows the
    light, :math:`d \approx (\beta_A - \beta_B)\, l`, means materials responding
    differently to the light, :math:`\log m_k = a_k + \beta_k l` (not modelled).

    **Reference colours.** The reference colours of a region are discrete points of its
    colour distribution: per-channel quantiles (`QuantileColors`, the default, with the
    median as level 50), the median of any statistic (`MedianColors`), points on
    its main colour axis (`AxisColors`). Above, :math:`k` runs over the regions with
    their medians. With `references`, each further
    point is one more row :math:`k` with its own colour :math:`a_k` and the same light,
    compared only with itself across patches, and the formulas above hold with "region"
    read as "reference colour"; its weight :math:`w_k` may carry a factor
    (`ReferenceColors.weight`, e.g. `normal_quantile_weight`). Under a product the
    whole distribution scales with the light, so all points report the same light. The
    points of one region share its patches, so even a patch with a single region now
    tests the model: a distribution whose shape changes with the light (an added offset
    (A2), a tone curve, noise) makes its points disagree; one gain cannot match them
    all, and the fit splits the difference.

    **Quantile colours.** The quantile colour at level :math:`\alpha`, e.g. ``q10``, is
    not :math:`\alpha` of a colour but three separate percentiles, one per channel,
    :math:`q_\alpha = (P_\alpha c_r, P_\alpha c_g, P_\alpha c_b)` over the pixels of the
    region in the patch (`ChannelQuantiles`). Its components can come from different
    pixels, so it need not be the colour of any pixel. Where the channels are correlated,
    the same pixels are low in all channels and it is close to a real colour: in sand
    layers the colours spread mainly along a brightness axis, so ``q10`` is roughly the
    colour of the darker grains and ``q90`` that of the brighter ones; grains of another
    hue are mixed with other pixels, channel by channel. Either way, a positive gain per
    channel keeps the order of the values in each channel, so every quantile colour
    follows even a coloured light :math:`L = (L_r, L_g, L_b)` exactly,
    :math:`P_\alpha c_c \mapsto L_c\, P_\alpha c_c` per channel :math:`c`: all the fit
    needs.

    **Histogram view.** Per channel, the quantiles :math:`q_{k,\alpha}(p)` sample the
    quantile function of region :math:`k` in patch :math:`p` (the inverse of its
    cumulative histogram :math:`F_{k,p}`); the median is :math:`\alpha = 50\,\%`, so the
    levels ``(10, 50, 90)`` of `QuantileColors` are a coarse histogram. A gain shifts
    the log colours, :math:`\log q_{k,\alpha}(p) = a_{k,\alpha} + l(p)`, so the quantiles
    move with the light, while the count of a fixed colour bin does not. The
    Wasserstein-2 distance of two 1-D distributions is the :math:`L^2` distance of their
    quantile functions,

    .. math::

        W_2^2(\mu, \nu) = \int_0^1 \bigl(Q_\mu(\alpha) - Q_\nu(\alpha)\bigr)^2
        \,\mathrm{d}\alpha,

    and the fit above is its sampled form in the log, minimised over one shift
    :math:`l(p)` per patch, shared by all regions: histogram matching under a gain. The
    distance is a score (the spreads in the Diagnostics); its minimiser is a map, the
    optimal transport map :math:`T_{k,p} = Q_k \circ F_{k,p}` that takes each colour of
    the patch to the colour at the same level of the region. The correction keeps only
    the shift of this map; a map that also changes the shape (a gamma, an offset, a
    free monotone map: a colour-dependent correction) is not modelled. Per-channel
    quantiles are points of the 1-D marginals, combined channel by channel; the axis
    points are points of the joint distribution, on one 3-D axis per region.

    **Uncovered patches and interpolation.** Patches without an own fit of any region
    take a smooth extension of :math:`l` from their neighbours. The gain at the patch
    centres is :math:`g(p) = e^{-l(p)}`; :math:`\log g` is interpolated smoothly over
    the image (cubic splines through the patch centres, continued linearly beyond the
    outer centres), :math:`G(x) = \exp(\widetilde{\log g}(x)) > 0`.

    **Correction.** :math:`I(x) \mapsto G(x)\, I(x)` for every image :math:`I`; the gain
    is evaluated on a raster at `map_resolution` of the image resolution and upsampled
    bilinearly. With raster step :math:`h` (pixels, the inverse of `map_resolution`)
    and patch size :math:`L` (pixels), the relative error is
    about :math:`(h/L)^2/8`, far below the image noise unless the patches are only a few
    raster cells wide.

    **Encoded colours.** With a power-law encoding :math:`v = u^{1/\gamma}` (sRGB away
    from black), :math:`u = \rho L` gives :math:`v = \rho^{1/\gamma} L^{1/\gamma}`: still
    a product of colour and light, and medians commute with the monotone encoding. So
    the model holds for the encoded values as they are, with the light
    :math:`L^{1/\gamma}`.

    **Assumptions.** (A1) Each region has one colour distribution, the same in every
    patch; the patch median represents it (the pore colour dominates the patch); other
    materials are left out by region (`ids`) or, where the segmentation does not
    separate them (water above the sand, a colour checker), by area (`mask`). (A2) The
    light is multiplicative per channel: no added light (stray light, reflections, the
    black level of the camera), which lifts dark regions by an offset no gain removes.
    (A3) The light is the same for all regions in a patch and varies slowly on the scale
    of the patches; there is no smoothness term beyond the interpolation. (A4) Pixel
    noise of equal size in all regions and channels (the weights). (A5) The graph
    :math:`G` is connected. (A6) The light acts on each colour channel on its own
    (diagonal, von Kries model): exact when the spectrum of the light changes only in
    intensity within each band of the sensor; broad, overlapping bands under a light
    whose colour changes over the rig couple the channels, which is not modelled.

    **Strengths.** No images besides the baseline; the contrast between regions is kept;
    the fit is a convex, linear least-squares problem in the log; the gain is positive;
    the channels are fitted separately, so an error in one channel does not leak into
    the others; medians per channel are invariant under a light acting per channel, so
    the grains need no mask as long as the pore colour dominates a patch.

    **Limitations.** Within a region, light and a true colour trend (packing, fines,
    moisture) cannot be told apart: in patches with a single region the median is
    flattened exactly, both. With one baseline the fit knows only the colours of the
    baseline; that the gain is right for other colours (a tracer) follows from (A6)
    alone, not from the data. An added offset (black level of the camera, stray light)
    or a tone curve of the camera that is not a power law breaks the product (A2), most
    in dark channels; a tone mapping that varies over the image (adaptive range or HDR
    modes of the camera) breaks it altogether, so photos should be taken without. The
    model is for (encoded) RGB, not for perceptual spaces such as LAB, in which the
    light is no longer a product. By default all reference colours are weighted alike
    (:math:`n_k m_k^2`), although quantiles far from the median are noisier;
    `normal_quantile_weight` weights them by their sampling noise under a normal
    distribution, which does not account for a shape that changes with the light. Levels
    close to 0 or 100 % pick up outliers (reflections, other grains).

    **Diagnostics.** `region_residuals` (:math:`\sqrt{\sum_p w \varepsilon^2 / \sum_p
    w}` per region, over its patches and the channels) and `patch_residuals` (per patch,
    over its regions and the channels) are relative deviations from the model: a large
    value marks a region that is not one colour, or light that is not multiplicative
    there (A1, A2). `fit_spreads` gives per region and channel the spread of its colour
    over its patches before the correction (the light it sees over the rig) and after
    (the residual: the colour error the correction leaves), relative and in colour
    units. The residual is measured on the colours the light was fitted on, and is zero
    by construction in patches with a single region, so it is a lower bound of the
    error for other colours. `region_table` lists the fit per region (pixels, patches,
    colour :math:`e^{a_k}`, spreads), `fit_figure` maps the light :math:`l` and the
    residual per patch. In the workflows they are written to `illumination_regions.csv`
    and `illumination_light.jpg` in the rig figures.
    """

    def __init__(self) -> None:
        self.rows: np.ndarray | None = None
        """Rows of the patch centres (pixels)."""
        self.cols: np.ndarray | None = None
        """Columns of the patch centres (pixels)."""
        self.grid: np.ndarray | None = None
        """Gain per colour channel at the patch centres (3, R, C)."""
        self.shape: tuple[int, int] | None = None
        """Shape (rows, cols) of the images the correction was set up for."""
        self.map_resolution: float = MAP_RESOLUTION
        """Resolution of the raster the gain is evaluated on (see `coarse`)."""
        # Diagnostics of the fit (setup only; stored, not needed to correct).
        self.region_ids: np.ndarray | None = None
        """Region of each reference colour the light was fitted on (K,)."""
        self.region_references: np.ndarray | None = None
        """Name of each reference colour (K,), e.g. ``"median"``, ``"q10"``."""
        self.region_colours: np.ndarray | None = None
        """Each reference colour under the mean light, ``exp(a_k)``, (K, 3)."""
        self.region_pixels: np.ndarray | None = None
        """Pixels of the region of each reference colour in its own patches (K,)."""
        self.region_patches: np.ndarray | None = None
        """Patches with an own fit of each reference colour (K,)."""
        self.region_residuals: np.ndarray | None = None
        """RMS of the log residuals of each reference colour (K,), `fit_residuals`."""
        self.region_spreads: np.ndarray | None = None
        """Relative spread of each reference colour before the correction (K, 3)."""
        self.region_residuals_rgb: np.ndarray | None = None
        """Relative spread after the correction, the residual per channel (K, 3)."""
        self.region_spreads_abs: np.ndarray | None = None
        """Absolute spread before the correction, colour units (K, 3)."""
        self.region_residuals_abs: np.ndarray | None = None
        """Absolute spread after the correction, colour units (K, 3)."""
        self.patch_residuals: np.ndarray | None = None
        """RMS of the log residuals per patch (R, C); NaN without an own fit."""
        self.components: int | None = None
        """Connected parts of the region-patch graph, see `count_components`."""
        self._fields: list[_SmoothField] | None = None
        self._coarse: np.ndarray | None = None

    def setup(
        self,
        baseline: darsia.Image,
        regions: darsia.Image,
        statistics: PatchwiseColorStatistics,
        ids: list[int] | None = None,
        min_median: float = MIN_MEDIAN,
        map_resolution: float = MAP_RESOLUTION,
        references: Sequence[ReferenceColors] = (QuantileColors(),),
        mask: darsia.Image | None = None,
    ) -> ColorStatisticsIlluminationCorrection:
        """Fit the gain field on a baseline.

        Parameters
        ----------
        baseline : darsia.Image
            Colour image (shape-corrected baseline).
        regions : darsia.Image
            Regions (labels, facies or one global region) on the grid of the baseline.
        statistics : PatchwiseColorStatistics
            Statistics to fit (patches, minimum pixels, smoothing); fitted here. The
            model must match `references`: `ChannelQuantiles` for `QuantileColors`.
        ids : list[int], optional
            Regions to fit the light on, e.g. the sand layers without the frame or the
            air above the sand (default: all). The gain applies to the whole image.
        min_median : float
            Lower bound of the reference colours (colours in [0, 1]), for a finite log;
            bounded colours get almost no weight.
        map_resolution : float
            Resolution of the raster the gain is evaluated on before it is upsampled
            bilinearly to the image, as a fraction of the image resolution, in (0, 1]
            (see `coarse`); kept for the correction.
        references : Sequence[ReferenceColors]
            Reference colours of each region (default: all levels of the
            `ChannelQuantiles` model), e.g. ``(QuantileColors((10, 50, 90)),)``; see the
            Notes.
        mask : darsia.Image, optional
            Boolean, on the grid of the baseline: the pixels to fit on (default: all),
            e.g. without the water above the sand or the colour checker. The gain
            applies to the whole image.

        Returns
        -------
        ColorStatisticsIlluminationCorrection
            Self.

        """
        if not min_median > 0:
            raise ValueError(f"min_median must be positive, got {min_median}.")
        if not 0 < map_resolution <= 1:
            raise ValueError(f"map_resolution must be in (0, 1], got {map_resolution}.")
        with darsia.timed("illumination: colour statistics fit"):
            statistics.fit(baseline, regions, mask=mask)

        with darsia.timed("illumination: light per patch"):
            log_colours, weights, kept, names, region_pixels = [], [], [], [], []
            pixels = np.zeros(statistics.patches)
            for k in statistics.grids:
                if ids and k not in ids:
                    continue
                counts = statistics.counts[k]
                own = np.where(counts >= statistics.min_pixels, counts, 0.0)
                pixels += own
                if own.sum() <= 0:
                    # No patch with an own fit: no information on the illumination.
                    logger.info(f"Illumination: region {k} has no patch of its own.")
                    continue
                for reference in references:
                    for name, colours in reference(statistics, k).items():
                        colours = np.maximum(colours, min_median)
                        log_colours.append(np.log(colours))
                        weights.append(own * colours**2 * reference.weight(name))
                        kept.append(int(k))
                        names.append(name)
                        region_pixels.append(int(own.sum()))
            if not log_colours:
                raise ValueError(
                    "No (chosen) region covers enough of a patch (min_cover) for an "
                    "illumination correction; use fewer patches or a smaller "
                    "min_cover."
                )
            log_colours, weights = np.array(log_colours), np.array(weights)
            light, colour = fit_light(log_colours, weights, pixels)
            region_residuals, self.patch_residuals = fit_residuals(
                log_colours, weights, light, colour
            )
            (
                self.region_spreads,
                self.region_residuals_rgb,
                self.region_spreads_abs,
                self.region_residuals_abs,
            ) = fit_spreads(log_colours, weights, light, colour)
            self.components = count_components(weights)
            covered = weights.sum(axis=(0, 1)) > 0
            if not covered.all():
                # Patches without an own fit of any region: from their neighbours.
                light = _smooth_grid(light, covered.astype(float), 0.0)
            self.grid = np.exp(-light)
            self.region_ids = np.array(kept)
            self.region_references = np.array(names)
            self.region_colours = np.exp(colour)
            self.region_pixels = np.array(region_pixels)
            self.region_patches = (weights.sum(axis=1) > 0).sum(axis=(1, 2))
            self.region_residuals = region_residuals
            logger.info(
                f"Illumination: light fitted ({len(set(kept))} regions, "
                f"{len(kept)} reference colours, {weights[0, 0].size} patches)."
            )
        self._log_diagnostics()

        self.rows = np.asarray(statistics.rows, dtype=float)
        self.cols = np.asarray(statistics.cols, dtype=float)
        self.shape = tuple(int(n) for n in baseline.img.shape[:2])
        self.map_resolution = float(map_resolution)
        self._fields = None
        self._coarse = None
        logger.info(
            "Illumination gain range per channel: "
            + ", ".join(
                f"{np.min(g):.3f}-{np.max(g):.3f}" for g in self.grid.reshape(3, -1)
            )
        )
        return self

    @property
    def light(self) -> np.ndarray:
        """Log light ``l(p)`` per colour channel at the patch centres (3, R, C).

        Mean 0 over the pixels of the fitted regions; ``exp(l)`` is the light relative
        to the mean (1.1: 10 % brighter), the gain its inverse.
        """
        if self.grid is None:
            raise ValueError("The illumination correction is not set up.")
        return -np.log(self.grid)

    def _check_diagnostics(self) -> None:
        if self.region_ids is None or self.patch_residuals is None:
            raise ValueError(
                "No diagnostics: the correction is not set up, or was saved without them."
            )

    def region_table(self) -> pd.DataFrame:
        """Fit per reference colour: colour, and its spread before and after.

        Returns
        -------
        pd.DataFrame
            One row per reference colour (per region with the median only), with the
            columns `region`, `reference`, `pixels`, `patches` (with an own fit),
            `colour_r`, `colour_g`, `colour_b` (colour under the mean light,
            ``exp(a_k)``, encoded), and per channel `c` (`fit_spreads`):
            `before_c_percent` and `after_c_percent` (relative spread over the
            patches before and after the correction), `before_c` and `after_c`
            (the same in colour units). NaN for a correction saved without them.

        """
        self._check_diagnostics()
        colours = np.asarray(self.region_colours)
        table = {
            "region": self.region_ids,
            "reference": self.region_references,
            "pixels": self.region_pixels,
            "patches": self.region_patches,
            **{f"colour_{c}": colours[:, i] for i, c in enumerate("rgb")},
        }
        for name, values, scale, unit in (
            ("before", self.region_spreads, 100, "_percent"),
            ("after", self.region_residuals_rgb, 100, "_percent"),
            ("before", self.region_spreads_abs, 1, ""),
            ("after", self.region_residuals_abs, 1, ""),
        ):
            if values is None:
                values = np.full(colours.shape, np.nan)
            for i, c in enumerate("rgb"):
                table[f"{name}_{c}{unit}"] = scale * np.asarray(values)[:, i]
        return pd.DataFrame(table)

    def fit_figure(self) -> Figure:
        """Light per colour channel and RMS residual per patch.

        Maps at patch resolution, each patch drawn over its pixels
        (`darsia.plot_patch_maps`): the light in percent from the mean (symmetric
        colour scale) and the residual, grey in patches without an own fit of a
        region.

        Returns
        -------
        Figure
            The figure (not shown, not closed).

        """
        self._check_diagnostics()
        relative = 100 * (np.exp(self.light) - 1)
        bound = max(float(np.max(np.abs(relative))), 1e-6)
        titles = [
            f"light, {name} (percent from the mean)"
            for name in ("red", "green", "blue")
        ]
        return plot_patch_maps(
            [*relative, 100 * self.patch_residuals],
            [*titles, "RMS residual per patch (grey: no region of its own)"],
            self.rows,
            self.cols,
            self.shape,
            suptitle=f"Illumination fit ({self.components} group(s))",
            labels="%",
            cmap=["coolwarm"] * 3 + ["viridis"],
            vmin=[-bound] * 3 + [0.0],
            vmax=[bound] * 3 + [None],
        )

    def _log_diagnostics(self) -> None:
        """Log the fitted colours, spreads and light (one line per region)."""
        logger.info(
            "Illumination: region (reference colour), pixels, patches, colour under "
            "the mean light (R, G, B), spread over the patches before -> after the "
            "correction (RMS over R, G, B; relative, and in colour units)"
        )
        spreads = [
            np.sqrt(np.mean(np.asarray(values) ** 2, axis=1))
            for values in (
                self.region_spreads,
                self.region_residuals_rgb,
                self.region_spreads_abs,
                self.region_residuals_abs,
            )
        ]
        for k, name, n, p, c, s in zip(
            self.region_ids,
            self.region_references,
            self.region_pixels,
            self.region_patches,
            self.region_colours,
            zip(*spreads),
        ):
            logger.info(
                f"Illumination: region {k} ({name}): {n} px, {p} patches, colour "
                f"({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}), spread {100 * s[0]:.1f} % -> "
                f"{100 * s[1]:.1f} % ({s[2]:.4f} -> {s[3]:.4f})"
            )
        before, after, before_abs, after_abs = (
            np.average(s, weights=self.region_pixels) for s in spreads
        )
        logger.info(
            "Illumination: colour spread of the reference colours over the rig (mean "
            f"weighted by pixels): {100 * before:.1f} % before, {100 * after:.1f} % "
            f"after ({before_abs:.4f} before, {after_abs:.4f} after, colour units)"
        )
        relative = np.exp(self.light)
        logger.info(
            "Illumination: light relative to the mean per channel (R, G, B): "
            + ", ".join(f"{np.min(x):.2f}-{np.max(x):.2f}" for x in relative)
        )
        if self.components > 1:
            logger.warning(
                f"Illumination: the regions and patches form {self.components} separate "
                "groups (no patch is shared between them), so their light levels "
                "relative to each other are not determined; use fewer or larger "
                "patches, a smaller min_cover, or regions that meet in patches."
            )

    @property
    def fields(self) -> list[_SmoothField]:
        """Interpolated log gain per colour channel."""
        if self._fields is None:
            if self.grid is None:
                raise ValueError("The illumination correction is not set up.")
            self._fields = [
                _SmoothField(self.rows, self.cols, np.log(g)) for g in self.grid
            ]
        return self._fields

    def gain(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Gain on the grid `rows` x `cols` (increasing pixel positions), (R, C, 3)."""
        return np.exp(np.stack([field(rows, cols) for field in self.fields], axis=-1))

    @property
    def coarse(self) -> np.ndarray:
        """Gain on a raster at `map_resolution`, (Hc, Wc, 3) float32.

        The raster cells are centred as in `cv2.resize`, so that bilinear upsampling
        lands on the pixel positions; the gain is smooth, so the upsampled gain equals
        the spline up to far below the noise of an image.
        """
        if self._coarse is None:
            rows, cols = _raster(self.shape, self.map_resolution)
            self._coarse = self.gain(rows, cols).astype(np.float32)
        return self._coarse

    def correct_array(
        self, img: np.ndarray, block_pixels: int = 2_000_000
    ) -> np.ndarray:
        """Multiply an image by the gain, per colour channel.

        The gain is upsampled bilinearly from `coarse`: in one compiled pass, or
        without numba in blocks of rows.

        Parameters
        ----------
        img : np.ndarray
            Colour image (H, W, 3) on the grid of the setup; integers are converted to
            float32 in [0, 1]. Floats are corrected in place.
        block_pixels : int
            Pixels per block of rows (bounds the memory).

        Returns
        -------
        np.ndarray
            Corrected image (floats, not clipped).

        """
        if img.ndim != 3 or img.shape[-1] != 3:
            raise ValueError(f"Expected a colour image (H, W, 3), got {img.shape}.")
        if tuple(img.shape[:2]) != self.shape:
            raise ValueError(
                f"Image shape {img.shape[:2]} differs from the shape {self.shape} of "
                "the illumination correction."
            )
        if not np.issubdtype(img.dtype, np.floating):
            img = skimage.img_as_float32(img)
        coarse = self.coarse
        height, width = self.shape
        r0, r1, rw = _linear_weights(height, coarse.shape[0])
        c0, c1, cw = _linear_weights(width, coarse.shape[1])
        if NUMBA_AVAILABLE and img.flags.c_contiguous:
            _multiply_bilinear(img, coarse.astype(img.dtype), r0, r1, rw, c0, c1, cw)
            return img
        cw = cw[None, :, None]
        block = max(1, block_pixels // width)
        for start in range(0, height, block):
            stop = min(start + block, height)
            s = rw[start:stop, None, None]
            rows = (1 - s) * coarse[r0[start:stop]] + s * coarse[r1[start:stop]]
            img[start:stop] *= (1 - cw) * rows[:, c0] + cw * rows[:, c1]
        return img

    _DIAGNOSTICS = (
        "region_ids",
        "region_references",
        "region_colours",
        "region_pixels",
        "region_patches",
        "region_residuals",
        "region_spreads",
        "region_residuals_rgb",
        "region_spreads_abs",
        "region_residuals_abs",
        "patch_residuals",
    )
    """Diagnostic arrays stored with the gain (all small)."""

    def save(self, path: Path) -> None:
        """Save the gain grid and the diagnostics (a few kB) to a npz file.

        Parameters
        ----------
        path : Path
            Path to the file.

        """
        if self.grid is None:
            raise ValueError("The illumination correction is not set up.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        diagnostics = {
            name: getattr(self, name)
            for name in self._DIAGNOSTICS
            if getattr(self, name) is not None
        }
        if self.components is not None:
            diagnostics["components"] = np.array(self.components)
        np.savez(
            path,
            class_name=type(self).__name__,
            rows=self.rows,
            cols=self.cols,
            grid=self.grid,
            shape=np.array(self.shape),
            map_resolution=np.array(self.map_resolution),
            **diagnostics,
        )
        logger.info(f"Illumination correction saved to {path}.")

    def load(self, path: Path) -> None:
        """Load the gain grid and the diagnostics (if stored) from a npz file.

        Parameters
        ----------
        path : Path
            Path to the file.

        """
        data = np.load(path)
        self.rows = data["rows"]
        self.cols = data["cols"]
        self.grid = data["grid"]
        self.shape = tuple(int(n) for n in data["shape"])
        self.map_resolution = float(data["map_resolution"])
        for name in self._DIAGNOSTICS:
            setattr(self, name, data[name] if name in data.files else None)
        if self.region_references is None and self.region_ids is not None:
            # Saved before the reference colours: the medians only.
            self.region_references = np.full(len(self.region_ids), "median")
        self.components = (
            int(data["components"]) if "components" in data.files else None
        )
        self._fields = None
        self._coarse = None
