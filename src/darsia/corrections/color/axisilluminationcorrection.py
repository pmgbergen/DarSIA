"""Illumination correction beyond the diagonal: an affine residual map per patch.

Applied after :class:`~darsia.ColorStatisticsIlluminationCorrection` (per-channel gain),
it matches the 3-D color histograms of each region across the patches through points
along each patch's own main color axis (`AxisQuantiles`): a small affine map per patch,
in exp-log form ``c -> expm(Lambda(p)) c + b(p)``. The model, the fit and its limits are
written out in the Notes of `AxisIlluminationCorrection`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
import skimage

import darsia
from darsia.signals.color.statistics.patchwise import (
    PatchwiseColorStatistics,
    _smooth_grid,
    _SmoothField,
)

from .colorstatisticsilluminationcorrection import COARSE_WIDTH, _linear_weights
from .referencecolors import AxisQuantileColors, ReferenceColors

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False

logger = logging.getLogger(__name__)

DAMPING = 1.0
"""Default damping of `fit_affine_residual`: a ridge (Tikhonov) penalty on the log map,
relative to the spread of a patch's points; larger is smoother and corrects less; raise
it (up to about 3) if tracer colors ripple."""


def reference_points(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Reference of each point: its median over the patches with weight.

    Parameters
    ----------
    points : np.ndarray
        Points (K, 3, R, C): K reference points (regions x levels) per patch.
    weights : np.ndarray
        Weights (K, R, C), 0 where a point has no own fit.

    Returns
    -------
    np.ndarray
        References (K, 3); NaN for a point without weight.

    """
    references = np.full(points.shape[:2], np.nan)
    for k in range(len(points)):
        own = weights[k] > 0
        if own.any():
            references[k] = np.median(points[k][:, own], axis=1)
    return references


def fit_affine_residual(
    points: np.ndarray, references: np.ndarray, weights: np.ndarray, damping: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""Affine map per patch from its points to their references, in exp-log form.

    Per patch, weighted least squares with a ridge (Tikhonov) penalty on the linear
    part, scaled by the damping,

    .. math::

        \min_{\Lambda, b} \sum_k w_k \bigl|(I + \Lambda) x_k + b - X_k\bigr|^2
        + \lambda |\Lambda|_F^2, \qquad
        \lambda = \text{damping}\; \operatorname{tr} S / 3,

    with :math:`S` the weighted scatter matrix of the patch's points (weights summing
    to 1), so the damping does not depend on the color scale. The solution is
    :math:`\Lambda^T = (S + \lambda I)^{-1} \sum_k w_k \bar x_k (\bar X_k - \bar x_k)^T`
    (centred points). :math:`\Lambda` is the first-order log of the map,
    :math:`\exp(\Lambda) \approx I + \Lambda`; the offset is then fitted for
    :math:`M = \exp(\Lambda)`: :math:`b = \bar X - M \bar x` (weighted means). Points
    on one line (one region) fix :math:`\Lambda` only along the line; the damping keeps
    the rest 0.

    Parameters
    ----------
    points : np.ndarray
        Points (K, 3, R, C).
    references : np.ndarray
        References (K, 3) (`reference_points`).
    weights : np.ndarray
        Weights (K, R, C), 0 where a point has no own fit.
    damping : float
        Relative damping, positive.

    Returns
    -------
    np.ndarray
        Log map :math:`\Lambda` (3, 3, R, C); 0 in patches without weight or with a
        single point.
    np.ndarray
        Offset :math:`b` (3, R, C); 0 in patches without weight.

    """
    if not damping > 0:
        raise ValueError(f"damping must be positive, got {damping}.")
    rows, cols = weights.shape[1:]
    log_map = np.zeros((3, 3, rows, cols))
    offset = np.zeros((3, rows, cols))
    for i in range(rows):
        for j in range(cols):
            w = weights[:, i, j]
            own = w > 0
            if not own.any():
                continue
            w = w[own] / w[own].sum()
            x, target = points[own, :, i, j], references[own]
            x_mean, target_mean = w @ x, w @ target
            xc = x - x_mean
            scatter = xc.T @ (w[:, None] * xc)
            spread = np.trace(scatter)
            lam = np.zeros((3, 3))
            if spread > 0:
                cross = xc.T @ (w[:, None] * (target - target_mean - xc))
                penalty = damping * spread / 3 * np.eye(3)
                lam = np.linalg.solve(scatter + penalty, cross).T
            log_map[:, :, i, j] = lam
            offset[:, i, j] = target_mean - scipy.linalg.expm(lam) @ x_mean
    return log_map, offset


def segment_report(
    statistics: PatchwiseColorStatistics,
    references: Sequence[ReferenceColors] = (AxisQuantileColors(),),
    ids: list[int] | None = None,
) -> pd.DataFrame:
    """Per region: how far its segment varies over the patches, from fitted statistics.

    Per region, over its own patches: the tilt (degrees) of the segment from its first
    to its last reference point against the segment of the medians of these points
    (`reference_points`), and the point misfit, the mean distance of the points from
    their medians relative to the norm of the medians (%). Fit the statistics on an
    image before and after a correction to see what the correction leaves.

    Parameters
    ----------
    statistics : PatchwiseColorStatistics
        Fitted statistics, e.g. with `AxisQuantiles`.
    references : Sequence[ReferenceColors]
        Reference points per region; the segment runs from the first to the last one.
    ids : list[int], optional
        Regions to report (default: all).

    Returns
    -------
    pd.DataFrame
        One row per region: ``region``, ``patches``, ``tilt_median``, ``tilt_p90``
        (degrees), ``misfit_median``, ``misfit_p90`` (%).

    """
    rows = []
    for k in statistics.grids:
        if ids and k not in ids:
            continue
        own = statistics.counts[k] >= statistics.min_pixels
        if not own.any():
            continue
        points = np.array(
            [
                colors[:, own]
                for reference in references
                for colors in reference(statistics, k).values()
            ]
        )
        medians = np.median(points, axis=2)
        segments = points[-1] - points[0]
        reference = medians[-1] - medians[0]
        cosine = (reference @ segments) / np.maximum(
            np.linalg.norm(reference) * np.linalg.norm(segments, axis=0), 1e-300
        )
        tilt = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        misfit = (
            np.linalg.norm(points - medians[..., None], axis=1).mean(axis=0)
            / np.linalg.norm(medians, axis=1).mean()
            * 100
        )
        rows.append(
            {
                "region": int(k),
                "patches": int(own.sum()),
                "tilt_median": float(np.median(tilt)),
                "tilt_p90": float(np.percentile(tilt, 90)),
                "misfit_median": float(np.median(misfit)),
                "misfit_p90": float(np.percentile(misfit, 90)),
            }
        )
    return pd.DataFrame(rows)


if NUMBA_AVAILABLE:

    @njit(inline="always", cache=True)
    def _entry(coarse, a, b, p, q, s, t, k, m):  # pragma: no cover
        """Entry (k, m) of `coarse` (Hc, Wc, 3, 4), bilinear in rows a, b, cols p, q."""
        low = (1 - t) * coarse[a, p, k, m] + t * coarse[a, q, k, m]
        high = (1 - t) * coarse[b, p, k, m] + t * coarse[b, q, k, m]
        return (1 - s) * low + s * high

    @njit(parallel=True, cache=True)
    def _affine_bilinear(img, coarse, r0, r1, rw, c0, c1, cw):  # pragma: no cover
        """Map `img` (H, W, 3) in place by ``M c + b``, `coarse` (Hc, Wc, 3, 4) bilinear."""
        height, width, _ = img.shape
        for i in prange(height):
            a, b, s = r0[i], r1[i], rw[i]
            for j in range(width):
                p, q, t = c0[j], c1[j], cw[j]
                red, green, blue = img[i, j, 0], img[i, j, 1], img[i, j, 2]
                for k in range(3):
                    img[i, j, k] = (
                        _entry(coarse, a, b, p, q, s, t, k, 0) * red
                        + _entry(coarse, a, b, p, q, s, t, k, 1) * green
                        + _entry(coarse, a, b, p, q, s, t, k, 2) * blue
                        + _entry(coarse, a, b, p, q, s, t, k, 3)
                    )


class AxisIlluminationCorrection(darsia.BaseCorrection):
    r"""Affine residual illumination correction from points along the color axes.

    Setup (`setup`) on a baseline, typically already corrected per channel
    (:class:`~darsia.ColorStatisticsIlluminationCorrection`; alone, the first-order fit
    corrects a strong per-channel light only in part): `PatchwiseColorStatistics`
    with `AxisQuantiles` gives, per region and patch, points along the patch's own
    main color axis (`AxisQuantileColors`: start, middle and end of the segment the
    colors spread along). Per patch, `fit_affine_residual` maps the points of all
    regions in the patch onto their references (`reference_points`, the medians over
    the patches). Patches without points take the map of their neighbours; the log map
    and the offset are interpolated smoothly (as the statistics).

    Correction (`correct_array`): per pixel :math:`c \mapsto M c + b`, with :math:`M`
    and :math:`b` upsampled bilinearly from a raster of about `coarse_width` columns,
    evaluated once.

    Notes
    -----
    **Model.** After the per-channel gain, the light left is an affine map per patch,
    :math:`c \mapsto M(p)\, c + b(p)`: a mixing of the channels (e.g. a spectrum of
    the light that changes over the rig, seen through overlapping camera bands) and
    an offset (e.g. stray light). It turns and stretches the 3-D color distribution
    of every region in the patch in the same way.

    **Data: segment points.** The colors of a region in a patch spread mostly along
    one line, :math:`c = m + t a` (grains darker and brighter than the typical color).
    An affine map keeps the line and the order of the positions on it, so the points
    :math:`x_\alpha = m + s_\alpha a` at fixed levels :math:`\alpha` of the positions
    follow the map exactly, :math:`x_\alpha \mapsto M x_\alpha + b`
    (`AxisQuantiles`). Matching them across patches matches the 3-D histograms of the
    regions, as far as these are line-shaped, as channel quantiles do per channel.

    **Fit.** Per patch, the points :math:`x_k(p)` of all regions and levels are fitted
    to their references :math:`X_k` (`fit_affine_residual`): weighted least squares
    (pixels of the region in the patch), damped by a ridge penalty on the linear part.
    One region gives points on one line: the map is then fixed only along it, and the
    damping keeps the directions across it unchanged, so the map turns and stretches
    the axis and keeps the rest. Several regions with different axes fix more of the
    map.

    **Exp-log form.** The fitted linear part is used as the log of the map,
    :math:`M(p) = \exp(\Lambda(p))` (matrix exponential), to first order the fitted
    :math:`I + \Lambda`. :math:`\Lambda` (not :math:`M`) is interpolated between the
    patch centres, so :math:`\det M = e^{\operatorname{tr} \Lambda} > 0` everywhere:
    the map is invertible on the whole image. A diagonal :math:`\Lambda` is a
    per-channel gain, an antisymmetric one a rotation, a symmetric one a stretch. Not
    guaranteed: per-channel monotonicity (a negative off-diagonal entry makes more red
    give less green) and positive colors.

    **Gauge.** The references are the medians over the patches, so the typical map is
    the identity and the colors of the regions stay as the per-channel correction left
    them.

    **Limitations.** The references are the medians of each region over its own
    patches, not fitted jointly with the maps (as the colors in `fit_light`): light
    that correlates with where a region lies (e.g. a layer only on the left) goes into
    its reference and is not corrected. On a known smooth field (rotation and offset)
    about a third is recovered; a joint fit recovers more but has a degenerate
    solution (all references collapse to one point), so it needs a gauge first.
    Segment points follow an affine map only approximately for
    clouds of some width, and the points at the ends of short segments are noisy. The
    map is fitted on the colors of the baseline; colors far from them (e.g. a tracer
    hue) are extrapolated. A trend of the color axis within a material (e.g.
    sedimentation) is read as light. The tracer signal relative to each pixel's
    baseline color is affected only to second order (offsets cancel; a rotation by a
    few degrees changes the length of a color difference by well under 1 %), as long
    as the map is smooth: the baseline colors of a patch span a narrow range, much
    shorter than a tracer's color change, so noise of the map from patch to patch
    shows as ripples in the tracer colors (pt rig: axis patches as fine as those of
    the per-channel correction; four times coarser per direction cut them to a third).
    Keep the patches coarse and the damping at 1 or above.

    """

    def __init__(self) -> None:
        self.rows: np.ndarray | None = None
        """Rows of the patch centres (pixels)."""
        self.cols: np.ndarray | None = None
        """Columns of the patch centres (pixels)."""
        self.grid: np.ndarray | None = None
        """Log map (9: row-major 3 x 3) and offset (3) at the patch centres (12, R, C)."""
        self.shape: tuple[int, int] | None = None
        """Shape (rows, cols) of the images the correction was set up for."""
        self.coarse_width: int = COARSE_WIDTH
        """Approximate width of the raster the map is evaluated on (see `coarse`)."""
        self._fields: list[_SmoothField] | None = None
        self._coarse: np.ndarray | None = None

    def setup(
        self,
        baseline: darsia.Image,
        regions: darsia.Image,
        statistics: PatchwiseColorStatistics,
        ids: list[int] | None = None,
        references: Sequence[ReferenceColors] = (AxisQuantileColors(),),
        damping: float = DAMPING,
        coarse_width: int = COARSE_WIDTH,
        mask: darsia.Image | None = None,
    ) -> AxisIlluminationCorrection:
        """Fit the affine map per patch on a baseline.

        Parameters
        ----------
        baseline : darsia.Image
            Color image, typically after the per-channel illumination correction.
        regions : darsia.Image
            Regions (labels, facies or one global region) on the grid of the baseline.
        statistics : PatchwiseColorStatistics
            Statistics to fit, with `AxisQuantiles` for `AxisQuantileColors`; fitted
            here.
        ids : list[int], optional
            Regions to fit the map on (default: all). The map applies to the whole
            image.
        references : Sequence[ReferenceColors]
            Reference points of each region (default: all levels of `AxisQuantiles`).
        damping : float
            Damping of the linear part, relative to the spread of a patch's points
            (`fit_affine_residual`).
        coarse_width : int
            Approximate width of the raster the map is evaluated on.
        mask : darsia.Image, optional
            Boolean, on the grid of the baseline: the pixels to fit on (default: all).

        Returns
        -------
        AxisIlluminationCorrection
            Self.

        """
        if not coarse_width > 0:
            raise ValueError(f"coarse_width must be positive, got {coarse_width}.")
        with darsia.timed("axis illumination: colour statistics fit"):
            statistics.fit(baseline, regions, mask=mask)
        with darsia.timed("axis illumination: map per patch"):
            points, weights = [], []
            for k in statistics.grids:
                if ids and k not in ids:
                    continue
                counts = statistics.counts[k]
                own = np.where(counts >= statistics.min_pixels, counts, 0.0)
                if own.sum() <= 0:
                    logger.info(
                        f"Axis illumination: region {k} has no patch of its own."
                    )
                    continue
                for reference in references:
                    for name, colors in reference(statistics, k).items():
                        points.append(colors)
                        weights.append(own * reference.weight(name))
            if not points:
                raise ValueError(
                    "No (chosen) region has a patch with enough pixels (min_pixels) for "
                    "an axis illumination correction."
                )
            points, weights = np.array(points), np.array(weights)
            log_map, offset = fit_affine_residual(
                points, reference_points(points, weights), weights, damping
            )
            grid = np.concatenate([log_map.reshape(9, *offset.shape[1:]), offset])
            covered = weights.sum(axis=0) > 0
            if not covered.all():
                grid = _smooth_grid(grid, covered.astype(float), 0.0)
        self.grid = grid
        self.rows = np.asarray(statistics.rows, dtype=float)
        self.cols = np.asarray(statistics.cols, dtype=float)
        self.shape = tuple(int(n) for n in baseline.img.shape[:2])
        self.coarse_width = int(coarse_width)
        self._fields = None
        self._coarse = None
        norms = np.linalg.norm(grid[:9], axis=0)
        logger.info(
            f"Axis illumination: map fitted ({len(points)} reference points); "
            f"|Lambda| median {np.median(norms):.4f}, max {np.max(norms):.4f}."
        )
        return self

    @property
    def fields(self) -> list[_SmoothField]:
        """Interpolated log map (9) and offset (3)."""
        if self._fields is None:
            if self.grid is None:
                raise ValueError("The axis illumination correction is not set up.")
            self._fields = [_SmoothField(self.rows, self.cols, g) for g in self.grid]
        return self._fields

    def affine(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Map ``[M | b]`` on the grid `rows` x `cols` (increasing pixels), (R, C, 3, 4)."""
        values = np.stack([field(rows, cols) for field in self.fields], axis=-1)
        linear = scipy.linalg.expm(values[..., :9].reshape(*values.shape[:2], 3, 3))
        return np.concatenate([linear, values[..., 9:, None]], axis=-1)

    @property
    def coarse(self) -> np.ndarray:
        """Map ``[M | b]`` on a raster of about `coarse_width` columns, (Hc, Wc, 3, 4).

        float32; the raster cells are centred as in `cv2.resize` (see
        :attr:`~darsia.ColorStatisticsIlluminationCorrection.coarse`).
        """
        if self._coarse is None:
            height, width = self.shape
            step = max(1, width // self.coarse_width)
            size = (max(1, round(height / step)), max(1, round(width / step)))
            rows, cols = (
                (np.arange(n) + 0.5) * (full / n) - 0.5
                for n, full in zip(size, self.shape)
            )
            self._coarse = self.affine(rows, cols).astype(np.float32)
        return self._coarse

    def correct_array(self, img: np.ndarray, block_pixels: int = 500_000) -> np.ndarray:
        """Map an image per pixel by ``M c + b``.

        The map is upsampled bilinearly from `coarse`: in one compiled pass, or without
        numba in blocks of rows.

        Parameters
        ----------
        img : np.ndarray
            Color image (H, W, 3) on the grid of the setup; integers are converted to
            float32 in [0, 1]. Floats are corrected in place.
        block_pixels : int
            Pixels per block of rows without numba (bounds the memory).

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
                "the axis illumination correction."
            )
        if not np.issubdtype(img.dtype, np.floating):
            img = skimage.img_as_float32(img)
        coarse = self.coarse.astype(img.dtype)
        height, width = self.shape
        r0, r1, rw = _linear_weights(height, coarse.shape[0])
        c0, c1, cw = _linear_weights(width, coarse.shape[1])
        if NUMBA_AVAILABLE and img.flags.c_contiguous:
            _affine_bilinear(img, coarse, r0, r1, rw, c0, c1, cw)
            return img
        cw = cw[None, :, None, None]
        block = max(1, block_pixels // width)
        for start in range(0, height, block):
            stop = min(start + block, height)
            s = rw[start:stop, None, None, None]
            rows = (1 - s) * coarse[r0[start:stop]] + s * coarse[r1[start:stop]]
            affine = (1 - cw) * rows[:, c0] + cw * rows[:, c1]
            pixels = img[start:stop]
            img[start:stop] = (
                np.einsum("hwkl,hwl->hwk", affine[..., :3], pixels) + affine[..., 3]
            )
        return img

    def save(self, path: Path) -> None:
        """Save the map grid (a few kB) to a npz file.

        Parameters
        ----------
        path : Path
            Path to the file.

        """
        if self.grid is None:
            raise ValueError("The axis illumination correction is not set up.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            class_name=type(self).__name__,
            rows=self.rows,
            cols=self.cols,
            grid=self.grid,
            shape=np.array(self.shape),
            coarse_width=np.array(self.coarse_width),
        )
        logger.info(f"Axis illumination correction saved to {path}.")

    def load(self, path: Path) -> None:
        """Load the map grid from a npz file.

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
        self.coarse_width = int(data["coarse_width"])
        self._fields = None
        self._coarse = None
