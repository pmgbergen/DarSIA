"""Colour statistics per patch and label, interpolated smoothly over the image."""

from __future__ import annotations

import logging
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import scipy.interpolate
import scipy.ndimage
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

import darsia
from darsia.utils.augmented_plotting import plot_patch_maps

from .base import PAIRS, ColorStatistics
from .scalar import ScalarColorStatistics

logger = logging.getLogger(__name__)

SeedLike = int | np.integer | Sequence[int] | np.random.SeedSequence
"""Seed types of SPEC 7."""
RNGLike = np.random.Generator | np.random.BitGenerator
"""Generator types of SPEC 7."""
MIN_COVER = 0.02
"""Default share of a patch a label must cover for its own fit (about 1750 pixels for
20 x 20 patches on a 35-Mpx photo)."""

_PASS_1, _PASS_2, _POOLED = 1, 2, 3
"""Stages of the random samples of a fit (part of their spawn keys)."""


class _SmoothField:
    """Cubic spline through values at patch centres; linear beyond the outer centres.

    Beyond the outer centres (half a patch at each image border) the field continues
    with the slope at the outer centre, so trends towards the borders (e.g. vignetting)
    are followed.
    """

    def __init__(self, rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> None:
        self.rows = rows
        self.cols = cols
        self.values = values
        self.spline = None
        self.spline_1d = None
        if len(rows) > 1 and len(cols) > 1:
            self.spline = scipy.interpolate.RectBivariateSpline(
                rows, cols, values, kx=min(3, len(rows) - 1), ky=min(3, len(cols) - 1)
            )
        elif len(rows) > 1:
            self.spline_1d = scipy.interpolate.make_interp_spline(
                rows, values[:, 0], k=min(3, len(rows) - 1)
            )
        elif len(cols) > 1:
            self.spline_1d = scipy.interpolate.make_interp_spline(
                cols, values[0], k=min(3, len(cols) - 1)
            )

    def _row_slope(self, i: int, cols: np.ndarray) -> np.ndarray:
        """Slope along the rows at the outer row centre `i` (0 or -1), shape (1, C).

        A linear spline (2 rows of patches) has no derivative in scipy; its slope is
        the one of the outer segment.
        """
        if len(self.rows) > 2:
            return self.spline([self.rows[i]], cols, dx=1)
        lower = self.spline([self.rows[0]], cols)
        upper = self.spline([self.rows[1]], cols)
        return (upper - lower) / (self.rows[1] - self.rows[0])

    def _col_slope(self, rows: np.ndarray, j: int) -> np.ndarray:
        """Slope along the columns at the outer column centre `j`, shape (R, 1)."""
        if len(self.cols) > 2:
            return self.spline(rows, [self.cols[j]], dy=1)
        left = self.spline(rows, [self.cols[0]])
        right = self.spline(rows, [self.cols[1]])
        return (right - left) / (self.cols[1] - self.cols[0])

    def __call__(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Values on the grid `rows` x `cols` (increasing pixel indices)."""
        r = np.clip(rows, self.rows[0], self.rows[-1])
        c = np.clip(cols, self.cols[0], self.cols[-1])
        dr = (rows - r)[:, None]
        dc = (cols - c)[None, :]
        if self.spline is not None:
            values = self.spline(r, c)
            # Slopes only at the outer centres (one row or column each).
            for i, edge in ((0, self.rows[0]), (-1, self.rows[-1])):
                beyond = (r == edge) & (rows != edge)
                if beyond.any():
                    values[beyond] += dr[beyond] * self._row_slope(i, c)
            for j, edge in ((0, self.cols[0]), (-1, self.cols[-1])):
                beyond = (c == edge) & (cols != edge)
                if beyond.any():
                    values[:, beyond] += dc[:, beyond] * self._col_slope(r, j)
            return values
        if self.spline_1d is None:
            return np.full((len(r), len(c)), self.values[0, 0])
        if len(self.rows) > 1:
            line = self.spline_1d(r) + dr[:, 0] * self.spline_1d(r, nu=1)
            return np.repeat(line[:, None], len(c), axis=1)
        line = self.spline_1d(c) + dc[0] * self.spline_1d(c, nu=1)
        return np.repeat(line[None, :], len(r), axis=0)


def _smooth_grid(values: np.ndarray, weights: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised Gaussian smoothing of a parameter grid; fills cells without weight.

    Parameters
    ----------
    values : np.ndarray
        Parameters (P, R, C); cells with weight 0 are ignored.
    weights : np.ndarray
        Weights (R, C), e.g. pixel counts.
    sigma : float
        Standard deviation in cells; 0 keeps the values and only fills the gaps.

    Returns
    -------
    np.ndarray
        Smoothed parameters (P, R, C).

    """
    values = np.where(weights > 0, values, 0.0)
    result = np.where(weights > 0, values, np.nan)
    missing = weights <= 0
    s = sigma
    while True:
        if s > 0 and (s == sigma or missing.any()):
            den = scipy.ndimage.gaussian_filter(weights, s, mode="nearest")
            num = scipy.ndimage.gaussian_filter(
                values * weights, (0, s, s), mode="nearest"
            )
            valid = den > 1e-12 * weights.max()
            update = valid if s == sigma else (missing & valid)
            result[:, update] = num[:, update] / den[update]
            missing &= ~valid
        if not missing.any():
            return result
        s = max(2 * s, 1.0)


class PatchwiseColorStatistics:
    r"""A colour statistic per patch and label, as smooth fields over the image.

    The light varies over an image, so the colours of a facies vary in space; the
    statistic is fitted per patch and interpolated, and every pixel is scored with the
    parameters of its label at its location.

    Notes
    -----
    **Fit.** A group is label :math:`k` in patch :math:`p`, with :math:`n_k(p)`
    pixels (`counts`). The shared parameters of a label, if the statistic has any,
    come from random samples of its patches (`sample_size`); a patch with
    :math:`n_k(p) \ge n_{\min}` gets its own fit :math:`\theta_k(p)`, on at most
    `group_size` random pixels. The threshold :math:`n_{\min}` (`min_pixels`) is
    `min_cover` times the mean patch area, so it keeps its meaning for any image size
    and number of patches.

    **Random samples** (`rng`). Each sample draws from its own generator, seeded from
    the entropy of the fit and the stage, label and patch
    (:class:`numpy.random.SeedSequence` with a spawn key). A group's result thus
    depends only on its own pixels, not on other labels or on the order of the fit,
    and `patch_figure` shows exactly the pixels of the fit.

    **Smoothing and filling** (`grids`). With a Gaussian :math:`G_\sigma` on the patch
    grid (:math:`\sigma` = `smoothing`) and weights :math:`n_k` on the own patches,

    .. math::

        \tilde\theta_k(p) = \frac{\sum_q G_\sigma(p - q)\, n_k(q)\, \theta_k(q)}
        {\sum_q G_\sigma(p - q)\, n_k(q)} .

    :math:`\sigma = 0` keeps the own values; patches without an own fit are filled by
    the same formula with :math:`\sigma` doubled until all are filled.

    **Interpolation** (`fields`). Per parameter, a cubic spline through the patch
    centres, continued linearly beyond the outer centres, so trends towards the image
    border (e.g. vignetting) are followed.
    """

    def __init__(
        self,
        model: ColorStatistics,
        patches: tuple[int, int] = (20, 20),
        min_cover: float = MIN_COVER,
        smoothing: float = 0.0,
        sample_size: int = 200_000,
        group_size: int = 100_000,
        *,
        rng: RNGLike | SeedLike | None = 0,
    ) -> None:
        """
        Parameters
        ----------
        model : ColorStatistics
            Statistic fitted per patch and label.
        patches : tuple[int, int]
            Number of patches (rows, cols).
        min_cover : float
            Share of a patch, in (0, 1], a label must cover for its own fit (see
            `min_pixels`).
        smoothing : float
            Gaussian standard deviation on the patch grid, in patches.
        sample_size : int
            Pixels per label for the shared parameters.
        group_size : int
            Maximum pixels per patch and label for a fit (random sample).
        rng : RNGLike | SeedLike | None
            Random number generator or seed (SPEC 7), passed to
            :func:`numpy.random.default_rng` at each `fit` to draw the entropy of the
            fit. With ``None`` it comes from the operating system; with a
            :class:`numpy.random.Generator` each `fit` draws anew. The default ``0``
            (unlike the SPEC default ``None``) makes fits reproducible.

        """
        if not 0 < min_cover <= 1:
            raise ValueError(f"min_cover must be in (0, 1], got {min_cover}.")
        self.model = model
        """Statistic fitted per patch and label."""
        self.patches = (int(patches[0]), int(patches[1]))
        self.min_cover = float(min_cover)
        """Share of a patch a label must cover for its own fit."""
        self.smoothing = float(smoothing)
        self.sample_size = int(sample_size)
        self.group_size = int(group_size)
        self.rng = rng
        """Random number generator or seed of the fits."""
        self._entropy: np.ndarray | None = None
        self.shared: dict[int, np.ndarray] = {}
        """Shared parameters per label."""
        self.grids: dict[int, np.ndarray] = {}
        """Smoothed parameters (P, R, C) per label at the patch centres."""
        self.counts: dict[int, np.ndarray] = {}
        """Pixels (R, C) per label and patch."""
        self.fields: dict[int, list[_SmoothField]] = {}
        """Interpolated parameter fields per label."""
        self.shape: tuple[int, int] | None = None
        """Shape (rows, cols) of the image fitted on."""
        self.rows: np.ndarray | None = None
        """Rows of the patch centres (pixels)."""
        self.cols: np.ndarray | None = None
        """Columns of the patch centres (pixels)."""
        self.row_slices: list[slice] = []
        """Rows of each row of patches."""
        self.col_slices: list[slice] = []
        """Columns of each column of patches."""

    @property
    def min_pixels(self) -> int:
        """Pixels of a label a patch needs for its own fit: `min_cover` times the mean
        patch area of the image fitted on (known after `fit`)."""
        if self.shape is None:
            raise ValueError("min_pixels follows from the image: fit first.")
        area = self.shape[0] * self.shape[1] / (self.patches[0] * self.patches[1])
        return max(1, round(self.min_cover * area))

    @staticmethod
    def _sample(
        img: np.ndarray, mask: np.ndarray, size: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Colours of at most `size` random pixels of `mask` (no copy of the image)."""
        idx = np.flatnonzero(mask)
        if len(idx) > size:
            idx = rng.choice(idx, size, replace=False)
        rows, cols = np.divmod(idx, mask.shape[1])
        return np.asarray(img[rows, cols], dtype=float)

    def fit(
        self,
        image: darsia.Image,
        labels: darsia.Image,
        mask: darsia.Image | None = None,
    ) -> PatchwiseColorStatistics:
        """Fit the statistic per patch and label and build the smooth fields.

        Parameters
        ----------
        image : darsia.Image
            Colour image.
        labels : darsia.Image
            Labels on the grid of the image.
        mask : darsia.Image, optional
            Boolean, on the grid of the image: the pixels to fit on (default: all).
            Pixels outside count for no label (`counts`).

        Returns
        -------
        PatchwiseColorStatistics
            Self.

        """
        for name, other in (("Labels", labels), ("Mask", mask)):
            if other is not None and other.img.shape != image.img.shape[:2]:
                raise ValueError(
                    f"{name} {other.img.shape} and image {image.img.shape[:2]} differ."
                )
        self._entropy = np.random.default_rng(self.rng).integers(2**63, size=2)
        height, width = labels.img.shape
        num_rows, num_cols = self.patches
        rois = darsia.Patches(image, list(self.patches)).rois
        row_centres = np.array(
            [(r.start + min(r.stop, height) - 1) / 2 for r, _ in (x[0] for x in rois)]
        )
        col_centres = np.array(
            [(c.start + min(c.stop, width) - 1) / 2 for _, c in rois[0]]
        )
        self.shape = (height, width)
        self.rows, self.cols = row_centres, col_centres
        self.row_slices = [
            slice(x[0][0].start, min(x[0][0].stop, height)) for x in rois
        ]
        self.col_slices = [slice(c.start, min(c.stop, width)) for _, c in rois[0]]

        # Pass 1: pixel counts, and small samples per label for the shared parameters.
        group_cap = max(1000, self.sample_size // (num_rows * num_cols))
        shared = type(self.model).fit_shared is not ColorStatistics.fit_shared
        samples: dict[int, list[np.ndarray]] = {}

        def inside(i: int, j: int, shape: tuple[int, ...]) -> np.ndarray:
            """Pixels of patch (i, j) to fit on (a view of the mask, or all)."""
            if mask is None:
                return np.ones(shape, dtype=bool)
            return np.asarray(mask.img[rois[i][j]], dtype=bool)

        for i in range(num_rows):
            for j in range(num_cols):
                lab = labels.img[rois[i][j]]
                img = image.img[rois[i][j]]
                use = inside(i, j, lab.shape)
                values, counts = np.unique(lab[use], return_counts=True)
                for k, n in zip(values.tolist(), counts.tolist()):
                    if k < 0:
                        raise ValueError(f"Labels must be non-negative, got {k}.")
                    self.counts.setdefault(k, np.zeros((num_rows, num_cols)))[i, j] = n
                    if shared and n >= self.min_pixels:
                        rng = self._rng(_PASS_1, k, i, j)
                        samples.setdefault(k, []).append(
                            self._sample(img, (lab == k) & use, group_cap, rng)
                        )
        pooled = {}
        for k in self.counts:
            if self.counts[k].max() < self.min_pixels:
                # No patch with enough pixels: one group of all patches.
                pooled[k] = self._pooled(image, labels, mask, k)
            if shared:
                self.shared[k] = self.model.fit_shared(samples.get(k, [pooled.get(k)]))
            else:
                self.shared[k] = self.model.fit_shared([])
        del samples

        # Pass 2: parameters per patch and label.
        num_params = self.model.num_parameters
        raw = {k: np.zeros((num_params, num_rows, num_cols)) for k in self.counts}
        weights = {k: np.zeros((num_rows, num_cols)) for k in self.counts}
        for i in range(num_rows):
            for j in range(num_cols):
                lab = labels.img[rois[i][j]]
                img = image.img[rois[i][j]]
                use = inside(i, j, lab.shape)
                for k in self.counts:
                    n = self.counts[k][i, j]
                    if n < self.min_pixels:
                        continue
                    rng = self._rng(_PASS_2, k, i, j)
                    colors = self._sample(img, (lab == k) & use, self.group_size, rng)
                    raw[k][:, i, j] = self.model.fit(colors, self.shared[k])
                    weights[k][i, j] = n

        # Smooth fields.
        for k in self.counts:
            if k in pooled:
                params = self.model.fit(pooled[k], self.shared[k])
                self.grids[k] = np.broadcast_to(
                    params[:, None, None], raw[k].shape
                ).copy()
            else:
                self.grids[k] = _smooth_grid(raw[k], weights[k], self.smoothing)
            self.fields[k] = [
                _SmoothField(row_centres, col_centres, grid) for grid in self.grids[k]
            ]
        return self

    def _pooled(
        self,
        image: darsia.Image,
        labels: darsia.Image,
        mask: darsia.Image | None,
        label: int,
    ) -> np.ndarray:
        """Sample of all pixels of a label (inside the mask)."""
        select = labels.img == label
        if mask is not None:
            select &= np.asarray(mask.img, dtype=bool)
        rng = self._rng(_POOLED, label)
        return self._sample(image.img, select, self.sample_size, rng)

    def _rng(
        self, stage: int, label: int, i: int = 0, j: int = 0
    ) -> np.random.Generator:
        """Generator of one random sample: the entropy of the fit, spawned per group."""
        seed = np.random.SeedSequence(self._entropy, spawn_key=(stage, label, i, j))
        return np.random.default_rng(seed)

    def evaluate(
        self, image: darsia.Image, labels: darsia.Image, block_pixels: int = 500_000
    ) -> darsia.Image:
        """Score every pixel with the parameters of its label at its location.

        Parameters
        ----------
        image : darsia.Image
            Colour image (on the grid of the fit).
        labels : darsia.Image
            Labels.
        block_pixels : int
            Pixels per block of rows (bounds the memory).

        Returns
        -------
        darsia.Image
            Values in [0, 1] (float32); 0 for labels without a fit.

        Raises
        ------
        TypeError
            If the statistic has no score (not a `ScalarColorStatistics`).

        """
        if not isinstance(self.model, ScalarColorStatistics):
            raise TypeError(
                f"{type(self.model).__name__} has no score; evaluate needs a "
                "ScalarColorStatistics."
            )
        result = darsia.zeros_like(image, mode="voxels", dtype=np.float32)
        height, width = labels.img.shape
        block = max(1, block_pixels // width)
        for r0 in range(0, height, block):
            r1 = min(r0 + block, height)
            rows = np.arange(r0, r1)
            lab = labels.img[r0:r1]
            img = image.img[r0:r1]
            out = result.img[r0:r1]
            for k in np.unique(lab).tolist():
                if k not in self.fields:
                    continue
                mask = lab == k
                used = np.flatnonzero(mask.any(axis=0))
                c0, c1 = used[0], used[-1] + 1
                sub = mask[:, c0:c1]
                cols = np.arange(c0, c1)
                params = np.empty((len(self.fields[k]), int(sub.sum())))
                for p, field in enumerate(self.fields[k]):
                    params[p] = field(rows, cols)[sub]
                colors = np.asarray(img[:, c0:c1][sub], dtype=float)
                out[:, c0:c1][sub] = self.model.evaluate(
                    colors, params.T, self.shared[k]
                )
        return result

    def __call__(self, image: darsia.Image, labels: darsia.Image) -> darsia.Image:
        """Fit and evaluate on the same image."""
        return self.fit(image, labels).evaluate(image, labels)

    def parameter_figure(
        self,
        label: int,
        names: list[str] | None = None,
        filled: bool = False,
        ncols: int = 2,
        gain: float = 1.0,
    ) -> Figure:
        """Maps of the parameters of one label per patch (`darsia.plot_patch_maps`).

        Each map shows one parameter at patch resolution, each patch drawn over its
        pixels: the values the fields interpolate (`grids`). With ``smoothing > 0``
        these are the smoothed values.

        Parameters
        ----------
        label : int
            Label.
        names : list[str], optional
            Parameters to show, from `parameter_names` of the statistic,
            ``"pixels"`` for the pixel counts of the label per patch, and
            ``"<field>_rgb"`` for a color field of its `layout` in true colors,
            e.g. ``"median_rgb"`` or ``"q10_rgb"`` (default: all parameters and the
            pixel counts).
        filled : bool
            Whether to show the values filled into patches without an own fit (fewer
            than `min_pixels` pixels of the label); light grey otherwise.
        ncols : int
            Maps per row of the figure.
        gain : float
            Factor on the colors of the ``"<field>_rgb"`` maps, for dark images
            (display only).

        Returns
        -------
        Figure
            The figure (not shown, not closed).

        """
        if label not in self.grids:
            raise ValueError(
                f"Label {label} is not fitted; fitted: {sorted(self.grids)}."
            )
        layout = self.model.layout
        known = layout.names
        rgb = {f"{field}_rgb": field for field in layout.colors}
        extra = ["pixels", *rgb]
        names = [*known, "pixels"] if names is None else list(names)
        unknown = [n for n in names if n not in [*known, *extra]]
        if unknown:
            raise ValueError(
                f"Unknown parameters {unknown}; known: {[*known, *extra]}."
            )
        counts = self.counts[label]
        show = filled | (counts >= self.min_pixels)
        grids = np.where(show, self.grids[label], np.nan)
        maps = []
        for n in names:
            if n == "pixels":
                maps.append(counts)
            elif n in rgb:
                colors = layout.get(grids, rgb[n])
                maps.append(gain * np.moveaxis(colors, 0, -1))
            else:
                maps.append(grids[known.index(n)])
        titles = [f"{n} (x {gain:g})" if n in rgb and gain != 1.0 else n for n in names]
        blank = "filled" if filled else "grey: no own fit"
        return plot_patch_maps(
            maps,
            titles,
            self.rows,
            self.cols,
            self.shape,
            suptitle=f"{type(self.model).__name__}, label {label} ({blank})",
            ncols=ncols,
        )

    def patch_figure(
        self,
        image: darsia.Image,
        labels: darsia.Image,
        label: int,
        patch: tuple[int, int],
        bins: int = 64,
        mask: darsia.Image | None = None,
    ) -> Figure:
        """Colours of one label in one patch, with the fitted model drawn over them.

        Top row: 2-D histograms (log density) of the colour planes r-g, r-b and g-b
        (`PAIRS`), at equal scale, so that distances are true. Bottom row: histograms of
        the channels. Drawn over them: the median colour (if the statistic is a
        `ScalarColorStatistics`) and the model of the statistic
        (`ColorStatistics.plot_overlay`), both with the parameters of the patch, the
        values the fields interpolate at its centre (`grids`).

        Only the patch is read from the image. Its colors are the pixels of the fit
        (the same random sample of at most `group_size` pixels), given the image,
        labels and mask of the fit.

        Parameters
        ----------
        image : darsia.Image
            Colour image (on the grid of the fit).
        labels : darsia.Image
            Labels.
        label : int
            Label.
        patch : tuple[int, int]
            Patch (row, column) in the grid of patches.
        bins : int
            Bins per channel of the histograms.
        mask : darsia.Image, optional
            The mask of the fit (default: all pixels).

        Returns
        -------
        Figure
            The figure (not shown, not closed).

        """
        if label not in self.grids:
            raise ValueError(
                f"Label {label} is not fitted; fitted: {sorted(self.grids)}."
            )
        i, j = patch
        if not (0 <= i < self.patches[0] and 0 <= j < self.patches[1]):
            raise ValueError(f"Patch {patch} is not in the grid {self.patches}.")
        rows, cols = self.row_slices[i], self.col_slices[j]
        select = labels.img[rows, cols] == label
        if mask is not None:
            select &= np.asarray(mask.img[rows, cols], dtype=bool)
        if not select.any():
            raise ValueError(f"No pixels of label {label} in patch {patch}.")
        rng = self._rng(_PASS_2, label, i, j)
        colors = self._sample(image.img[rows, cols], select, self.group_size, rng)
        params = self.grids[label][:, i, j]

        fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), layout="constrained")
        pairs, marginals = list(axes[0]), list(axes[1])
        for ax, (a, b) in zip(pairs, PAIRS):
            ax.hist2d(
                colors[:, a], colors[:, b], bins=bins, norm=LogNorm(), cmap="Greys"
            )
            ax.set_xlabel("rgb"[a])
            ax.set_ylabel("rgb"[b])
        for c, ax in enumerate(marginals):
            ax.hist(colors[:, c], bins=bins, color="0.6")
            ax.set_xlabel("rgb"[c])
            ax.set_ylabel("pixels")
        try:
            median = self.model.median(params)
        except ValueError:  # no median stored, e.g. ChannelQuantiles without level 50
            median = None
        if median is not None:
            for n, (ax, (a, b)) in enumerate(zip(pairs, PAIRS)):
                ax.plot(
                    median[a],
                    median[b],
                    "P",
                    color="k",
                    mec="w",
                    ms=9,
                    label="median" if n == 0 else None,
                )
            for c, ax in enumerate(marginals):
                ax.axvline(median[c], color="k", lw=1.2)
        self.model.plot_overlay(pairs, marginals, params, self.shared[label])
        for ax in pairs:
            ax.set_aspect("equal", adjustable="datalim")
        if pairs[0].get_legend_handles_labels()[0]:
            pairs[0].legend(fontsize=7)
        fit = "own fit" if self.counts[label][i, j] >= self.min_pixels else "filled"
        fig.suptitle(
            f"{type(self.model).__name__}, label {label}, patch {tuple(patch)}: "
            f"{int(select.sum())} pixels ({fit})"
        )
        return fig

    def summary(self) -> dict[int, dict]:
        """Per label: shared parameters, patches with an own fit, parameter ranges."""
        names = self.model.parameter_names
        return {
            k: {
                "shared": np.round(self.shared[k], 4).tolist(),
                "patches": int((self.counts[k] >= self.min_pixels).sum()),
                "ranges": {
                    name: [
                        round(float(np.min(grid)), 4),
                        round(float(np.max(grid)), 4),
                    ]
                    for name, grid in zip(names, self.grids[k])
                },
            }
            for k in self.grids
        }
