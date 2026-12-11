"""Colour statistics per patch and label, interpolated smoothly over the image.

Illumination varies over an image, so the colour statistics of a facies vary in space.
Assuming the same facies has the same colour distribution up to illumination, the
statistics are fitted per patch and label and interpolated into smooth fields; every
pixel is then scored with the statistics at its location. The steps are written out in
the Notes of `PatchedColorStatistics`.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import scipy.interpolate
import scipy.ndimage
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

import darsia
from darsia.utils.augmented_plotting import plot_patch_maps

from .base import PAIRS, ColorStatistics

logger = logging.getLogger(__name__)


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


class PatchedColorStatistics:
    r"""A colour statistic per patch and label, as smooth fields over the image.

    Fit: per label, the shared parameters from a sample of all patches; per patch and
    label with at least `min_pixels` pixels, the parameters of the statistic. The
    parameters at the patch centres are smoothed (normalised Gaussian, weights = pixel
    counts; fills patches without enough pixels) and interpolated by cubic splines.
    Evaluation: every pixel is scored with the parameters of its label at its location.

    Notes
    -----
    **Groups.** The image is divided into :math:`R \times C` patches :math:`p`
    (`patches`, :class:`darsia.Patches`) with centres :math:`(y_p, x_p)` in pixels. A
    group is the set of pixels of label :math:`k` in patch :math:`p`, with
    :math:`n_k(p)` pixels (`counts`). The patch must be small enough that the light is
    about constant across it and large enough for stable percentiles.

    **Shared parameters** (per label). From every patch with
    :math:`n_k(p) \ge n_{\min}` (`min_pixels`), a random sample of at most
    :math:`\max(1000, N_s / (R C))` pixels (:math:`N_s` = `sample_size`);
    :math:`\eta_k` = `fit_shared` of these samples (`shared`). A label without such a
    patch uses one sample of at most :math:`N_s` of all its pixels.

    **Group parameters.** For every patch with :math:`n_k(p) \ge n_{\min}`,
    :math:`\theta_k(p)` = `fit` on a random sample of at most `group_size` of its
    pixels (for normally distributed colours, the median of :math:`10^5`
    pixels has a standard error of about :math:`0.4\,\%` of their standard
    deviation). Patches below :math:`n_{\min}` get no own fit. A
    label without any own patch gets one fit of the pooled sample, constant in space.
    The random samples are reproducible (`seed`).

    **Smoothing and filling** (`grids`). With weights :math:`n_k(p)` on the own
    patches (0 elsewhere) and a Gaussian :math:`G_\sigma` on the patch grid
    (:math:`\sigma` = `smoothing`, in patches),

    .. math::

        \tilde\theta_k(p) = \frac{\sum_q G_\sigma(p - q)\, n_k(q)\, \theta_k(q)}
        {\sum_q G_\sigma(p - q)\, n_k(q)} .

    :math:`\sigma = 0` keeps the own values. Patches without an own fit are filled by
    the same formula with :math:`\sigma` doubled (starting at 1) until all are filled.
    Smoothing flattens trends towards the borders, hence the default 0.

    **Interpolation** (`fields`). Each parameter is interpolated separately: a cubic
    spline through the values at the patch centres (degree lower for fewer than 4
    patches along an axis), continued linearly beyond the outer centres with the slope
    there, so trends towards the image border (e.g. vignetting) are followed. A
    percentile interpolated this way is not the percentile of an interpolated
    distribution; for parameters varying smoothly over the patches the difference is
    small.

    **Evaluation.** A pixel at :math:`x` with label :math:`k` and colour :math:`c`
    gets :math:`s(c; \theta_k(x), \eta_k)`, and 0 for labels without a fit. The image
    is processed in blocks of rows (`block_pixels`) to bound the memory.

    **Equivariance.** Under a light that varies smoothly over the image, every patch
    carries its local light, so the fields follow it. The per-channel medians follow
    a coloured light exactly; the arm and norm distances only a grey one (see
    :class:`ColorStatistics`).
    """

    def __init__(
        self,
        statistics: ColorStatistics,
        patches: tuple[int, int] = (20, 20),
        min_pixels: int = 2000,
        smoothing: float = 0.0,
        sample_size: int = 200_000,
        group_size: int = 100_000,
        seed: int = 0,
    ) -> None:
        """
        Parameters
        ----------
        statistics : ColorStatistics
            Statistic fitted per patch and label.
        patches : tuple[int, int]
            Number of patches (rows, cols).
        min_pixels : int
            Pixels of a label a patch needs for its own fit.
        smoothing : float
            Gaussian standard deviation on the patch grid, in patches.
        sample_size : int
            Pixels per label for the shared parameters.
        group_size : int
            Maximum pixels per patch and label for a fit (random sample).
        seed : int
            Seed of the random samples.

        """
        self.statistics = statistics
        self.patches = (int(patches[0]), int(patches[1]))
        self.min_pixels = int(min_pixels)
        self.smoothing = float(smoothing)
        self.sample_size = int(sample_size)
        self.group_size = int(group_size)
        self.seed = seed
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

    def fit(self, image: darsia.Image, labels: darsia.Image) -> PatchedColorStatistics:
        """Fit the statistic per patch and label and build the smooth fields.

        Parameters
        ----------
        image : darsia.Image
            Colour image.
        labels : darsia.Image
            Labels on the grid of the image.

        Returns
        -------
        PatchedColorStatistics
            Self.

        """
        if labels.img.shape != image.img.shape[:2]:
            raise ValueError(
                f"Labels {labels.img.shape} and image {image.img.shape[:2]} differ."
            )
        rng = np.random.default_rng(self.seed)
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

        # Pass 1: pixel counts and small samples per label for the shared parameters.
        group_cap = max(1000, self.sample_size // (num_rows * num_cols))
        samples: dict[int, list[np.ndarray]] = {}
        for i in range(num_rows):
            for j in range(num_cols):
                lab = labels.img[rois[i][j]]
                img = image.img[rois[i][j]]
                values, counts = np.unique(lab, return_counts=True)
                for k, n in zip(values.tolist(), counts.tolist()):
                    self.counts.setdefault(k, np.zeros((num_rows, num_cols)))[i, j] = n
                    if n >= self.min_pixels:
                        samples.setdefault(k, []).append(
                            self._sample(img, lab == k, group_cap, rng)
                        )
        for k in self.counts:
            if k not in samples:
                # No patch with enough pixels: one group of all patches.
                samples[k] = [self._pooled(image, labels, k, rng)]
            self.shared[k] = self.statistics.fit_shared(samples[k])

        # Pass 2: parameters per patch and label.
        num_params = self.statistics.num_parameters
        raw = {k: np.zeros((num_params, num_rows, num_cols)) for k in self.counts}
        weights = {k: np.zeros((num_rows, num_cols)) for k in self.counts}
        for i in range(num_rows):
            for j in range(num_cols):
                lab = labels.img[rois[i][j]]
                img = image.img[rois[i][j]]
                for k in self.counts:
                    n = self.counts[k][i, j]
                    if n < self.min_pixels:
                        continue
                    colors = self._sample(img, lab == k, self.group_size, rng)
                    raw[k][:, i, j] = self.statistics.fit(colors, self.shared[k])
                    weights[k][i, j] = n

        # Smooth fields.
        for k in self.counts:
            if weights[k].max() <= 0:
                colors = np.concatenate(samples[k])
                params = self.statistics.fit(colors, self.shared[k])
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
        label: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample of all pixels of a label."""
        return self._sample(image.img, labels.img == label, self.sample_size, rng)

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

        """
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
                out[:, c0:c1][sub] = self.statistics.evaluate(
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
            ``"median_rgb"`` for the median colour in true colours, if the statistic
            has ``median_r``, ``median_g`` and ``median_b`` (default: all
            parameters and the pixel counts).
        filled : bool
            Whether to show the values filled into patches without an own fit (fewer
            than `min_pixels` pixels of the label); light grey otherwise.
        ncols : int
            Maps per row of the figure.
        gain : float
            Factor on the colours of ``"median_rgb"``, for dark images (display only).

        Returns
        -------
        Figure
            The figure (not shown, not closed).

        """
        if label not in self.grids:
            raise ValueError(
                f"Label {label} is not fitted; fitted: {sorted(self.grids)}."
            )
        known = self.statistics.parameter_names
        medians = ["median_r", "median_g", "median_b"]
        extra = ["pixels"] + (["median_rgb"] if set(medians) <= set(known) else [])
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
            elif n == "median_rgb":
                rgb = [grids[known.index(m)] for m in medians]
                maps.append(gain * np.stack(rgb, axis=-1))
            else:
                maps.append(grids[known.index(n)])
        titles = [
            f"{n} (x {gain:g})" if n == "median_rgb" and gain != 1.0 else n
            for n in names
        ]
        blank = "filled" if filled else "grey: no own fit"
        return plot_patch_maps(
            maps,
            titles,
            self.rows,
            self.cols,
            self.shape,
            suptitle=f"{type(self.statistics).__name__}, label {label} ({blank})",
            ncols=ncols,
        )

    def patch_figure(
        self,
        image: darsia.Image,
        labels: darsia.Image,
        label: int,
        patch: tuple[int, int],
        bins: int = 64,
    ) -> Figure:
        """Colours of one label in one patch, with the fitted model drawn over them.

        Top row: 2-D histograms (log density) of the colour planes r-g, r-b and g-b
        (`PAIRS`), at equal scale, so that distances are true. Bottom row: histograms of
        the channels. Drawn over them: the median colour (if the statistic has
        ``median_r``, ``median_g``, ``median_b``) and the model of the statistic
        (`ColorStatistics.plot_overlay`), both with the parameters of the patch, the
        values the fields interpolate at its centre (`grids`).

        Only the patch is read from the image. Its colours are sampled as in the fit
        (at most `group_size` pixels); for smaller patches they are the pixels of the
        fit.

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
        mask = labels.img[rows, cols] == label
        if not mask.any():
            raise ValueError(f"No pixels of label {label} in patch {patch}.")
        rng = np.random.default_rng(self.seed)
        colors = self._sample(image.img[rows, cols], mask, self.group_size, rng)
        params = self.grids[label][:, i, j]
        names = self.statistics.parameter_names
        medians = ["median_r", "median_g", "median_b"]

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
        if set(medians) <= set(names):
            median = params[[names.index(m) for m in medians]]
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
        self.statistics.plot_overlay(pairs, marginals, params, self.shared[label])
        for ax in pairs:
            ax.set_aspect("equal", adjustable="datalim")
        if pairs[0].get_legend_handles_labels()[0]:
            pairs[0].legend(fontsize=7)
        fit = "own fit" if self.counts[label][i, j] >= self.min_pixels else "filled"
        fig.suptitle(
            f"{type(self.statistics).__name__}, label {label}, patch {tuple(patch)}: "
            f"{int(mask.sum())} pixels ({fit})"
        )
        return fig

    def summary(self) -> dict[int, dict]:
        """Per label: shared parameters, patches with an own fit, parameter ranges."""
        names = self.statistics.parameter_names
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
