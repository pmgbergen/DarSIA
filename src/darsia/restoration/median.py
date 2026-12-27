"""Median over representative elementary volumes, of the pixels a boolean weight selects."""

import warnings

import numpy as np
import skimage

import darsia
from darsia.restoration import window_kernels
from darsia.restoration.averaging import REV
from darsia.restoration.window import WindowRestoration

LEVELS = 2**12
"""Levels of the median (12 bit): the range of each channel is mapped to them."""


class Median(WindowRestoration):
    """Median of a field over representative elementary volumes (:class:`REV`).

    Each pixel gets the median of the field over the square REV window around it, of the
    pixels the weight selects only (e.g. the boolean porosity: the pores). It is the
    robust counterpart of the boolean weighted :class:`VolumeAveraging`: other pixels in
    the window (grains) do not shift it, and fronts wider than the window stay sharp;
    unlike the average it does not keep the mean exactly. Without a weight every pixel
    of the window counts (the plain median). Where the window holds no selected pixel,
    it doubles there (see :class:`~darsia.restoration.window.WindowRestoration`). With a
    mask, only the pixels of the mask get the median.

    The median is taken on integer levels: the range of each channel is mapped to
    `LEVELS` (4096, 12 bit), so values are resolved to ``(max - min) / 4095``. Compiled
    kernels (:mod:`darsia.restoration.window_kernels`) slide a histogram along each row;
    their time grows with the window. A grown window slides only along the rows of the
    pixels it serves and writes only them. Without numba,
    :func:`skimage.filters.rank.median` gives the same median, slower.

    """

    def __init__(
        self,
        rev: REV,
        weight: darsia.Image | np.ndarray | None = None,
        mask: darsia.Image | np.ndarray | None = None,
        max_doublings: int = 4,
    ) -> None:
        """Set up the median.

        Parameters
        ----------
        rev : REV
            Representative elementary volume; the window is a square of its size.
        weight : Image or array, optional
            Boolean; the pixels that enter the median. None selects every pixel.
        mask : Image or array, optional
            Boolean; the pixels that get the median (see :class:`Restoration`).
        max_doublings : int
            How often the window may double where it holds no selected pixel; 0 keeps
            the REV everywhere (such pixels get 0).

        Raises
        ------
        ValueError
            If the weight is not boolean or not two-dimensional.

        """
        super().__init__(rev, weight=weight, mask=mask, max_doublings=max_doublings)

    def _check_weight(self, weight: np.ndarray) -> None:
        """The weight must be boolean (and two-dimensional)."""
        super()._check_weight(weight)
        if weight.dtype != bool:
            raise ValueError(
                "Median: the weight must be boolean (the pixels that enter the "
                f"median), not {weight.dtype}."
            )

    def _restore_single(self, arr: np.ndarray) -> np.ndarray:
        """Median of a two-dimensional array.

        Parameters
        ----------
        arr : np.ndarray
            Two-dimensional array.

        Returns
        -------
        np.ndarray
            Median filtered array; floats keep their type, other types give float64.

        """
        dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
        low, high = float(np.min(arr)), float(np.max(arr))
        if high <= low:
            result = arr.astype(dtype, copy=True)
        else:
            scale = (LEVELS - 1) / (high - low)
            levels = np.rint((arr - low) * scale).astype(np.uint16)
            medians = self._median_levels(levels)
            del levels
            result = medians.astype(dtype)
            result /= scale
            result += low
        result[self.zero_indices] = 0
        return result

    def _median_levels(self, levels: np.ndarray) -> np.ndarray:
        """Median of the levels, with the grown windows where they serve."""
        medians = window_kernels.masked_median(levels, self.weight, self.size)
        if medians is not None:
            # The grown windows, written at their pixels only; no buffer if none grows.
            if self.growth:
                where = np.zeros(levels.shape, dtype=bool)
                for size, indices in self.growth:
                    where[indices] = True
                    window_kernels.masked_median(
                        levels, self.weight, size, out=medians, where=where
                    )
                    where[indices] = False
            return medians
        # Without numba: skimage; the grown windows on the bounding box of their pixels.
        medians = self._rank_median(levels, self.weight, self.size)
        for size, indices in self.growth:
            rows, cols = self._box(indices, size, levels.shape)
            box_medians = self._rank_median(
                levels[rows, cols], self.weight[rows, cols], size
            )
            medians[indices] = box_medians[
                indices[0] - rows.start, indices[1] - cols.start
            ]
        return medians

    @staticmethod
    def _rank_median(
        levels: np.ndarray, weight: np.ndarray | None, size: int
    ) -> np.ndarray:
        """Median of the levels over square windows, of the pixels the weight selects."""
        with warnings.catch_warnings():
            # More than 8 bit is slower; skimage warns about it.
            warnings.filterwarnings("ignore", message="Bad rank filter performance")
            return skimage.filters.rank.median(
                levels, np.ones((size, size), dtype=bool), mask=weight
            )

    @staticmethod
    def _box(
        indices: tuple[np.ndarray, ...], size: int, shape: tuple[int, ...]
    ) -> tuple[slice, slice]:
        """Bounding box of the pixels, widened by the window, within the array."""
        half = size // 2 + 1
        rows = slice(
            max(int(indices[0].min()) - half, 0),
            min(int(indices[0].max()) + half + 1, shape[0]),
        )
        cols = slice(
            max(int(indices[1].min()) - half, 0),
            min(int(indices[1].max()) + half + 1, shape[1]),
        )
        return rows, cols
