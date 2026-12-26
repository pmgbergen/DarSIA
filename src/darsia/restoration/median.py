"""Median over representative elementary volumes, of the pixels a boolean weight selects."""

import logging
import warnings
from typing import Optional, Union

import numpy as np
import scipy.ndimage
import skimage

import darsia
from darsia.restoration import median_kernels
from darsia.restoration.averaging import REV
from darsia.restoration.restoration import Restoration

logger = logging.getLogger(__name__)

BITS = (8, 10, 12)
"""Resolutions of the median: the range of each channel is mapped to 2**bits levels."""


class Median(Restoration):
    """Median of a field over representative elementary volumes (:class:`REV`).

    Each pixel gets the median of the field over the square REV window around it, of the
    pixels the weight selects only (e.g. the boolean porosity: the pores). It is the
    robust counterpart of the boolean weighted :class:`VolumeAveraging`: other pixels in
    the window (grains) do not shift it, and fronts wider than the window stay sharp;
    unlike the average it does not keep the mean exactly. Without a weight every pixel
    of the window counts (the plain median). Where the window holds no selected pixel,
    it doubles there until it does, at most `max_doublings` times; pixels still without
    one get 0. With a mask, only the pixels of the mask get the median.

    The median is taken on integer levels: the range of each channel is mapped to
    ``2**bits`` levels, so values are resolved to ``(max - min) / (2**bits - 1)``.
    Compiled kernels (:mod:`darsia.restoration.median_kernels`) slide a histogram along
    each row; their time grows with the window, but not with `bits`. The grown windows
    are counted at their pixels only. Without numba, :func:`skimage.filters.rank.median`
    gives the same median, slower (it counts through the levels, so more bits are
    slower).

    """

    def __init__(
        self,
        rev: REV,
        weight: Optional[Union[darsia.Image, np.ndarray]] = None,
        mask: Optional[Union[darsia.Image, np.ndarray]] = None,
        max_doublings: int = 4,
        bits: int = 12,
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
        bits : int
            Resolution of the median, one of `BITS`: the range of each channel is
            mapped to ``2**bits`` levels.

        Raises
        ------
        ValueError
            If the weight is not boolean, or `bits` is not one of `BITS`.

        """
        super().__init__(weight=weight, mask=mask)
        if bits not in BITS:
            raise ValueError(f"Median: bits must be one of {BITS}, not {bits}.")
        self.bits = bits
        """Resolution of the median: ``2**bits`` levels over the range of a channel."""
        if self.weight is not None:
            self.weight = np.asarray(self.weight)
            if self.weight.dtype != bool:
                raise ValueError(
                    "Median: the weight must be boolean (the pixels that enter the "
                    f"median), not {self.weight.dtype}."
                )
        self.size = rev.size
        """Size of the window in pixels."""

        # Where the window holds no selected pixel, double it until it does.
        self.growth: list[tuple[int, tuple[np.ndarray, ...]]] = []
        """Per doubling of the window: its size and the pixels it serves."""
        self.zero_indices: tuple[np.ndarray, ...] = (
            np.array([], dtype=int),
            np.array([], dtype=int),
        )
        """Pixels without a selected pixel in the largest window; they get 0."""
        if self.weight is None:
            return
        weight = self.weight.astype(np.float32)
        empty = self._empty(weight, self.size)
        num_empty = int(np.count_nonzero(empty))
        size = self.size
        for _ in range(max_doublings):
            if not empty.any():
                break
            size *= 2
            served = empty & ~self._empty(weight, size)
            self.growth.append((size, np.nonzero(served)))
            empty &= ~served
        self.zero_indices = np.nonzero(empty)
        logger.info(
            f"Median: {num_empty} pixels without a selected pixel in the window "
            f"({self.size} px); served by doubling the window: "
            f"{[len(indices[0]) for _, indices in self.growth]}; left at 0: "
            f"{len(self.zero_indices[0])}"
        )

    @staticmethod
    def _empty(weight: np.ndarray, size: int) -> np.ndarray:
        """Pixels whose window of `size` pixels holds no selected pixel."""
        # One selected pixel makes the window mean 1 / size**2; half of it is the bound.
        return scipy.ndimage.uniform_filter(weight, size=size) < 0.5 / size**2

    def _restore(self, arr: np.ndarray) -> np.ndarray:
        """Median of a 2D array, or of a 3D array channel by channel.

        Parameters
        ----------
        arr : np.ndarray
            Array.

        Returns
        -------
        np.ndarray
            Median filtered array; floats keep their type, other types give float64.

        """
        if arr.ndim == 2:
            return self._median_single(arr)
        elif arr.ndim == 3:
            return np.stack(
                [self._median_single(arr[..., i]) for i in range(arr.shape[-1])],
                axis=-1,
            )
        else:
            raise ValueError("Only 2D and 3D arrays are supported.")

    def _median_single(self, arr: np.ndarray) -> np.ndarray:
        """Median of a two-dimensional array.

        Parameters
        ----------
        arr : np.ndarray
            Two-dimensional array.

        Returns
        -------
        np.ndarray
            Median filtered array.

        """
        dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
        low, high = float(np.min(arr)), float(np.max(arr))
        if high <= low:
            result = arr.astype(dtype, copy=True)
        else:
            scale = (2**self.bits - 1) / (high - low)
            levels = np.rint((arr - low) * scale).astype(
                np.uint8 if self.bits == 8 else np.uint16
            )
            medians = self._median_levels(levels)
            del levels
            result = medians.astype(dtype)
            result /= scale
            result += low
        result[self.zero_indices] = 0
        return result

    def _median_levels(self, levels: np.ndarray) -> np.ndarray:
        """Median of the levels, with the grown windows where they serve."""
        medians = median_kernels.masked_median(levels, self.weight, self.size)
        if medians is not None:
            for size, indices in self.growth:
                medians[indices] = median_kernels.masked_median_at(
                    levels, self.weight, size, indices
                )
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
        levels: np.ndarray, weight: Optional[np.ndarray], size: int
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
