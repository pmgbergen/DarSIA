"""Compiled kernels for statistics over square windows, of the pixels a weight selects.

All windows follow one convention: the window of pixel ``i`` spans ``i - size // 2`` to
``i - size // 2 + size - 1`` in each direction, clipped at the borders.

**Median.** `skimage.filters.rank.median` updates a histogram of the window as it moves and, at
each pixel, counts through it from the lowest level, so its time grows with the window
and with the level of the median (more levels are slower). The kernels slide a histogram along
each row (Huang) and keep the median and the count below it while they slide, so the
median moves by a few levels per step instead of being counted again. Rows run on all
cores. The time grows with the window height, not with the number of levels.

The median is the one of skimage:

- the window as above;
- the median is the smallest level whose cumulative count exceeds half of the selected
  pixels in the window;
- a window without a selected pixel gives 0.

The kernels require numba; without it `NUMBA_AVAILABLE` is False and `masked_median`
and `masked_median_at` return None (callers use skimage).

"""

from typing import Optional

import numpy as np

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False

__all__ = ["NUMBA_AVAILABLE", "masked_median", "masked_median_at"]

if NUMBA_AVAILABLE:

    @njit(cache=True, parallel=True, nogil=True)
    def _sliding_kernel(levels, weight, size, nbins, out):  # pragma: no cover
        rows, cols = levels.shape
        half = size // 2
        for i in prange(rows):
            r0 = max(i - half, 0)
            r1 = min(i - half + size, rows)
            hist = np.zeros(nbins, np.int32)
            pop = 0
            for r in range(r0, r1):
                for c in range(0, min(size - half, cols)):
                    if weight[r, c]:
                        hist[levels[r, c]] += 1
                        pop += 1
            # The median candidate and the number of selected pixels below it
            m = 0
            below = 0
            for j in range(cols):
                if j > 0:
                    c_in = j - half + size - 1
                    c_out = j - half - 1
                    if c_in < cols:
                        for r in range(r0, r1):
                            if weight[r, c_in]:
                                v = levels[r, c_in]
                                hist[v] += 1
                                pop += 1
                                if v < m:
                                    below += 1
                    if c_out >= 0:
                        for r in range(r0, r1):
                            if weight[r, c_out]:
                                v = levels[r, c_out]
                                hist[v] -= 1
                                pop -= 1
                                if v < m:
                                    below -= 1
                if pop == 0:
                    out[i, j] = 0
                    continue
                while 2 * (below + hist[m]) <= pop:
                    below += hist[m]
                    m += 1
                while m > 0 and 2 * below > pop:
                    m -= 1
                    below -= hist[m]
                out[i, j] = m

    @njit(cache=True, parallel=True, nogil=True)
    def _at_pixels_kernel(
        levels, weight, size, nbins, pixel_rows, pixel_cols, out
    ):  # pragma: no cover
        rows, cols = levels.shape
        half = size // 2
        for k in prange(pixel_rows.shape[0]):
            i = pixel_rows[k]
            j = pixel_cols[k]
            hist = np.zeros(nbins, np.int32)
            pop = 0
            for r in range(max(i - half, 0), min(i - half + size, rows)):
                for c in range(max(j - half, 0), min(j - half + size, cols)):
                    if weight[r, c]:
                        hist[levels[r, c]] += 1
                        pop += 1
            if pop == 0:
                out[k] = 0
                continue
            m = 0
            below = 0
            while 2 * (below + hist[m]) <= pop:
                below += hist[m]
                m += 1
            out[k] = m


def _prepare(
    levels: np.ndarray, weight: Optional[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, int]:
    """Levels and weight as contiguous arrays, and the number of histogram bins."""
    levels = np.ascontiguousarray(levels)
    if weight is None:
        weight = np.ones(levels.shape, dtype=bool)
    weight = np.ascontiguousarray(weight, dtype=bool)
    return levels, weight, int(levels.max()) + 1


def masked_median(
    levels: np.ndarray, weight: Optional[np.ndarray], size: int
) -> Optional[np.ndarray]:
    """Median of the levels over square windows, of the pixels the weight selects.

    Parameters
    ----------
    levels : np.ndarray
        Two-dimensional array of 8-bit or 16-bit unsigned integers.
    weight : np.ndarray, optional
        Boolean, of the shape of `levels`; the pixels that enter the median. None
        selects every pixel.
    size : int
        Size of the square window in pixels.

    Returns
    -------
    np.ndarray | None
        Medians, of the shape and type of `levels`; None without numba.

    """
    if not NUMBA_AVAILABLE:
        return None
    levels, weight, nbins = _prepare(levels, weight)
    out = np.empty_like(levels)
    _sliding_kernel(levels, weight, size, nbins, out)
    return out


def masked_median_at(
    levels: np.ndarray,
    weight: Optional[np.ndarray],
    size: int,
    indices: tuple[np.ndarray, ...],
) -> Optional[np.ndarray]:
    """Median as `masked_median`, at the listed pixels only.

    For few pixels with a large window (e.g. where a window of the REV size holds no
    pore and grows), counting the window of each pixel is faster than sliding over all.

    Parameters
    ----------
    levels : np.ndarray
        Two-dimensional array of 8-bit or 16-bit unsigned integers.
    weight : np.ndarray, optional
        Boolean, of the shape of `levels`; the pixels that enter the median. None
        selects every pixel.
    size : int
        Size of the square window in pixels.
    indices : tuple of np.ndarray
        Rows and columns of the pixels, as from `np.nonzero`.

    Returns
    -------
    np.ndarray | None
        Medians at the pixels, of the type of `levels`; None without numba.

    """
    if not NUMBA_AVAILABLE:
        return None
    levels, weight, nbins = _prepare(levels, weight)
    pixel_rows = np.ascontiguousarray(indices[0], dtype=np.int64)
    pixel_cols = np.ascontiguousarray(indices[1], dtype=np.int64)
    out = np.empty(pixel_rows.shape, dtype=levels.dtype)
    _at_pixels_kernel(levels, weight, size, nbins, pixel_rows, pixel_cols, out)
    return out
