"""Compiled kernels for statistics over square windows, of the pixels a weight selects.

All windows follow one convention: the window of pixel ``i`` spans ``i - size // 2`` to
``i - size // 2 + size - 1`` in each direction, clipped at the borders.

**Median** (`masked_median`). `skimage.filters.rank.median` updates a histogram of the
window as it moves and, at each pixel, counts through it from the lowest level, so its
time grows with the window and with the level of the median (more levels are slower).
The kernels slide a histogram along each row (Huang) and keep the median and the count
below it while they slide, so the median moves by a few levels per step instead of
being counted again. Rows run on all cores. The time grows with the window height, not
with the number of levels. For some pixels only (`where`, e.g. those of a grown window)
the histogram slides along their rows from one to the next and is counted again after
a gap of more than half the window. Without a weight every pixel counts; kernels of
their own read no weight then (no array of ones).

The median is the one of skimage:

- the window as above;
- the median is the smallest level whose cumulative count exceeds half of the selected
  pixels in the window;
- a window without a selected pixel gives 0.

**Mean and empty windows** (`window_mean`, `window_empty`). Unlike a histogram, a sum
over the window splits into sums per column: per strip of rows the kernels keep the sum
of each column over the rows of the window, and slide along each row over these column
sums, so the time does not grow with the window. Strips run on all cores. The mean
equals :func:`scipy.ndimage.uniform_filter` with ``mode="constant"`` of ``w s`` over
that of ``w`` (zeros outside the image add to neither sum) up to rounding; without a
weight every pixel counts (the sum of the signal over the part of the window inside
the image, divided by its area; no array of ones). The empty test counts the pixels
with weight, exactly.

The kernels require numba; without it `NUMBA_AVAILABLE` is False and the public
functions return None (callers use skimage or scipy).

"""

import numpy as np

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False

__all__ = [
    "NUMBA_AVAILABLE",
    "masked_median",
    "window_empty",
    "window_mean",
]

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
    def _sliding_where_kernel(
        levels, weight, size, nbins, row_list, where, limit, out
    ):  # pragma: no cover
        rows, cols = levels.shape
        half = size // 2
        for t in prange(row_list.shape[0]):
            i = row_list[t]
            r0 = max(i - half, 0)
            r1 = min(i - half + size, rows)
            hist = np.zeros(nbins, np.int32)
            pop = 0
            m = 0
            below = 0
            # Column of the histogram; -1 before the first pixel of the row
            current = -1
            for j in range(cols):
                if not where[i, j]:
                    continue
                if current < 0 or j - current > limit:
                    # A long gap: count the window again
                    hist[:] = 0
                    pop = 0
                    for r in range(r0, r1):
                        for c in range(max(j - half, 0), min(j - half + size, cols)):
                            if weight[r, c]:
                                hist[levels[r, c]] += 1
                                pop += 1
                    m = 0
                    below = 0
                else:
                    # A short gap: slide the window over it
                    for p in range(current + 1, j + 1):
                        c_in = p - half + size - 1
                        c_out = p - half - 1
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
                current = j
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
    def _plain_sliding_kernel(levels, size, nbins, out):  # pragma: no cover
        rows, cols = levels.shape
        half = size // 2
        for i in prange(rows):
            r0 = max(i - half, 0)
            r1 = min(i - half + size, rows)
            hist = np.zeros(nbins, np.int32)
            pop = 0
            for r in range(r0, r1):
                for c in range(0, min(size - half, cols)):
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
                            v = levels[r, c_in]
                            hist[v] += 1
                            pop += 1
                            if v < m:
                                below += 1
                    if c_out >= 0:
                        for r in range(r0, r1):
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
    def _plain_sliding_where_kernel(
        levels, size, nbins, row_list, where, limit, out
    ):  # pragma: no cover
        rows, cols = levels.shape
        half = size // 2
        for t in prange(row_list.shape[0]):
            i = row_list[t]
            r0 = max(i - half, 0)
            r1 = min(i - half + size, rows)
            hist = np.zeros(nbins, np.int32)
            pop = 0
            m = 0
            below = 0
            # Column of the histogram; -1 before the first pixel of the row
            current = -1
            for j in range(cols):
                if not where[i, j]:
                    continue
                if current < 0 or j - current > limit:
                    # A long gap: count the window again
                    hist[:] = 0
                    pop = 0
                    for r in range(r0, r1):
                        for c in range(max(j - half, 0), min(j - half + size, cols)):
                            hist[levels[r, c]] += 1
                            pop += 1
                    m = 0
                    below = 0
                else:
                    # A short gap: slide the window over it
                    for p in range(current + 1, j + 1):
                        c_in = p - half + size - 1
                        c_out = p - half - 1
                        if c_in < cols:
                            for r in range(r0, r1):
                                v = levels[r, c_in]
                                hist[v] += 1
                                pop += 1
                                if v < m:
                                    below += 1
                        if c_out >= 0:
                            for r in range(r0, r1):
                                v = levels[r, c_out]
                                hist[v] -= 1
                                pop -= 1
                                if v < m:
                                    below -= 1
                current = j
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

    @njit(cache=True, nogil=True)
    def _any_in_rows(where, i0, i1):  # pragma: no cover
        for i in range(i0, i1):
            for j in range(where.shape[1]):
                if where[i, j]:
                    return True
        return False

    @njit(cache=True, parallel=True, nogil=True)
    def _mean_kernel(
        signal, weight, size, height, use_where, where, out
    ):  # pragma: no cover
        rows, cols = signal.shape
        half = size // 2
        lead = min(size - half, cols)
        for k in prange((rows + height - 1) // height):
            i0 = k * height
            i1 = min(i0 + height, rows)
            if use_where and not _any_in_rows(where, i0, i1):
                continue
            # Per column, over the rows of the window: the pixels with weight (exact,
            # so that an empty window gives 0, not the rounding left in the sums), the
            # sum of the weight and of the weighted signal
            col_n = np.zeros(cols, np.int32)
            col_w = np.zeros(cols)
            col_ws = np.zeros(cols)
            for r in range(max(i0 - half, 0), min(i0 - half + size, rows)):
                for c in range(cols):
                    if weight[r, c] > 0:
                        col_n[c] += 1
                        col_w[c] += weight[r, c]
                        col_ws[c] += weight[r, c] * signal[r, c]
            for i in range(i0, i1):
                if i > i0:
                    r_in = i - half + size - 1
                    r_out = i - half - 1
                    if r_in < rows:
                        for c in range(cols):
                            if weight[r_in, c] > 0:
                                col_n[c] += 1
                                col_w[c] += weight[r_in, c]
                                col_ws[c] += weight[r_in, c] * signal[r_in, c]
                    if r_out >= 0:
                        for c in range(cols):
                            if weight[r_out, c] > 0:
                                col_n[c] -= 1
                                col_w[c] -= weight[r_out, c]
                                col_ws[c] -= weight[r_out, c] * signal[r_out, c]
                if use_where and not _any_in_rows(where, i, i + 1):
                    continue
                # Slide along the row over the column sums
                n = 0
                sw = 0.0
                sws = 0.0
                for c in range(lead):
                    n += col_n[c]
                    sw += col_w[c]
                    sws += col_ws[c]
                for j in range(cols):
                    if j > 0:
                        c_in = j - half + size - 1
                        c_out = j - half - 1
                        if c_in < cols:
                            n += col_n[c_in]
                            sw += col_w[c_in]
                            sws += col_ws[c_in]
                        if c_out >= 0:
                            n -= col_n[c_out]
                            sw -= col_w[c_out]
                            sws -= col_ws[c_out]
                    if use_where and not where[i, j]:
                        continue
                    out[i, j] = sws / sw if n > 0 else 0.0

    @njit(cache=True, parallel=True, nogil=True)
    def _plain_mean_kernel(
        signal, size, height, use_where, where, out
    ):  # pragma: no cover
        rows, cols = signal.shape
        half = size // 2
        lead = min(size - half, cols)
        for k in prange((rows + height - 1) // height):
            i0 = k * height
            i1 = min(i0 + height, rows)
            if use_where and not _any_in_rows(where, i0, i1):
                continue
            # Per column, the sum of the signal over the rows of the window
            col_s = np.zeros(cols)
            for r in range(max(i0 - half, 0), min(i0 - half + size, rows)):
                for c in range(cols):
                    col_s[c] += signal[r, c]
            for i in range(i0, i1):
                if i > i0:
                    r_in = i - half + size - 1
                    r_out = i - half - 1
                    if r_in < rows:
                        for c in range(cols):
                            col_s[c] += signal[r_in, c]
                    if r_out >= 0:
                        for c in range(cols):
                            col_s[c] -= signal[r_out, c]
                if use_where and not _any_in_rows(where, i, i + 1):
                    continue
                # Rows of the window inside the image
                height_in = min(i - half + size, rows) - max(i - half, 0)
                # Slide along the row over the column sums
                s = 0.0
                for c in range(lead):
                    s += col_s[c]
                for j in range(cols):
                    if j > 0:
                        c_in = j - half + size - 1
                        c_out = j - half - 1
                        if c_in < cols:
                            s += col_s[c_in]
                        if c_out >= 0:
                            s -= col_s[c_out]
                    if use_where and not where[i, j]:
                        continue
                    width_in = min(j - half + size, cols) - max(j - half, 0)
                    out[i, j] = s / (height_in * width_in)

    @njit(cache=True, parallel=True, nogil=True)
    def _empty_kernel(weight, size, height, use_where, where, out):  # pragma: no cover
        rows, cols = weight.shape
        half = size // 2
        lead = min(size - half, cols)
        for k in prange((rows + height - 1) // height):
            i0 = k * height
            i1 = min(i0 + height, rows)
            if use_where and not _any_in_rows(where, i0, i1):
                continue
            # Pixels with weight per column, over the rows of the window
            col_n = np.zeros(cols, np.int32)
            for r in range(max(i0 - half, 0), min(i0 - half + size, rows)):
                for c in range(cols):
                    if weight[r, c] > 0:
                        col_n[c] += 1
            for i in range(i0, i1):
                if i > i0:
                    r_in = i - half + size - 1
                    r_out = i - half - 1
                    if r_in < rows:
                        for c in range(cols):
                            if weight[r_in, c] > 0:
                                col_n[c] += 1
                    if r_out >= 0:
                        for c in range(cols):
                            if weight[r_out, c] > 0:
                                col_n[c] -= 1
                if use_where and not _any_in_rows(where, i, i + 1):
                    continue
                n = 0
                for c in range(lead):
                    n += col_n[c]
                for j in range(cols):
                    if j > 0:
                        c_in = j - half + size - 1
                        c_out = j - half - 1
                        if c_in < cols:
                            n += col_n[c_in]
                        if c_out >= 0:
                            n -= col_n[c_out]
                    if use_where and not where[i, j]:
                        continue
                    out[i, j] = n == 0


def _prepare(
    levels: np.ndarray, weight: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Levels and weight as contiguous arrays (None stays None: no array of ones), and
    the number of histogram bins."""
    levels = np.ascontiguousarray(levels)
    if weight is not None:
        weight = np.ascontiguousarray(weight, dtype=bool)
        if weight.shape != levels.shape:
            raise ValueError(
                f"weight of shape {weight.shape} for levels of shape {levels.shape}."
            )
    return levels, weight, int(levels.max()) + 1


def masked_median(
    levels: np.ndarray,
    weight: np.ndarray | None,
    size: int,
    out: np.ndarray | None = None,
    where: np.ndarray | None = None,
) -> np.ndarray | None:
    """Median of the levels over square windows, of the pixels the weight selects.

    With `where` (e.g. the pixels a grown window serves) the histogram slides only along
    the rows that hold such pixels, from one to the next; after a gap of more than half
    the window it is counted again, which is then cheaper than sliding over the gap.

    Parameters
    ----------
    levels : np.ndarray
        Two-dimensional array of 8-bit or 16-bit unsigned integers.
    weight : np.ndarray, optional
        Boolean, of the shape of `levels`; the pixels that enter the median. None
        selects every pixel (kernels without weight reads, no array of ones).
    size : int
        Size of the square window in pixels.
    out : np.ndarray, optional
        Array to write the medians into, of the shape and type of `levels`. By default
        a new array.
    where : np.ndarray, optional
        Boolean, of the shape of `levels`; the pixels to write (others in `out` are
        kept, or 0 in a new array). None writes every pixel.

    Returns
    -------
    np.ndarray | None
        Medians (`out`); None without numba.

    Raises
    ------
    ValueError
        If the weight, `out` or `where` does not match `levels`.

    """
    if not NUMBA_AVAILABLE:
        return None
    levels, weight, nbins = _prepare(levels, weight)
    use_where, where = _where(where, levels.shape)
    if out is None:
        out = (np.zeros_like if use_where else np.empty_like)(levels)
    elif out.shape != levels.shape or out.dtype != levels.dtype:
        raise ValueError(
            f"out of shape {out.shape} and type {out.dtype} for levels of shape "
            f"{levels.shape} and type {levels.dtype}."
        )
    if use_where:
        row_list = np.flatnonzero(where.any(axis=1))
        if weight is None:
            _plain_sliding_where_kernel(
                levels, size, nbins, row_list, where, size // 2, out
            )
        else:
            _sliding_where_kernel(
                levels, weight, size, nbins, row_list, where, size // 2, out
            )
    elif weight is None:
        _plain_sliding_kernel(levels, size, nbins, out)
    else:
        _sliding_kernel(levels, weight, size, nbins, out)
    return out


STRIP = 64
"""Rows per strip of the window sums, at least the window size. Strips run in parallel;
their height depends on the window only, so the order of the sums, and the result, do
not depend on the number of threads."""


def _as_weight(weight: np.ndarray) -> np.ndarray:
    """The weight as a contiguous array of a compiled type (bool, float32, float64)."""
    weight = np.ascontiguousarray(weight)
    if weight.dtype not in (np.bool_, np.float32, np.float64):
        weight = weight.astype(np.float64)
    return weight


def _where(where: np.ndarray | None, shape: tuple[int, ...]) -> tuple[bool, np.ndarray]:
    """Whether only some pixels are written, and the pixels as a contiguous array."""
    if where is None:
        return False, np.zeros((1, 1), dtype=bool)
    where = np.ascontiguousarray(where, dtype=bool)
    if where.shape != shape:
        raise ValueError(f"where of shape {where.shape} for an array of shape {shape}.")
    return True, where


def window_mean(
    signal: np.ndarray,
    weight: np.ndarray | None,
    size: int,
    out: np.ndarray | None = None,
    where: np.ndarray | None = None,
) -> np.ndarray | None:
    """Weighted mean of the signal over square windows, ``sum(w s) / sum(w)``.

    The kernel keeps, per strip of rows, the sums of the weight and of the weighted
    signal per column over the rows of the window (adding the row that enters, removing
    the one that leaves), and slides along each row over these column sums. Its time
    does not grow with the window. The sums run in float64. Without a weight the kernel
    keeps the sums of the signal only and divides by the area of the window inside the
    image: the same means as a weight of ones, bit for bit, without the array.

    Parameters
    ----------
    signal : np.ndarray
        Two-dimensional array.
    weight : np.ndarray or None
        Weight of the pixels, of the shape of `signal`; boolean counts as 0 and 1.
        None counts every pixel (unit weight).
    size : int
        Size of the square window in pixels.
    out : np.ndarray, optional
        Array to write the means into, of the shape of `signal`. By default a new
        array: float32 and float64 signals keep their type, others give float64.
    where : np.ndarray, optional
        Boolean, of the shape of `signal`; the pixels to write (others in `out` are
        kept, or 0 in a new array). None writes every pixel.

    Returns
    -------
    np.ndarray | None
        The means (`out`); 0 where the window holds no weight. None without numba.

    Raises
    ------
    ValueError
        If the shapes do not match.

    """
    if not NUMBA_AVAILABLE:
        return None
    signal = np.ascontiguousarray(signal)
    if signal.dtype not in (np.float32, np.float64):
        signal = signal.astype(np.float64)
    if weight is not None:
        weight = _as_weight(weight)
    if signal.ndim != 2 or (weight is not None and weight.shape != signal.shape):
        raise ValueError(
            f"window_mean: a 2D signal and a weight of its shape (or None), not "
            f"{signal.shape} and {None if weight is None else weight.shape}."
        )
    use_where, where = _where(where, signal.shape)
    if out is None:
        out = (np.zeros if use_where else np.empty)(signal.shape, dtype=signal.dtype)
    elif out.shape != signal.shape:
        raise ValueError(
            f"out of shape {out.shape} for a signal of shape {signal.shape}."
        )
    height = max(STRIP, size)
    if weight is None:
        _plain_mean_kernel(signal, size, height, use_where, where, out)
    else:
        _mean_kernel(signal, weight, size, height, use_where, where, out)
    return out


def window_empty(
    weight: np.ndarray, size: int, where: np.ndarray | None = None
) -> np.ndarray | None:
    """Pixels whose square window holds no pixel with weight > 0 (exact counts).

    Parameters
    ----------
    weight : np.ndarray
        Two-dimensional weight; boolean counts as 0 and 1.
    size : int
        Size of the square window in pixels.
    where : np.ndarray, optional
        Boolean, of the shape of `weight`; the pixels to test (False elsewhere). None
        tests every pixel.

    Returns
    -------
    np.ndarray | None
        Boolean, of the shape of `weight`; None without numba.

    """
    if not NUMBA_AVAILABLE:
        return None
    weight = _as_weight(weight)
    use_where, where = _where(where, weight.shape)
    out = np.zeros(weight.shape, dtype=bool)
    _empty_kernel(weight, size, max(STRIP, size), use_where, where, out)
    return out
