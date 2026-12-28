"""Hole filling (inpainting) of a signal: the holes get values from the data around them.

The mask marks the holes; the pixels outside it are the data and are kept bit for bit.
"""

from __future__ import annotations

import abc
from typing import Union

import cv2
import numpy as np
import qdldl
import scipy.ndimage
import scipy.sparse
from skimage.restoration import inpaint_biharmonic

import darsia
from darsia.restoration.restoration import Restoration


class Inpainting(Restoration):
    """Fill the holes of a signal from the data around them.

    For two-dimensional images only: the fills are two-dimensional methods. The mask
    marks the holes; the pixels outside it are the data. The mask is required and
    two-dimensional; trailing axes of the signal (channels) are filled one by one, each
    as if alone. This is not checked against the image: a three-dimensional image with a
    mask on its first two axes would be filled slice by slice, each slice without its
    neighbors in depth.

    The result has the float type of the signal (float64 for other types); outside the
    mask it is the signal bit for bit.

    The fill depends on the data only: before it, the holes hold the mean of the data.
    Both methods of ``cv2.inpaint`` let the values in the holes leak into the fill a
    little otherwise (cv2 4.14: up to 4e-4 for holes at 0 or 1 in a signal of 0.5-0.9).

    """

    def __init__(self, mask: Union[darsia.Image, np.ndarray]) -> None:
        """
        Parameters
        ----------
        mask : Image or array
            Boolean, two-dimensional; the holes.

        Raises
        ------
        ValueError
            If the mask is missing, not boolean, or not two-dimensional.

        """
        super().__init__(mask=mask)
        if self.mask is None:
            raise ValueError(f"{type(self).__name__} needs a mask: the holes to fill.")
        if self.mask.ndim != 2:
            raise ValueError(
                f"{type(self).__name__}: the mask must be two-dimensional, not of "
                f"shape {self.mask.shape}."
            )

    def _restore(self, array: np.ndarray) -> np.ndarray:
        """Fill the holes, channel by channel.

        Parameters
        ----------
        array : np.ndarray
            Signal; its first two axes are covered by the mask.

        Returns
        -------
        np.ndarray
            Signal with the holes filled.

        """
        floating = np.issubdtype(array.dtype, np.floating)
        restored = np.array(array, dtype=array.dtype if floating else np.float64)
        channels = restored.reshape(restored.shape[:2] + (-1,))
        data = ~self.mask
        for channel in np.moveaxis(channels, -1, 0):
            # cv2 lets the values in the holes leak into the fill a little: the holes
            # hold the mean of the data first, so the fill depends on the data only.
            np.copyto(channel, channel.mean(where=data), where=self.mask)
            filled = self._fill(np.ascontiguousarray(channel))
            np.copyto(channel, filled, where=self.mask)
        return restored

    @abc.abstractmethod
    def _fill(self, array: np.ndarray) -> np.ndarray:
        """Fill the holes of a two-dimensional signal.

        Parameters
        ----------
        array : np.ndarray
            Two-dimensional signal.

        Returns
        -------
        np.ndarray
            Signal of the same shape; only the values in the holes are used.

        """


class NavierStokesInpainting(Inpainting):
    """Fill the holes after Navier-Stokes (``cv2.inpaint``): the level lines of the
    signal are carried into the holes. Runs on float32."""

    def __init__(self, mask: Union[darsia.Image, np.ndarray], radius: int = 3) -> None:
        """
        Parameters
        ----------
        mask : Image or array
            Boolean, two-dimensional; the holes.
        radius : int
            Radius of the neighborhood of a hole pixel, in pixels.

        """
        super().__init__(mask)
        self.radius = radius
        """Radius of the neighborhood of a hole pixel, in pixels."""
        self._holes = self.mask.astype(np.uint8)

    def _fill(self, array: np.ndarray) -> np.ndarray:
        signal = np.asarray(array, dtype=np.float32)
        return cv2.inpaint(signal, self._holes, self.radius, cv2.INPAINT_NS)


class TeleaInpainting(Inpainting):
    """Fill the holes by fast marching (Telea, ``cv2.inpaint``): from the boundary
    inward, each hole pixel gets a weighted mean of the known pixels around it.

    Runs on the signal scaled to uint16 over the range of the data, in steps of 1/65535
    of that range. The float32 path of ``cv2.inpaint`` with this method (cv2 4.14)
    depends on the values in the holes, which it should ignore, and returns values far
    outside the data; the integer paths do not.

    """

    LEVELS = np.iinfo(np.uint16).max
    """Levels of the scaled signal."""

    def __init__(self, mask: Union[darsia.Image, np.ndarray], radius: int = 3) -> None:
        """
        Parameters
        ----------
        mask : Image or array
            Boolean, two-dimensional; the holes.
        radius : int
            Radius of the neighborhood of a hole pixel, in pixels.

        """
        super().__init__(mask)
        self.radius = radius
        """Radius of the neighborhood of a hole pixel, in pixels."""
        self._holes = self.mask.astype(np.uint8)

    def _fill(self, array: np.ndarray) -> np.ndarray:
        # Range of the data, outside the holes; the floor on the span avoids a
        # division by zero for a constant signal.
        data = ~self.mask
        low = np.min(array, where=data, initial=np.inf)
        span = max(np.max(array, where=data, initial=-np.inf) - low, 1e-12)

        # Map the data range linearly onto [0, LEVELS] and round to integers. The
        # clip is a guard for the holes only: the data lie in the range by construction.
        scaled = np.subtract(array, low, dtype=np.float64)
        scaled /= span
        np.clip(scaled, 0, 1, out=scaled)
        scaled *= self.LEVELS
        np.rint(scaled, out=scaled)

        # Fill on the uint16 image, then map back to the original values; the
        # rounding costs at most half a level, span / (2 * LEVELS).
        filled = cv2.inpaint(
            scaled.astype(np.uint16), self._holes, self.radius, cv2.INPAINT_TELEA
        )
        return low + filled * (span / self.LEVELS)


class HarmonicInpainting(Inpainting):
    """Fill the holes with the solution of the Laplace equation (5-point stencil): each
    hole pixel is the mean of its four neighbors, the data next to the holes are the
    boundary values, and no flux crosses the image border. The smoothest fill: no values
    beyond those on the boundary, and no parameter.

    Solved directly (sparse LDL^T factorization, ``qdldl``), in batches of whole
    connected holes (4-neighbors, as the stencil). Holes that do not touch do not
    interact: the batches give the fill of one solve, while the memory follows the
    largest batch (about 0.4 GB per million holes) instead of all holes. A connected
    hole larger than a batch is a batch of its own.

    """

    def __init__(
        self,
        mask: Union[darsia.Image, np.ndarray],
        batch_size: int = 1_000_000,
        cache_factorization: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        mask : Image or array
            Boolean, two-dimensional; the holes.
        batch_size : int
            Holes per factorization; connected holes are never split.
        cache_factorization : bool
            Keep the factorizations of the setup: each call only solves, but all
            factorizations stay in memory. Otherwise each call factorizes again, one
            batch at a time.

        """
        super().__init__(mask)
        self.batch_size = batch_size
        """Holes per factorization."""

        # Each connected hole to a batch, in the order of the labels; a batch is closed
        # before it would exceed the batch size.
        labels, count = scipy.ndimage.label(self.mask)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        batch_of = np.zeros(count + 1, dtype=np.int64)
        batch, filled = 0, 0
        for label, size in enumerate(sizes.tolist(), start=1):
            if filled and filled + size > batch_size:
                batch, filled = batch + 1, 0
            batch_of[label] = batch
            filled += size

        # The holes of each batch, by flat index (int32 where it suffices, for memory).
        itype = np.int32 if self.mask.size < 2**31 else np.int64
        holes = np.flatnonzero(self.mask).astype(itype)
        batches = batch_of[labels.ravel()[holes]]
        del labels, batch_of
        order = np.argsort(batches, kind="stable")
        holes, batches = holes[order], batches[order]
        self._batches = (
            np.split(holes, np.flatnonzero(np.diff(batches)) + 1) if holes.size else []
        )
        """Flat indices of the holes of each batch, ascending."""
        self._factorizations = (
            [self._factorize(holes) for holes in self._batches]
            if cache_factorization
            else None
        )
        """The factorization and the boundary of each batch, if kept."""

    def _factorize(self, holes: np.ndarray) -> tuple:
        """Factorize the 5-point Laplacian on one batch of holes.

        Parameters
        ----------
        holes : np.ndarray
            Flat indices of the holes, ascending; whole connected holes.

        Returns
        -------
        tuple
            The factorization (``qdldl.Solver``), and per direction the positions of
            the holes next to data and the flat indices of those data.

        """
        rows, cols = self.mask.shape
        mask = self.mask.ravel()
        row, col = np.divmod(holes, cols)
        size = holes.size

        # Per direction: a neighbor in the image adds one to the diagonal; a hole
        # neighbor couples (-1), a data neighbor is a boundary value. No neighbor
        # beyond the image border: no flux there.
        degree = np.zeros(size)
        upper_rows, upper_cols = [np.arange(size)], [np.arange(size)]
        boundary = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r, c = row + dr, col + dc
            inside = np.flatnonzero((r >= 0) & (r < rows) & (c >= 0) & (c < cols))
            degree[inside] += 1
            neighbor = r[inside] * cols + c[inside]
            hole = mask[neighbor]
            boundary.append((inside[~hole], neighbor[~hole]))
            # A hole neighbor lies in the same connected hole, hence in this batch.
            # Those below and to the right come later: the upper triangle.
            if dr + dc > 0:
                upper_rows.append(inside[hole])
                upper_cols.append(np.searchsorted(holes, neighbor[hole]))
        values = np.full(sum(i.size for i in upper_rows), -1.0)
        values[:size] = degree
        upper = scipy.sparse.csc_matrix(
            (values, (np.concatenate(upper_rows), np.concatenate(upper_cols))),
            shape=(size, size),
        )
        return qdldl.Solver(upper, upper=True), boundary

    def _fill(self, array: np.ndarray) -> np.ndarray:
        values = np.ravel(array)
        filled = np.array(array, dtype=np.float64)
        for number, holes in enumerate(self._batches):
            solver, boundary = (
                self._factorize(holes)
                if self._factorizations is None
                else self._factorizations[number]
            )
            # The data next to the holes, summed per hole, are the right-hand side.
            rhs = np.zeros(holes.size)
            for hole, data in boundary:
                rhs[hole] += values[data]
            filled.flat[holes] = solver.solve(rhs)
            del solver, boundary  # one factorization in memory at a time
        return filled


class BiharmonicInpainting(Inpainting):
    """Fill the holes with the solution of the biharmonic equation
    (``skimage.restoration.inpaint_biharmonic``), one system per hole region:
    smoother than harmonic, but it may overshoot the data."""

    def _fill(self, array: np.ndarray) -> np.ndarray:
        return inpaint_biharmonic(array, self.mask, split_into_regions=True)
