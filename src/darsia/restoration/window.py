"""Restorations over square windows of the REV size, grown where they hold no weight."""

from __future__ import annotations

import abc
import logging
from typing import Optional, Union

import numpy as np
import scipy.ndimage

import darsia
from darsia.restoration import window_kernels
from darsia.restoration.restoration import Restoration

logger = logging.getLogger(__name__)


class WindowRestoration(Restoration):
    """Restoration of each pixel from the square window of the REV size around it.

    The window of pixel ``i`` spans ``i - size // 2`` to ``i - size // 2 + size - 1`` in
    each direction (as :func:`scipy.ndimage.uniform_filter`), clipped at the image
    border: only the part of the window inside the image counts.

    Where the window holds no pixel with weight > 0 (a hole larger than the REV), it
    doubles there until it does, at most `max_doublings` times; pixels still without
    one get 0. The growth is found once, from the weight: :attr:`growth` lists per
    doubling the window size and the pixels it serves, :attr:`zero_indices` the pixels
    left at 0. Without a weight every pixel counts and nothing grows.

    Subclasses restore one channel in :meth:`_restore_single`; :meth:`_check_weight`
    checks the weight before the growth is found.

    """

    def __init__(
        self,
        rev: darsia.REV,
        weight: Optional[Union[darsia.Image, np.ndarray]] = None,
        mask: Optional[Union[darsia.Image, np.ndarray]] = None,
        max_doublings: int = 4,
    ) -> None:
        """Set up the window and its growth.

        Parameters
        ----------
        rev : REV
            Representative elementary volume; the window is a square of its size.
        weight : Image or array, optional
            Two-dimensional weight of the pixels; None counts every pixel.
        mask : Image or array, optional
            Boolean; the pixels that get restored (see :class:`Restoration`).
        max_doublings : int
            How often the window may double where it holds no weight; 0 keeps the REV
            everywhere (such pixels get 0).

        Raises
        ------
        ValueError
            If the weight is not two-dimensional (or fails the subclass' check).

        """
        super().__init__(weight=weight, mask=mask)
        if self.weight is not None:
            self.weight = np.asarray(self.weight)
            self._check_weight(self.weight)
        self.size = int(rev.size)
        """Size of the window in pixels (the REV)."""
        self.growth: list[tuple[int, tuple[np.ndarray, ...]]] = []
        """Per doubling of the window: its size and the pixels it serves."""
        self.zero_indices: tuple[np.ndarray, ...] = (
            np.array([], dtype=int),
            np.array([], dtype=int),
        )
        """Pixels without weight in the largest window; they get 0."""
        if self.weight is None:
            return

        # Where the window holds no weight, double it until it does.
        empty = self._empty(self.size)
        num_empty = int(np.count_nonzero(empty))
        size = self.size
        for _ in range(max_doublings):
            if not empty.any():
                break
            size *= 2
            still = self._empty(size, where=empty)
            self.growth.append((size, np.nonzero(empty & ~still)))
            empty = still
        self.zero_indices = np.nonzero(empty)
        logger.info(
            f"{type(self).__name__}: {num_empty} pixels without weight in the window "
            f"({self.size} px); served by doubling the window: "
            f"{[len(indices[0]) for _, indices in self.growth]}; left at 0: "
            f"{len(self.zero_indices[0])}"
        )

    def _check_weight(self, weight: np.ndarray) -> None:
        """Check the weight before the growth is found.

        Raises
        ------
        ValueError
            If the weight is not two-dimensional.

        """
        if weight.ndim != 2:
            raise ValueError(
                f"{type(self).__name__}: the weight must be two-dimensional, not of "
                f"shape {weight.shape}."
            )

    def _empty(self, size: int, where: Optional[np.ndarray] = None) -> np.ndarray:
        """Pixels whose window of `size` pixels holds no weight (among `where`)."""
        empty = window_kernels.window_empty(self.weight, size, where)
        if empty is None:
            # One pixel with weight makes the window mean 1 / size**2; half of it is the
            # bound.
            with_weight = (self.weight > 0).astype(np.float64)
            empty = (
                scipy.ndimage.uniform_filter(with_weight, size=size, mode="constant")
                < 0.5 / size**2
            )
            if where is not None:
                empty &= where
        return empty

    def _restore(self, arr: np.ndarray) -> np.ndarray:
        """Restore a 2D array, or a 3D array channel by channel.

        Parameters
        ----------
        arr : np.ndarray
            Array.

        Returns
        -------
        np.ndarray
            Restored array.

        Raises
        ------
        ValueError
            For other dimensions.

        """
        if arr.ndim == 2:
            return self._restore_single(arr)
        elif arr.ndim == 3:
            return np.stack(
                [self._restore_single(arr[..., i]) for i in range(arr.shape[-1])],
                axis=-1,
            )
        else:
            raise ValueError("Only 2D and 3D arrays are supported.")

    @abc.abstractmethod
    def _restore_single(self, arr: np.ndarray) -> np.ndarray:
        """Restore a two-dimensional array (one channel).

        Parameters
        ----------
        arr : np.ndarray
            Two-dimensional array.

        Returns
        -------
        np.ndarray
            Restored array; a new array, not a view of the input.

        """
