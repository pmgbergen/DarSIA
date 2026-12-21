"""Hole filling (inpainting) of a signal: the holes get values from the data around them.

The mask marks the holes; the pixels outside it are the data and are kept bit for bit.
"""

from __future__ import annotations

import abc
from typing import Union

import cv2
import numpy as np
from skimage.restoration import inpaint_biharmonic

import darsia
from darsia.restoration.restoration import Restoration


class Inpainting(Restoration):
    """Fill the holes of a signal from the data around them.

    The mask marks the holes; the pixels outside it are the data. The mask is required
    and two-dimensional; trailing axes of the signal (channels) are filled one by one,
    each as if alone. The result has the float type of the signal (float64 for other
    types); outside the mask it is the signal bit for bit.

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


class BiharmonicInpainting(Inpainting):
    """Fill the holes with the solution of the biharmonic equation
    (``skimage.restoration.inpaint_biharmonic``), one system per hole region:
    smoother than harmonic, but it may overshoot the data."""

    def _fill(self, array: np.ndarray) -> np.ndarray:
        return inpaint_biharmonic(array, self.mask, split_into_regions=True)
