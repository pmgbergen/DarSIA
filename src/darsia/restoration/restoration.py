"""Base class of the restorations: a weight, a mask, and the same type out as in."""

from __future__ import annotations

import abc
from typing import Optional, Union, overload

import numpy as np

import darsia


class Restoration(abc.ABC):
    """Restoration of a signal, given as an array or a :class:`darsia.Image`.

    Two inputs are common to all restorations:

    - the weight: how much each pixel informs the restoration (e.g. the averaging
      weight of :class:`darsia.VolumeAveraging`, the TV weight of :class:`darsia.TVD`);
      continuous or boolean, its meaning is up to the restoration;
    - the mask: the pixels the restoration applies to. It is boolean; outside it the
      input is kept bit for bit. Without a mask the restoration applies everywhere.
      For hole filling (inpainting) the mask marks the holes, as for
      :func:`skimage.restoration.inpaint_biharmonic` and ``cv2.inpaint``.

    Subclasses implement :meth:`_restore` on arrays. Channels are theirs to handle: for
    an array the base class cannot tell channels from a third space dimension.

    """

    def __init__(
        self,
        weight: Optional[Union[darsia.Image, np.ndarray, float]] = None,
        mask: Optional[Union[darsia.Image, np.ndarray]] = None,
    ) -> None:
        """
        Parameters
        ----------
        weight : Image, array or float, optional
            Weight of the pixels; an image is taken as its array.
        mask : Image or array, optional
            Boolean; the pixels the restoration applies to. None applies it everywhere.

        Raises
        ------
        ValueError
            If the mask is not boolean.

        """
        self.weight = weight.img if isinstance(weight, darsia.Image) else weight
        """Weight of the pixels (array or scalar), or None."""
        mask_array = mask.img if isinstance(mask, darsia.Image) else mask
        if mask_array is not None:
            mask_array = np.asarray(mask_array)
            if mask_array.dtype != bool:
                raise ValueError(
                    f"{type(self).__name__}: the mask must be boolean (the pixels the "
                    f"restoration applies to), not {mask_array.dtype}."
                )
        self.mask: Optional[np.ndarray] = mask_array
        """The pixels the restoration applies to; None for all."""

    @overload
    def __call__(self, img: np.ndarray) -> np.ndarray: ...

    @overload
    def __call__(self, img: darsia.Image) -> darsia.Image: ...

    def __call__(
        self, img: Union[np.ndarray, darsia.Image]
    ) -> Union[np.ndarray, darsia.Image]:
        """Restore an array or an image.

        Parameters
        ----------
        img : np.ndarray or Image
            Signal.

        Returns
        -------
        np.ndarray or Image
            Restored signal, same type as the input; an image keeps its metadata.

        Raises
        ------
        TypeError
            For other inputs.

        """
        if isinstance(img, darsia.Image):
            return type(img)(self._restore_array(img.img), **img.metadata())
        if isinstance(img, np.ndarray):
            return self._restore_array(img)
        raise TypeError(f"Input type {type(img)} not supported.")

    def _restore_array(self, array: np.ndarray) -> np.ndarray:
        """Restore an array; outside the mask the input is kept.

        Parameters
        ----------
        array : np.ndarray
            Signal.

        Returns
        -------
        np.ndarray
            Restored signal.

        Raises
        ------
        ValueError
            If the mask does not cover the array (its shape differs from the leading
            axes of the array).

        """
        if self.mask is None:
            return self._restore(array)
        if array.shape[: self.mask.ndim] != self.mask.shape:
            raise ValueError(
                f"{type(self).__name__}: the mask of shape {self.mask.shape} does not "
                f"cover the signal of shape {array.shape}."
            )
        restored = self._restore(array)
        # Trailing axes of the signal (channels) share the mask.
        outside = np.reshape(
            ~self.mask, self.mask.shape + (1,) * (array.ndim - self.mask.ndim)
        )
        np.copyto(restored, array, where=outside)
        return restored

    @abc.abstractmethod
    def _restore(self, array: np.ndarray) -> np.ndarray:
        """Restore the whole array.

        Parameters
        ----------
        array : np.ndarray
            Signal.

        Returns
        -------
        np.ndarray
            Restored signal of the same shape; a new array, not a view of the input.

        """
