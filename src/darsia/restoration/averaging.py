"""Module with tools for volume averaging."""

import numpy as np
import scipy.ndimage
import skimage

import darsia
from darsia.restoration import window_kernels
from darsia.restoration.window import WindowRestoration


class REV:
    """Class defining an representative elementary volume."""

    def __init__(self, size: float | tuple[float], img: darsia.Image) -> None:
        """Initialization of a REV.

        Parameters
        ----------
        size : float or tuple of float
            Size of REV in length units.
        img : Image
            Image, used for determining the number of voxels.
        """
        if isinstance(size, (int, float)):
            size = [size] * img.coordinatesystem.dim
        self.size: int = max(
            [
                img.coordinatesystem.num_voxels(size[i], axis=["x", "y", "z"][i])
                for i in range(img.coordinatesystem.dim)
            ]
        )
        """Size of the REV in number of voxels."""


class VolumeAveraging(WindowRestoration):
    """Average a field over representative elementary volumes (:class:`REV`).

    Each pixel gets the mean of the field over the REV around it, weighted:
    ``sum(weight * field) / sum(weight)`` over the window, a square of the REV size,
    clipped at the image border (the mean over the part of the REV inside the image).
    Where the window holds no weight (a hole larger than the REV), the REV doubles there
    (see :class:`~darsia.restoration.window.WindowRestoration`). With a mask, only the
    pixels of the mask get the average; elsewhere the input is kept. A boolean weight
    with its holes as the mask (``mask=~weight``) fills the holes from the weight.
    Without a weight (None) every pixel counts: the plain mean, as with a weight of ones,
    without the array; nothing grows.

    Compiled kernels (:mod:`darsia.restoration.window_kernels`) keep running sums over
    the windows, so the time does not grow with the REV; a grown REV is one more pass at
    its size, written at its pixels only. Without numba,
    :func:`scipy.ndimage.uniform_filter` gives the same means up to rounding, slower.
    The sums run in float64; float32 and float64 fields keep their type, other types
    give float64.

    """

    def __init__(
        self,
        rev: REV,
        weight: darsia.Image | np.ndarray | None = None,
        labels: darsia.Image | None = None,
        max_doublings: int = 4,
        mask: darsia.Image | np.ndarray | None = None,
    ) -> None:
        """Set up the volume averaging.

        Parameters
        ----------
        rev : REV
            Representative elementary volume.
        weight : Image or array, optional
            Two-dimensional weight of the pixels in the average; a boolean weight counts
            as 0 and 1. None counts every pixel (unit weight).
        labels : Image
            Labels; activating heterogeneous analysis, if not None.
        max_doublings : int
            How often the REV may double where its window holds no weight; 0 keeps the
            REV everywhere (such pixels get 0).
        mask : Image or array, optional
            Boolean; the pixels that get the average (see :class:`Restoration`).

        Raises
        ------
        ValueError
            If the weight is not two-dimensional.
        NotImplementedError
            For labels (heterogeneous analysis).

        """
        if labels is not None:
            raise NotImplementedError("Heterogeneous analysis is not yet implemented.")
        super().__init__(rev, weight=weight, mask=mask, max_doublings=max_doublings)
        self.labels = labels
        """Labels."""

    def _restore_single(self, arr: np.ndarray) -> np.ndarray:
        """Volume averaging of a two-dimensional array.

        Parameters
        ----------
        arr : np.ndarray
            Two-dimensional array.

        Returns
        -------
        np.ndarray
            Two-dimensional volume averaged array.

        Raises
        ------
        ValueError
            If the array and the weight (if any) differ in shape.

        """
        if self.weight is not None and arr.shape != self.weight.shape:
            raise ValueError(
                f"VolumeAveraging: the signal of shape {arr.shape} does not match the "
                f"weight of shape {self.weight.shape}."
            )
        result = window_kernels.window_mean(arr, self.weight, self.size)
        if result is None:
            return self._scipy_average(arr)
        # The grown REVs, written at their pixels only; no buffer if none grows.
        if self.growth:
            where = np.zeros(arr.shape, dtype=bool)
            for size, indices in self.growth:
                where[indices] = True
                window_kernels.window_mean(
                    arr, self.weight, size, out=result, where=where
                )
                where[indices] = False
        result[self.zero_indices] = 0
        return result

    def _scipy_average(self, arr: np.ndarray) -> np.ndarray:
        """Volume averaging without numba (`_restore_single`), by scipy."""
        dtype = arr.dtype if arr.dtype in (np.float32, np.float64) else np.float64
        # The averages over the grown REVs first, at their pixels only (one full
        # filtered array at a time).
        grown = [
            self._clipped_mean(arr, size)[indices] for size, indices in self.growth
        ]
        result = self._clipped_mean(arr, self.size)
        for (_, indices), values in zip(self.growth, grown):
            result[indices] = values
        result[self.zero_indices] = 0
        return result.astype(dtype, copy=False)

    def _clipped_mean(self, arr: np.ndarray, size: int) -> np.ndarray:
        """Weighted mean over windows of `size` pixels clipped at the border (float64).

        Zeros outside the image (``mode="constant"``) add to neither sum; windows
        without weight give nan or inf (overwritten by the caller). Without a weight the
        sum is divided by the share of the window inside the image, per axis (the box
        filter is separable), so no array of ones is needed.

        """
        if self.weight is None:
            total = scipy.ndimage.uniform_filter(
                np.asarray(arr, dtype=np.float64), size=size, mode="constant"
            )
            for axis, length in enumerate(arr.shape):
                share = scipy.ndimage.uniform_filter1d(
                    np.ones(length), size=size, mode="constant"
                )
                total /= np.expand_dims(share, 1 - axis)
            return total
        weight = self.weight.astype(np.float64)
        total = scipy.ndimage.uniform_filter(
            np.multiply(arr, weight, dtype=np.float64), size=size, mode="constant"
        )
        norm = scipy.ndimage.uniform_filter(weight, size=size, mode="constant")
        with np.errstate(divide="ignore", invalid="ignore"):
            np.divide(total, norm, out=total)
        return total


def volume_average(
    img: darsia.Image, weight: darsia.Image, size: float
) -> darsia.Image:
    """Fast-access function for volume averaging.

    Note: For repeated calls, it is recommended to create a VolumeAveraging object.

    Parameters
    ----------
    img : Image
        Image.
    weight : Image
        Weight of the pixels in the average.
    size : float
        Size of the REV in length units.

    Returns
    -------
    Image
        Volume averaged image.
    """
    return VolumeAveraging(rev=REV(size=size, img=img), weight=weight)(img)


def label_boundary_mask(labels: darsia.Image, width: int) -> np.ndarray:
    """Pixels within `width` pixels of a label boundary, on both sides.

    Each label is eroded by a disk of radius `width`; the removed rim is marked. Where
    two labels meet, both rims are marked, so the band is about `2 * width` pixels wide.
    The frame border is not a boundary.

    Parameters
    ----------
    labels : darsia.Image
        Labels image.
    width : int
        Radius of the disk in pixels; 0 marks nothing.

    Returns
    -------
    np.ndarray
        Boolean array of the shape of the labels.

    """
    band = np.zeros(labels.img.shape[:2], dtype=bool)
    if width <= 0:
        return band
    structure = skimage.morphology.disk(width)
    for mask_img in darsia.Masks(labels):
        mask = mask_img.img
        eroded = ~scipy.ndimage.binary_dilation(~mask, structure=structure)
        band |= np.logical_and(mask, ~eroded)
    return band


def porosity_based_averaging(
    labels, porosity, ref_image, threshold=0.3, disk_size=5, rev_size=0.005
):
    """Custom (FFUM) averaging function that uses porosity in averaging.

    Porosity values below 0.3 are not considered in the averaging process.
    Layer boundaries in the labels image are deactivated in a copy of the porosity
    image; the given porosity image is not changed.

    Parameters
    ----------
    labels : darsia.Image
        Labels image containing the segmentation of the geometry.
    porosity : darsia.Image
        Image containing porosity values.
    ref_image : darsia.Image
        Reference image for the REV.

    Returns
    -------
    darsia.VolumeAveraging
        Volume averaging object that uses the porosity image.
    """
    # Deactivate grains and layer boundaries in a copy of the porosity image
    porosity = porosity.copy()
    porosity.img[porosity.img < threshold] = 0.0
    porosity.img[label_boundary_mask(labels, disk_size)] = 0.0

    # Porosity-based volume averaging object
    return darsia.VolumeAveraging(
        rev=darsia.REV(rev_size, ref_image),
        weight=porosity,
    )
