"""Module with tools for volume averaging."""

import logging
from typing import Optional, Union, overload

import numpy as np
import scipy.ndimage
import skimage

import darsia

logger = logging.getLogger(__name__)


class REV:
    """Class defining an representative elementary volume."""

    def __init__(self, size: Union[float, tuple[float]], img: darsia.Image) -> None:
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


class VolumeAveraging:
    """Average a field over representative elementary volumes (:class:`REV`).

    Each pixel gets the mean of the field over the REV around it, weighted by the mask:
    ``sum(mask * field) / sum(mask)`` over the window. Where the window holds no weight
    (a hole larger than the REV), the REV doubles there until it does, at most
    `max_doublings` times; pixels still without weight get 0.

    """

    def __init__(
        self,
        rev: REV,
        mask: darsia.Image,
        labels: Optional[darsia.Image] = None,
        max_doublings: int = 4,
    ) -> None:
        """Set up the volume averaging.

        Parameters
        ----------
        rev : REV
            Representative elementary volume.
        mask : Image
            Mask.
        labels : Image
            Labels; activating heterogeneous analysis, if not None.
        max_doublings : int
            How often the REV may double where its window holds no weight; 0 keeps the
            REV everywhere (such pixels get 0).
        """
        self.rev_size = rev.size
        """Size of the REV."""
        self.mask = mask
        """Mask."""
        self.labels = labels
        """Labels."""
        weight = self.mask.astype(float).img
        self.mean_pore_volume = self._heterogeneous_uniform_filter(weight)
        """Mean pore volume."""
        tol = 1e-12
        empty = self.mean_pore_volume < tol
        num_empty = int(np.count_nonzero(empty))

        # Where the window holds no weight, double it until it does.
        self.growth: list[tuple[int, tuple[np.ndarray, ...], np.ndarray]] = []
        """Per doubling of the REV: its size, the pixels it fills, and their mean
        weights."""
        size = self.rev_size
        for _ in range(max_doublings):
            if not empty.any():
                break
            size *= 2
            indices = np.nonzero(empty)
            mean_weight = self._heterogeneous_uniform_filter(weight, size)[indices]
            filled = mean_weight >= tol
            filled_indices = tuple(index[filled] for index in indices)
            self.growth.append((size, filled_indices, mean_weight[filled]))
            empty[filled_indices] = False
        self.zero_indices = np.nonzero(empty)
        """Pixels without weight in the largest REV; they get 0."""

        # User output
        logger.info(
            f"Volume averaging: {num_empty} pixels without weight in the REV "
            f"({self.rev_size} px); filled by doubling the REV: "
            f"{[len(indices[0]) for _, indices, _ in self.growth]}; left at 0: "
            f"{len(self.zero_indices[0])}"
        )

    @overload  # type: ignore [override]
    def __call__(self, img: np.ndarray) -> np.ndarray: ...

    @overload  # type: ignore [override]
    def __call__(self, img: darsia.Image) -> darsia.Image: ...

    def __call__(
        self, img: Union[np.ndarray, darsia.Image]
    ) -> Union[np.ndarray, darsia.Image]:
        """Application of volume averaging.

        Parameters
        ----------
        img : np.ndarray or Image
            Image.

        Returns
        -------
        np.ndarray or Image
            Volume averaged image (same type as input).
        """
        if isinstance(img, np.ndarray):
            return self._average_array(img)
        elif isinstance(img, darsia.Image):
            result = img.copy()
            result.img = self._average_array(img.img)
            return result

    def _average_array(self, arr: np.ndarray) -> np.ndarray:
        """Application of volume averaging to numpy array.

        Apply averaging to each channel of a 3D array.

        Parameters
        ----------
        arr : np.ndarray
            Array.

        Returns
        -------
        np.ndarray
            Volume averaged array.
        """
        if arr.ndim == 2:
            return self._average_array_single(arr)
        elif arr.ndim == 3:
            return np.stack(
                [self._average_array_single(arr[..., i]) for i in range(arr.shape[-1])],
                axis=-1,
            )
        else:
            raise ValueError("Only 2D and 3D arrays are supported.")

    def _average_array_single(self, arr: np.ndarray) -> np.ndarray:
        """Application of volume averaging to two-dimensional numpy array.

        Parameters
        ----------
        arr : np.ndarray
            Two-dimensional array.

        Returns
        -------
        np.ndarray
            Two-dimensional volume averaged array.
        """
        masked_data = np.multiply(arr, self.mask.img)
        # The averages over the grown REVs first, at their pixels only (one full
        # filtered array at a time).
        grown = [
            self._heterogeneous_uniform_filter(masked_data, size)[indices] / mean_weight
            for size, indices, mean_weight in self.growth
        ]
        result = self._heterogeneous_uniform_filter(masked_data)
        del masked_data
        # Pixels without weight in the REV are overwritten below.
        with np.errstate(divide="ignore", invalid="ignore"):
            if result.dtype == np.result_type(result, self.mean_pore_volume):
                np.divide(result, self.mean_pore_volume, out=result)
            else:
                result = np.divide(result, self.mean_pore_volume)
        for (_, indices, _), values in zip(self.growth, grown):
            result[indices] = values
        result[self.zero_indices] = 0
        return result

    def _heterogeneous_uniform_filter(
        self, data: np.ndarray, size: Optional[int] = None
    ) -> np.ndarray:
        """Application of a uniform filter to heterogeneous data.

        Parameters
        ----------
        data : np.ndarray
            Data.
        size : int, optional
            Size of the window in pixels; the REV size by default.

        Returns
        -------
        np.ndarray
            Filtered data.
        """
        if self.labels is None:
            return scipy.ndimage.uniform_filter(data, size=size or self.rev_size)
        else:
            raise NotImplementedError("Heterogeneous analysis is not yet implemented.")


def volume_average(img: darsia.Image, mask: darsia.Image, size: float) -> darsia.Image:
    """Fast-access function for volume averaging.

    Note: For repeated calls, it is recommended to create a VolumeAveraging object.

    Parameters
    ----------
    img : Image
        Image.
    mask : Image
        Mask.
    size : float
        Size of the REV in length units.

    Returns
    -------
    Image
        Volume averaged image.
    """
    return VolumeAveraging(rev=REV(size=size, img=img), mask=mask)(img)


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
        mask=porosity,
    )
