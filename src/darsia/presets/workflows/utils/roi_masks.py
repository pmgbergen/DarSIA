"""Boolean masks from named ROIs of the `[[roi]]` registry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import darsia
from darsia.utils.standard_images import roi_to_mask

if TYPE_CHECKING:
    from darsia.presets.workflows.config.roi_registry import RoiRegistry

GEOMETRIC_SHAPES = ("box", "polygon")
"""ROI shapes given by coordinates alone, without labels or facies."""


def geometric_keep_mask(
    image: darsia.Image,
    rois: list[str],
    no_rois: list[str],
    roi_registry: RoiRegistry | None,
    context: str,
) -> darsia.Image | None:
    """Pixels to keep: inside the union of `rois` (empty: everywhere), outside the
    union of `no_rois`.

    Geometry only (box and polygon ROIs): which areas, not which materials; materials
    are chosen by regions where a consumer has them.

    Parameters
    ----------
    image : darsia.Image
        Image giving the grid and the coordinate system (ROIs are physical).
    rois, no_rois : list of str
        Registry keys of box or polygon ROIs.
    roi_registry : RoiRegistry, optional
        Registry of the keys.
    context : str
        Config section, for the error messages.

    Returns
    -------
    darsia.Image or None
        Boolean mask on the grid of `image`; None if both lists are empty.

    Raises
    ------
    ValueError
        Without a registry, for other ROI shapes, or if no pixel is left.

    """
    if not rois and not no_rois:
        return None
    if roi_registry is None:
        raise ValueError(f"{context} rois/no_rois need the [[roi]] registry.")

    def union(keys: list[str]) -> np.ndarray:
        entries = roi_registry.resolve_rois(keys)
        other = [k for k, e in entries.items() if e.shape not in GEOMETRIC_SHAPES]
        if other:
            raise ValueError(
                f"{context} rois/no_rois take box or polygon ROIs, not {other} (label "
                "and facies exclusion: 'labels')."
            )
        geometry = [entry.roi for entry in entries.values()]
        return roi_to_mask(geometry, image, mode="voxels").img

    mask = darsia.ones_like(image, mode="voxels", dtype=bool)
    if rois:
        mask.img &= union(rois)
    if no_rois:
        mask.img &= ~union(no_rois)
    if not np.any(mask.img):
        raise ValueError(f"{context} rois/no_rois leave no pixel.")
    return mask
