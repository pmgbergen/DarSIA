"""Utilities for loading images with optional caching in preset workflows."""

from __future__ import annotations

import logging
from os.path import commonpath
from pathlib import Path
from typing import TYPE_CHECKING

import darsia

if TYPE_CHECKING:
    from darsia.presets.workflows.rig import Rig

logger = logging.getLogger(__name__)


def load_images_with_cache(
    rig: Rig,
    paths: list[Path],
    use_cache: bool,
    cache_dir: Path | None,
    native: bool = False,
) -> list[darsia.Image]:
    """Load a list of images, using an `.npz` disk cache when requested.

    For each path *p* in *paths*:

    * If *use_cache* is ``True`` and *cache_dir* is not ``None``:

      - If the cache file corresponding to the image path exists (preserving
        relative subfolder structure under ``cache_dir``), the image is loaded
        from that file via :func:`darsia.imread`.
      - Otherwise the image is read through *rig* and immediately saved to
        the cache path.

    * If *use_cache* is ``False`` (or *cache_dir* is ``None``), the image is
      always read directly through *rig*.

    Images that cannot be read (e.g. the drift correction cannot align them with the
    baseline) are skipped with a warning, as in the analysis workflows. If no image
    can be read, the first error is raised again.

    Parameters
    ----------
    rig : Rig
        Rig reading the images (``Rig.read``).
    paths : list[Path]
        Ordered list of image paths to load.
    use_cache : bool
        Whether to use on-disk caching.
    cache_dir : Path | None
        Directory that holds (or will hold) the cached ``.npz`` files.
        Ignored when *use_cache* is ``False``.
    native : bool
        Keep the data type resulting from the corrections instead of converting to
        float (see ``Rig.read``), to hold many images with less memory. Only
        without caching: cached images are float, as other workflows expect them.

    Returns
    -------
        Ordered list of loaded :class:`darsia.Image` objects, without the skipped
        ones.

    Raises
    ------
    Exception
        The first read error, if every image failed.
    """
    images: list[darsia.Image] = []
    skipped: list[str] = []
    first_error: Exception | None = None
    resolved_paths = [path.resolve() for path in paths]
    if resolved_paths:
        try:
            common_root = Path(commonpath([str(path) for path in resolved_paths]))
        except ValueError:
            common_root = None
    else:
        common_root = None
    for p in paths:
        if use_cache and cache_dir is not None:
            resolved = p.resolve()
            if common_root is not None:
                try:
                    relative = resolved.relative_to(common_root)
                except ValueError:
                    relative = Path(resolved.name)
            else:
                relative = Path(resolved.name)
            cache_path = cache_dir / relative.with_suffix(".npz")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if use_cache and cache_dir is not None:
                if cache_path.exists():
                    image = darsia.imread(cache_path)
                else:
                    image = rig.read(p)
                    image.save(cache_path)
            else:
                image = rig.read(p, native=native)
        except Exception as e:
            logger.warning(
                f"Skipping image '{p}', it cannot be read: {e!r}", exc_info=True
            )
            skipped.append(p.name)
            first_error = first_error or e
            continue
        images.append(image)
    if skipped:
        if not images:
            raise first_error
        logger.warning(
            f"Skipped {len(skipped)} of {len(paths)} images: {', '.join(skipped)}"
        )
    return images
