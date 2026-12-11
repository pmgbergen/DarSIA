"""Base class of colour statistics.

A colour statistic characterises the colours of a group of pixels (e.g. one facies in
one patch) by a few numbers, and scores colours against them: 1 for a typical colour,
0 for a key (outlier) colour. The numbers form a flat vector, so that they can be
interpolated in space (`PatchedColorStatistics`). The model and the formulas are in
the Notes of `ColorStatistics` and of its subclasses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

import darsia

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PAIRS = ((0, 1), (0, 2), (1, 2))
"""Channel pairs (r-g, r-b, g-b) of the colour planes in figures."""


class ColorStatistics(ABC):
    r"""Characteristic colours of a distribution and a score of colours against them.

    Two kinds of parameters:

    - shared parameters, fitted once on all groups together (e.g. a colour axis that
      must be the same everywhere);
    - parameters of one group (`parameter_names`), fitted per group with the shared
      ones fixed.

    Notes
    -----
    **Groups.** A group :math:`G` is a set of pixels whose colours
    :math:`c_i \in \mathbb{R}^3` are assumed to follow one distribution, e.g. the pixels
    of one facies in one patch of the image (`PatchedColorStatistics`). A subclass
    defines

    - shared parameters :math:`\eta` (`fit_shared`), from the groups
      :math:`G_1, \dots, G_J` of one label together;
    - group parameters :math:`\theta_G \in \mathbb{R}^P` (`fit`), from the colours
      :math:`\{c_i\}_{i \in G}` with :math:`\eta` fixed, a flat vector named by
      `parameter_names`;
    - a score :math:`s(c; \theta, \eta) \in [0, 1]` (`evaluate`): 1 for a colour
      typical of the group, 0 for a key colour (an outlier: a grain of another colour,
      a reflection) or beyond.

    Being a flat vector, :math:`\theta` can be interpolated in space, parameter by
    parameter, so that every pixel is scored with the parameters at its location.

    **Two uses.** The image porosity uses the score (``[image_porosity]``,
    ``method = "color_statistics"``). The colour-statistics illumination correction
    uses only the median colour of each group
    (:class:`~darsia.ColorStatisticsIlluminationCorrection`).

    **The median is per channel.** All subclasses here centre a group at its marginal
    (component-wise) median :math:`m = (\operatorname{med}_i c_{i,r},
    \operatorname{med}_i c_{i,g}, \operatorname{med}_i c_{i,b})`: three 1-D medians,
    not a 3-D location. It is robust against outliers and exactly equivariant under a
    light that multiplies each channel (below). It is not, in general, the colour of
    any pixel: for a group of two colour populations (two grain types, wet and dry
    sand, an object inside a facies) it can combine channels of both. The distances
    measured from it (arms, norm) are 3-D.

    **Equivariance under the light.** Let a light multiply each channel,
    :math:`c \mapsto D c` with :math:`D = \operatorname{diag}(L_r, L_g, L_b)`,
    :math:`L_c > 0`. Per-channel order statistics (medians, percentiles) follow
    exactly, :math:`m \mapsto D m`, for any :math:`D`. Euclidean distances follow only
    for a grey light, :math:`D = \lambda I`: then all distances scale by
    :math:`\lambda`, so noise and key distances scale alike and the score is unchanged.
    For a coloured light (:math:`L_r, L_g, L_b` not all equal), :math:`D` stretches
    the colour space unevenly: distances change by a factor between
    :math:`\min_c L_c` and :math:`\max_c L_c`, depending on the direction, and a
    colour axis rotates. Statistics used to estimate a coloured light must therefore
    be per channel.

    """

    parameter_names: tuple[str, ...] = ()
    """Names of the parameters of one group, in the order of the fitted vector."""

    @property
    def num_parameters(self) -> int:
        """Number of parameters of one group."""
        return len(self.parameter_names)

    def fit_shared(self, groups: list[np.ndarray]) -> np.ndarray:
        """Shared parameters of several groups of colours (default: none).

        Parameters
        ----------
        groups : list[np.ndarray]
            Colours (N_i, 3) of each group.

        Returns
        -------
        np.ndarray
            Shared parameters (S,).

        """
        return np.zeros(0)

    @abstractmethod
    def fit(self, colors: np.ndarray, shared: np.ndarray) -> np.ndarray:
        """Parameters of one group of colours.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3).
        shared : np.ndarray
            Shared parameters (`fit_shared`).

        Returns
        -------
        np.ndarray
            Parameters (P,), in the order of `parameter_names`.

        """

    @abstractmethod
    def evaluate(
        self, colors: np.ndarray, params: np.ndarray, shared: np.ndarray
    ) -> np.ndarray:
        """Score colours: 1 typical, 0 key colour or beyond.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3).
        params : np.ndarray
            Parameters, constant (P,) or per colour (N, P).
        shared : np.ndarray
            Shared parameters.

        Returns
        -------
        np.ndarray
            Values (N,) in [0, 1].

        """

    def plot_overlay(
        self,
        pairs: list[Axes],
        marginals: list[Axes],
        params: np.ndarray,
        shared: np.ndarray,
    ) -> None:
        """Draw the model of one group over its colours (default: nothing).

        Used by `PatchedColorStatistics.patch_figure`. Everything drawn is an
        orthogonal projection of the model in colour space: onto the colour planes
        of `PAIRS` and onto the channel axes.

        Parameters
        ----------
        pairs : list[Axes]
            Three axes, the colour planes of `PAIRS` (first channel horizontal).
        marginals : list[Axes]
            Three axes, the channels r, g, b (horizontal).
        params : np.ndarray
            Parameters (P,) of the group.
        shared : np.ndarray
            Shared parameters.

        """

    def __call__(
        self, image: darsia.Image, mask: np.ndarray | None = None
    ) -> darsia.Image:
        """Fit on the (masked) pixels of an image and score all its pixels.

        One set of parameters for the whole image; see `PatchedColorStatistics` for
        parameters varying in space.

        Parameters
        ----------
        image : darsia.Image
            Colour image.
        mask : np.ndarray, optional
            Pixels to fit on (default: all).

        Returns
        -------
        darsia.Image
            Values in [0, 1] (float32).

        """
        colors = image.img.reshape(-1, 3)
        sample = colors if mask is None else image.img[mask]
        shared = self.fit_shared([sample])
        params = self.fit(sample, shared)
        result = darsia.zeros_like(image, mode="voxels", dtype=np.float32)
        result.img[...] = self.evaluate(colors, params, shared).reshape(
            result.img.shape
        )
        return result


def linear_score(
    distance: np.ndarray, noise: np.ndarray, key: np.ndarray
) -> np.ndarray:
    """Linear score of distances: 1 up to `noise`, 0 from `key` on.

    A degenerate range (`key <= noise`, no outliers) scores 1 everywhere.

    Parameters
    ----------
    distance : np.ndarray
        Distances (N,).
    noise, key : np.ndarray
        Noise and key distance, scalars or (N,).

    Returns
    -------
    np.ndarray
        Values (N,) in [0, 1].

    """
    width = key - noise
    valid = width > 1e-12
    safe_width = np.where(valid, width, 1.0)
    value = 1.0 - np.clip((distance - noise) / safe_width, 0.0, 1.0)
    return np.where(valid, value, 1.0)


def percentiles(values: np.ndarray, noise: float, key: float) -> tuple[float, float]:
    """Noise and key percentile of values; (0, 0) for no values."""
    if values.size == 0:
        return 0.0, 0.0
    low, high = np.percentile(values, [noise, key])
    return float(low), float(high)
