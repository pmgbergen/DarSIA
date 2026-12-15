"""Base class of colour statistics; the families are in the Notes of `ColorStatistics`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PAIRS = ((0, 1), (0, 2), (1, 2))
"""Channel pairs (r-g, r-b, g-b) of the colour planes in figures."""


class ColorStatistics(ABC):
    r"""Parameters of a group of pixel colours; base of the three families.

    Notes
    -----
    A group :math:`G` is a set of pixels whose colours :math:`c_i \in \mathbb{R}^3`
    follow one distribution, e.g. one label in one patch (`PatchwiseColorStatistics`).
    A subclass defines

    - shared parameters :math:`\eta` (`fit_shared`), from all groups of a label;
    - group parameters :math:`\theta_G \in \mathbb{R}^P` (`fit`, `parameter_names`),
      a flat vector, so that it can be interpolated in space.

    **Families.** How a colour distribution is analysed decides how its parameters
    follow a light :math:`c \mapsto D c`, :math:`D = \operatorname{diag}(L_r, L_g,
    L_b)`, and so what they are used for:

    - *marginal*: per-channel 1-D statistics (medians, quantiles). They keep their
      order under a positive gain and follow a coloured light exactly,
      :math:`q \mapsto D q`: the basis to estimate the light
      (:class:`~darsia.ColorStatisticsIlluminationCorrection`);
    - *scalar* (`ScalarColorStatistics`): colours condensed to a distance from a
      typical colour, scored in [0, 1] (image porosity). Euclidean distances follow
      only a grey light, :math:`D = \lambda I`; a coloured light stretches them
      unevenly and rotates a colour axis;
    - *joint*: structures in 3-D colour space (a principal axis, histograms, colour
      paths), coupling hue and brightness; they rotate under a coloured light.

    Statistics used to estimate a coloured light must therefore be marginal.

    **Median.** The subclasses centre a group at its marginal median
    :math:`m = (\operatorname{med}_i c_{i,r}, \operatorname{med}_i c_{i,g},
    \operatorname{med}_i c_{i,b})`: three 1-D medians, robust against outliers, but for
    a group of two colour populations possibly the colour of neither.

    **Channel quantiles.** On request (`channel_quantiles` of the subclasses), the
    parameters end with per-channel quantiles :math:`q_\alpha = (P_\alpha c_r,
    P_\alpha c_g, P_\alpha c_b)`, three per level :math:`\alpha`. Like the median they
    follow a per-channel light exactly, but describe darker or brighter colours of the
    group (e.g. its grains). They do not enter a score.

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

    def plot_overlay(
        self,
        pairs: list[Axes],
        marginals: list[Axes],
        params: np.ndarray,
        shared: np.ndarray,
    ) -> None:
        """Draw the model of one group over its colours (default: nothing).

        Used by `PatchwiseColorStatistics.patch_figure`. Everything drawn is an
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


def check_levels(levels: tuple[float, ...]) -> tuple[float, ...]:
    """Quantile levels (percent) as floats in (0, 100), without duplicates."""
    levels = tuple(float(level) for level in levels)
    if any(not 0 < level < 100 for level in levels) or len(set(levels)) < len(levels):
        raise ValueError(
            f"Quantile levels must be distinct and in (0, 100), got {levels}."
        )
    return levels


def quantile_names(levels: tuple[float, ...]) -> tuple[str, ...]:
    """Parameter names of per-channel quantiles, e.g. ``q10_r, q10_g, q10_b``."""
    return tuple(f"q{level:g}_{channel}" for level in levels for channel in "rgb")


def channel_quantiles(colors: np.ndarray, levels: tuple[float, ...]) -> np.ndarray:
    """Per-channel quantiles (3L,) of colours (N, 3), level by level; empty for none."""
    if not levels:
        return np.zeros(0)
    return np.percentile(colors, levels, axis=0).ravel()
