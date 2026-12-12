"""Base class of colour statistics; the model is in the Notes of `ColorStatistics`."""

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
    r"""Characteristic colours of a group of pixels and a score of colours against them.

    Notes
    -----
    A group :math:`G` is a set of pixels whose colours :math:`c_i \in \mathbb{R}^3`
    follow one distribution, e.g. one label in one patch (`PatchedColorStatistics`).
    A subclass defines

    - shared parameters :math:`\eta` (`fit_shared`), from all groups of a label;
    - group parameters :math:`\theta_G \in \mathbb{R}^P` (`fit`, `parameter_names`),
      a flat vector, so that it can be interpolated in space;
    - a score :math:`s(c; \theta, \eta) \in [0, 1]` (`evaluate`): 1 for a typical
      colour, 0 for a key colour (outlier) or beyond.

    The image porosity uses the score; :class:`~darsia.ColorStatisticsIlluminationCorrection`
    the median colours (and on request the channel quantiles or arm ends).

    **Median.** The subclasses centre a group at its marginal median
    :math:`m = (\operatorname{med}_i c_{i,r}, \operatorname{med}_i c_{i,g},
    \operatorname{med}_i c_{i,b})`: three 1-D medians, robust against outliers, but for
    a group of two colour populations possibly the colour of neither.

    **Equivariance.** Under a light :math:`c \mapsto D c`,
    :math:`D = \operatorname{diag}(L_r, L_g, L_b)`, per-channel statistics (medians,
    percentiles) follow exactly, :math:`m \mapsto D m`. Euclidean distances (arms,
    side, norm) follow only a grey light, :math:`D = \lambda I`, and then the score is
    unchanged; a coloured light stretches them unevenly and rotates a colour axis.
    Statistics used to estimate a coloured light must therefore be per channel.

    **Channel quantiles.** On request (`channel_quantiles` of the subclasses), the
    parameters end with per-channel quantiles :math:`q_\alpha = (P_\alpha c_r,
    P_\alpha c_g, P_\alpha c_b)`, three per level :math:`\alpha`. Like the median they
    follow a per-channel light exactly, but describe darker or brighter colours of the
    group (e.g. its grains). They do not enter the score.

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
