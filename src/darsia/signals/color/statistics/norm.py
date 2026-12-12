"""Colour statistics by the distance from the median colour (direction-free)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.patches import Circle

from .base import (
    PAIRS,
    ColorStatistics,
    channel_quantiles,
    check_levels,
    linear_score,
    percentiles,
    quantile_names,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes


class NormStatistics(ColorStatistics):
    r"""Distance from the median colour.

    Notes
    -----
    Group parameters (`fit`): the median :math:`m` and the noise and key percentiles
    :math:`(\nu, \kappa)` of :math:`|c - m|`. Score (`evaluate`):
    :math:`s(c) = \sigma(|c - m|; \nu, \kappa)`, with the linear score :math:`\sigma`
    of `ArmStatistics`. The level sets are spheres: one scale in every direction, so for
    colours spread along one axis, colours off the axis are judged as leniently as
    those along it. Follows only a grey light (see `ColorStatistics`).

    """

    parameter_names = ("median_r", "median_g", "median_b", "noise", "key")

    def __init__(
        self,
        noise_percentile: float = 90.0,
        key_percentile: float = 99.5,
        channel_quantiles: tuple[float, ...] = (),
    ) -> None:
        """Choose the two percentiles of the distances.

        Parameters
        ----------
        noise_percentile : float
            Percentile of the distances below which a colour scores 1.
        key_percentile : float
            Percentile of the distances from which on a colour scores 0.
        channel_quantiles : tuple[float, ...]
            Levels (percent) of per-channel quantiles appended to the parameters
            (see `ColorStatistics`); default none.

        """
        self.noise_percentile = noise_percentile
        self.key_percentile = key_percentile
        self.channel_quantiles = check_levels(channel_quantiles)
        self.parameter_names = NormStatistics.parameter_names + quantile_names(
            self.channel_quantiles
        )

    def fit(self, colors: np.ndarray, shared: np.ndarray) -> np.ndarray:
        """Median colour and noise/key percentiles of the distances from it.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3) of one group.
        shared : np.ndarray
            Unused (empty).

        Returns
        -------
        np.ndarray
            Parameters (5 + 3L,), in the order of `parameter_names`.

        """
        median = np.median(colors, axis=0)
        distance = np.linalg.norm(colors - median, axis=1)
        p = (self.noise_percentile, self.key_percentile)
        return np.array(
            [
                *median,
                *percentiles(distance, *p),
                *channel_quantiles(colors, self.channel_quantiles),
            ]
        )

    def evaluate(
        self, colors: np.ndarray, params: np.ndarray, shared: np.ndarray
    ) -> np.ndarray:
        """Score colours by their distance from the median colour.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3).
        params : np.ndarray
            Parameters, constant (5,) or per colour (N, 5).
        shared : np.ndarray
            Unused (empty).

        Returns
        -------
        np.ndarray
            Values (N,) in [0, 1].

        """
        distance = np.linalg.norm(colors - params[..., 0:3], axis=1)
        return linear_score(distance, params[..., 3], params[..., 4])

    def plot_overlay(
        self,
        pairs: list[Axes],
        marginals: list[Axes],
        params: np.ndarray,
        shared: np.ndarray,
    ) -> None:
        r"""Draw the noise and key spheres, projected.

        A sphere of radius :math:`r` around the median projects exactly onto the disc
        of radius :math:`r` around the projected median: circles at
        :math:`r = \nu` (dashed) and :math:`\kappa` (dotted) in the colour planes, and
        the intervals :math:`m_c \pm \nu`, :math:`m_c \pm \kappa` on the channel axes.

        Parameters
        ----------
        pairs : list[Axes]
            Three axes, the colour planes of `PAIRS`.
        marginals : list[Axes]
            Three axes, the channels r, g, b.
        params : np.ndarray
            Parameters (5,) of the group.
        shared : np.ndarray
            Unused (empty).

        """
        median = params[0:3]
        spheres = ((params[3], "--", "noise"), (params[4], ":", "key"))
        for n, (ax, (i, j)) in enumerate(zip(pairs, PAIRS)):
            for r, style, name in spheres:
                circle = Circle(
                    (median[i], median[j]),
                    r,
                    fill=False,
                    ls=style,
                    color="C3",
                    label=name if n == 0 else None,
                )
                ax.add_patch(circle)
        for c, ax in enumerate(marginals):
            for r, style, _ in spheres:
                for sign in (-1, 1):
                    ax.axvline(median[c] + sign * r, color="C3", ls=style, lw=1.0)
