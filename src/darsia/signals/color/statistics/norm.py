"""Colour statistics by the distance from the median colour (direction-free)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.patches import Circle

from .base import PAIRS, ColorStatistics, linear_score, percentiles

if TYPE_CHECKING:
    from matplotlib.axes import Axes


class NormStatistics(ColorStatistics):
    r"""Distance from the median colour.

    Per group: the median colour and the noise and key percentiles of the distances
    `|c - median|`. A colour scores 1 up to the noise distance, 0 from the key distance
    on, linearly between.

    Notes
    -----
    **Group parameters** (`fit`; no shared parameters). The marginal median :math:`m`
    of the group and the noise and key percentiles :math:`(\nu, \kappa)`
    (`noise_percentile`, `key_percentile`) of the Euclidean distances
    :math:`d = |c - m|`. Five parameters: :math:`\theta = (m, \nu, \kappa)`.

    **Score** (`evaluate`). :math:`s(c) = \sigma(|c - m|; \nu, \kappa)`, with the
    linear score :math:`\sigma(x; \nu, \kappa) = 1 - \operatorname{clip}\bigl((x -
    \nu)/(\kappa - \nu), 0, 1\bigr)` (1 everywhere if :math:`\kappa \le \nu`). The
    level sets are spheres around :math:`m`: one scale in every direction, so a
    facies whose colours spread mainly along one axis (`ArmStatistics`) flags colours
    off that axis already at small distances.

    **Equivariance.** Under a grey light :math:`c \mapsto \lambda c` the distances,
    :math:`\nu` and :math:`\kappa` scale by :math:`\lambda` and the score is
    unchanged. Under a coloured light the spheres become ellipsoids and the
    percentiles change by a factor between the smallest and the largest channel gain;
    only the median follows exactly (see `ColorStatistics`).

    """

    parameter_names = ("median_r", "median_g", "median_b", "noise", "key")

    def __init__(
        self, noise_percentile: float = 90.0, key_percentile: float = 99.5
    ) -> None:
        """Choose the two percentiles of the distances.

        Parameters
        ----------
        noise_percentile : float
            Percentile of the distances below which a colour scores 1.
        key_percentile : float
            Percentile of the distances from which on a colour scores 0.

        """
        self.noise_percentile = noise_percentile
        self.key_percentile = key_percentile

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
            Parameters (5,), in the order of `parameter_names`.

        """
        median = np.median(colors, axis=0)
        distance = np.linalg.norm(colors - median, axis=1)
        p = (self.noise_percentile, self.key_percentile)
        return np.array([*median, *percentiles(distance, *p)])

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
