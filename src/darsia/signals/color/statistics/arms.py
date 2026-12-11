"""Colour statistics with a dark and a bright arm along the main colour axis.

Under linear colour mixing, a pixel covering pore space and some grain lies on the line
from the typical colour to the grain colour, at the grain fraction. Along the main
colour axis of a facies (mostly brightness), darker colours lie on the dark arm (dark
grains) and brighter ones on the bright arm (bright grains, reflections). The distance
off the axis (side) catches grains of another hue.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import PAIRS, ColorStatistics, linear_score, percentiles

if TYPE_CHECKING:
    from matplotlib.axes import Axes


class ArmStatistics(ColorStatistics):
    r"""Dark arm, bright arm and side distance around the median colour.

    Shared parameter: the main axis `a` of the colours relative to their group median
    (oriented so that `t = (c - median) . a > 0` is brighter). Per group: the median
    colour and, for the dark arm (`-t`, t < 0), the bright arm (`t`, t > 0) and the side
    distance (`|r - t a|`), the noise and key percentiles. A colour scores 1 up to the
    noise distance, 0 from the key distance on, linearly between; the score is the
    minimum of the switched-on terms.

    Notes
    -----
    **Physics.** Under linear colour mixing, a pixel with grain fraction
    :math:`\varphi` has the colour :math:`(1 - \varphi)\, m + \varphi\, g`, on the
    segment from the typical colour :math:`m` of its facies to the grain colour
    :math:`g`. Most grains differ from the pore space mainly in brightness, so the
    colours of a facies spread along one main axis: dark grains on the dark arm,
    bright grains and reflections on the bright arm. Grains of another hue leave the
    axis sideways.

    **Shared parameter: the main axis** (`fit_shared`, per label). From each group
    :math:`G_j` of the label take a sample of colours and subtract the group median
    :math:`m_j`, which removes what varies between patches (light, colour trends):
    :math:`r_i = c_i - m_{j(i)}`. With :math:`\bar r` the mean of the pooled
    :math:`r_i`,

    .. math::

        a = \operatorname*{arg\,max}_{|v| = 1} \sum_i \bigl((r_i - \bar r) \cdot
        v\bigr)^2 ,

    the first right singular vector of the centred matrix of the :math:`r_i` (the
    first principal component), with the sign chosen so that :math:`\sum_c a_c \ge 0`:
    for an axis that is mostly brightness, :math:`t > 0` is brighter. One axis for the
    whole label, so that the arms mean the same in every patch and the parameters can
    be interpolated.

    **Group parameters** (`fit`). The marginal median :math:`m` of the group and, with

    .. math::

        t = (c - m) \cdot a, \qquad d = \bigl|c - m - t\, a\bigr| ,

    the noise and key percentiles :math:`(\nu, \kappa)` (`noise_percentile`,
    `key_percentile`) of three distances: the dark arm :math:`\{-t : t < 0\}`, the
    bright arm :math:`\{t : t > 0\}` and the side distance :math:`\{d\}`. An arm
    without colours gets :math:`(0, 0)`. Nine parameters:
    :math:`\theta = (m, \nu_{dark}, \kappa_{dark}, \nu_{bright}, \kappa_{bright},
    \nu_{side}, \kappa_{side})`.

    **Score** (`evaluate`). With the linear score :math:`\sigma(x; \nu, \kappa) = 1 -
    \operatorname{clip}\bigl((x - \nu)/(\kappa - \nu), 0, 1\bigr)` (1 everywhere if
    :math:`\kappa \le \nu`),

    .. math::

        s(c) = \min\Bigl(\sigma_{arm}(t),\; \sigma(d; \nu_{side}, \kappa_{side})\Bigr),
        \qquad \sigma_{arm}(t) = \begin{cases}
        \sigma(-t; \nu_{dark}, \kappa_{dark}) & t < 0, \\
        \sigma(t; \nu_{bright}, \kappa_{bright}) & t \ge 0,
        \end{cases}

    where a switched-off term (`dark`, `bright`, `side`) counts as 1.

    **Equivariance.** Under a grey light :math:`c \mapsto \lambda c`, also one varying
    between patches, the axis stays (if all patches share the same spread, the pooled
    spread is a positive multiple of it), all distances scale by :math:`\lambda` and
    the score is unchanged. Under a coloured light the axis rotates and the distances
    stretch unevenly; only the median follows exactly (see `ColorStatistics`).

    """

    parameter_names = (
        "median_r",
        "median_g",
        "median_b",
        "noise_dark",
        "key_dark",
        "noise_bright",
        "key_bright",
        "noise_side",
        "key_side",
    )

    def __init__(
        self,
        dark: bool = True,
        bright: bool = True,
        side: bool = True,
        noise_percentile: float = 90.0,
        key_percentile: float = 99.5,
    ) -> None:
        """Choose the terms of the score and the two percentiles.

        Parameters
        ----------
        dark, bright, side : bool
            Whether the dark arm, the bright arm and the side distance count.
        noise_percentile : float
            Percentile of the distances below which a colour scores 1.
        key_percentile : float
            Percentile of the distances from which on a colour scores 0.

        """
        if not (dark or bright or side):
            raise ValueError("ArmStatistics needs at least one of dark, bright, side.")
        self.dark = dark
        self.bright = bright
        self.side = side
        self.noise_percentile = noise_percentile
        self.key_percentile = key_percentile

    def fit_shared(self, groups: list[np.ndarray]) -> np.ndarray:
        """Main axis of the colours relative to their group medians (SVD).

        Parameters
        ----------
        groups : list[np.ndarray]
            Colours (N_i, 3) of each group; empty groups are skipped.

        Returns
        -------
        np.ndarray
            Unit axis (3,), oriented so that its components sum to at least 0.

        """
        relative = np.concatenate(
            [g - np.median(g, axis=0) for g in groups if len(g) > 0]
        )
        _, _, vt = np.linalg.svd(relative - relative.mean(axis=0), full_matrices=False)
        axis = vt[0]
        return axis if axis.sum() >= 0 else -axis

    def _coordinates(
        self, colors: np.ndarray, median: np.ndarray, axis: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Position `t` along the axis and side distance `d` relative to the median."""
        relative = colors - median
        t = relative @ axis
        d = np.linalg.norm(relative - t[:, None] * axis, axis=1)
        return t, d

    def fit(self, colors: np.ndarray, shared: np.ndarray) -> np.ndarray:
        """Median colour and noise/key percentiles of the arms and the side distance.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3) of one group.
        shared : np.ndarray
            Main axis (3,) of the label (`fit_shared`).

        Returns
        -------
        np.ndarray
            Parameters (9,), in the order of `parameter_names`.

        """
        median = np.median(colors, axis=0)
        t, d = self._coordinates(colors, median, shared)
        p = (self.noise_percentile, self.key_percentile)
        return np.array(
            [
                *median,
                *percentiles(-t[t < 0], *p),
                *percentiles(t[t > 0], *p),
                *percentiles(d, *p),
            ]
        )

    def evaluate(
        self, colors: np.ndarray, params: np.ndarray, shared: np.ndarray
    ) -> np.ndarray:
        """Score colours: the minimum of the switched-on arm and side scores.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3).
        params : np.ndarray
            Parameters, constant (9,) or per colour (N, 9).
        shared : np.ndarray
            Main axis (3,).

        Returns
        -------
        np.ndarray
            Values (N,) in [0, 1].

        """
        t, d = self._coordinates(colors, params[..., 0:3], shared)
        ones = np.ones(len(colors))
        dark = linear_score(-t, params[..., 3], params[..., 4]) if self.dark else ones
        bright = (
            linear_score(t, params[..., 5], params[..., 6]) if self.bright else ones
        )
        arm = np.where(t < 0, dark, bright)
        if not self.side:
            return arm
        return np.minimum(arm, linear_score(d, params[..., 7], params[..., 8]))

    def plot_overlay(
        self,
        pairs: list[Axes],
        marginals: list[Axes],
        params: np.ndarray,
        shared: np.ndarray,
    ) -> None:
        r"""Draw the arms and the side distances, projected.

        In a colour plane, the axis segment :math:`m + t a`,
        :math:`t \in [-\kappa_\text{dark}, \kappa_\text{bright}]`, with dots at the
        noise and crosses at the key distances of the arms. The side distances bound
        the cylinder :math:`\{d \le r\}` around the axis; its projection is exactly the
        strip of half-width :math:`r` around the projected axis, drawn by lines at
        :math:`r = \nu_\text{side}` (dashed) and :math:`\kappa_\text{side}` (dotted).
        On a channel axis :math:`c`, the noise (dashed) and key (dotted) points of the
        arms project to :math:`m_c + t a_c`.

        Parameters
        ----------
        pairs : list[Axes]
            Three axes, the colour planes of `PAIRS`.
        marginals : list[Axes]
            Three axes, the channels r, g, b.
        params : np.ndarray
            Parameters (9,) of the group.
        shared : np.ndarray
            Main axis (3,).

        """
        median, axis = params[0:3], shared
        t_noise = np.array([-params[3], params[5]])  # noise_dark, noise_bright
        t_key = np.array([-params[4], params[6]])  # key_dark, key_bright
        sides = ((params[7], "--", "noise side"), (params[8], ":", "key side"))
        for n, (ax, (i, j)) in enumerate(zip(pairs, PAIRS)):
            m, a = median[[i, j]], axis[[i, j]]
            noise, key = m + t_noise[:, None] * a, m + t_key[:, None] * a
            ax.plot(*key.T, color="C3", lw=1.2, label="axis" if n == 0 else None)
            ax.plot(*noise.T, "o", color="C3", ms=4, label="noise" if n == 0 else None)
            ax.plot(*key.T, "x", color="C3", ms=6, label="key" if n == 0 else None)
            length = np.linalg.norm(a)
            if length < 1e-6:
                continue  # axis normal to the plane: no strip
            normal = np.array([-a[1], a[0]]) / length
            for r, style, name in sides:
                for sign in (-1, 1):
                    line = key + sign * r * normal
                    label = name if n == 0 and sign == 1 else None
                    ax.plot(*line.T, style, color="C1", lw=1.0, label=label)
        for c, ax in enumerate(marginals):
            for t in t_noise:
                ax.axvline(median[c] + t * axis[c], color="C3", ls="--", lw=1.0)
            for t in t_key:
                ax.axvline(median[c] + t * axis[c], color="C3", ls=":", lw=1.0)
