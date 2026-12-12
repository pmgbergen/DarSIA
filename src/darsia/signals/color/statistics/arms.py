"""Colour statistics with a dark and a bright arm along the main colour axis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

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


class ArmStatistics(ColorStatistics):
    r"""Dark arm, bright arm and side distance around the median colour.

    Notes
    -----
    Under linear colour mixing a pixel with grain fraction :math:`\varphi` has the
    colour :math:`(1 - \varphi)\, m + \varphi\, g`. Grains differ from the typical
    colour :math:`m` mostly in brightness, so the colours of a facies spread along one
    main axis: dark grains on the dark arm, bright grains and reflections on the bright
    arm; grains of another hue leave the axis sideways.

    **Shared axis** (`fit_shared`, per label). With :math:`r_i = c_i - m_{j(i)}` the
    colours relative to their group medians, pooled over the groups and centred,
    :math:`a` is their first principal component (first right singular vector),
    oriented so that :math:`\sum_c a_c \ge 0` (:math:`t > 0` is brighter).

    **Group parameters** (`fit`). The median :math:`m` and, with

    .. math::

        t = (c - m) \cdot a, \qquad d = \bigl|c - m - t\, a\bigr| ,

    the noise and key percentiles :math:`(\nu, \kappa)` of the dark arm
    :math:`\{-t : t < 0\}`, the bright arm :math:`\{t : t > 0\}` and the side
    distance :math:`\{d\}`: nine parameters.

    **Score** (`evaluate`). With :math:`\sigma(x; \nu, \kappa) = 1 -
    \operatorname{clip}\bigl((x - \nu)/(\kappa - \nu), 0, 1\bigr)`,

    .. math::

        s(c) = \min\Bigl(\sigma_{arm}(t),\; \sigma(d; \nu_{side}, \kappa_{side})\Bigr),
        \qquad \sigma_{arm}(t) = \begin{cases}
        \sigma(-t; \nu_{dark}, \kappa_{dark}) & t < 0, \\
        \sigma(t; \nu_{bright}, \kappa_{bright}) & t \ge 0,
        \end{cases}

    where a switched-off term counts as 1. Under a coloured light the axis rotates and
    the score changes (see `ColorStatistics`).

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
        channel_quantiles: tuple[float, ...] = (),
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
        channel_quantiles : tuple[float, ...]
            Levels (percent) of per-channel quantiles appended to the parameters
            (see `ColorStatistics`); default none.

        """
        if not (dark or bright or side):
            raise ValueError("ArmStatistics needs at least one of dark, bright, side.")
        self.dark = dark
        self.bright = bright
        self.side = side
        self.noise_percentile = noise_percentile
        self.key_percentile = key_percentile
        self.channel_quantiles = check_levels(channel_quantiles)
        self.parameter_names = ArmStatistics.parameter_names + quantile_names(
            self.channel_quantiles
        )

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
            Parameters (9 + 3L,), in the order of `parameter_names`.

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
                *channel_quantiles(colors, self.channel_quantiles),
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
