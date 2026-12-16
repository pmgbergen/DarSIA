"""Scalar colour statistics: colours condensed to distances from a typical colour."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.patches import Circle

from .base import PAIRS, ColorStatistics, ParameterLayout, linear_score, percentiles
from .marginal import channel_quantiles, check_levels, quantile_fields

if TYPE_CHECKING:
    from matplotlib.axes import Axes


class ScalarColorStatistics(ColorStatistics):
    r"""Colour statistics scoring colours by distances from a typical colour.

    Notes
    -----
    Besides the parameters (`ColorStatistics`), a subclass defines a score
    :math:`s(c; \theta, \eta) \in [0, 1]` (`evaluate`): 1 for a typical colour, 0 for a
    key colour (outlier) or beyond. The image porosity uses the score.

    The distances are measured from a centre, the median colour :math:`m`: the
    `layout` of a subclass has the color field ``median``, read by `median`.

    """

    def median(self, params: np.ndarray) -> np.ndarray:
        """The median colour, read from fitted parameters.

        Parameters
        ----------
        params : np.ndarray
            Parameters (P, ...), e.g. one group (P,) or a grid of patches (P, R, C).

        Returns
        -------
        np.ndarray
            Colours (3, ...): the channels r, g, b of the median (a view of `params`).

        """
        return self.layout.get(params, "median")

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


class AxialDistance(ScalarColorStatistics):
    r"""Distances along and off the main colour axis, darker and brighter separately.

    Notes
    -----
    Under linear colour mixing a pixel with grain fraction :math:`\varphi` has the
    colour :math:`(1 - \varphi)\, m + \varphi\, g`. Grains differ from the typical
    colour :math:`m` mostly in brightness, so the colours of a facies spread along one
    main axis: dark grains towards the darker side, bright grains and reflections
    towards the brighter side; grains of another hue leave the axis.

    **Shared axis** (`fit_shared`, per label). With :math:`r_i = c_i - m_{j(i)}` the
    colours relative to their group medians, pooled over the groups and centred,
    :math:`a` is their first principal component (first right singular vector),
    oriented so that :math:`\sum_c a_c \ge 0` (:math:`t > 0` is brighter).

    **Group parameters** (`fit`). The median :math:`m` and, with

    .. math::

        t = (c - m) \cdot a, \qquad d = \bigl|c - m - t\, a\bigr| ,

    the noise and key percentiles :math:`(\nu, \kappa)` of the distances along the
    axis on the dark side :math:`\{-t : t < 0\}` and on the bright side
    :math:`\{t : t > 0\}`, and of the distance off the axis :math:`\{d\}`: nine
    parameters.

    **Score** (`evaluate`). With :math:`\sigma(x; \nu, \kappa) = 1 -
    \operatorname{clip}\bigl((x - \nu)/(\kappa - \nu), 0, 1\bigr)`,

    .. math::

        s(c) = \min\Bigl(\sigma_{axis}(t),\; \sigma(d; \nu_{side}, \kappa_{side})\Bigr),
        \qquad \sigma_{axis}(t) = \begin{cases}
        \sigma(-t; \nu_{dark}, \kappa_{dark}) & t < 0, \\
        \sigma(t; \nu_{bright}, \kappa_{bright}) & t \ge 0,
        \end{cases}

    where a switched-off term counts as 1. Under a coloured light the axis rotates and
    the score changes (see `ColorStatistics`).

    """

    layout = ParameterLayout(
        (
            ("median", 3),
            ("noise_dark", 1),
            ("key_dark", 1),
            ("noise_bright", 1),
            ("key_bright", 1),
            ("noise_side", 1),
            ("key_side", 1),
        )
    )

    _SIGNS = {
        "noise_dark": -1.0,
        "noise_bright": 1.0,
        "key_dark": -1.0,
        "key_bright": 1.0,
    }
    ENDS = tuple(_SIGNS)
    """Points on the axis (`axis_point`): the noise and key distances on each side."""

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
            Whether the distance along the axis on the dark side, on the bright side
            and the distance off the axis count.
        noise_percentile : float
            Percentile of the distances below which a colour scores 1.
        key_percentile : float
            Percentile of the distances from which on a colour scores 0.
        channel_quantiles : tuple[float, ...]
            Levels (percent) of per-channel quantiles appended to the parameters
            (see `ColorStatistics`); default none.

        """
        if not (dark or bright or side):
            raise ValueError("AxialDistance needs at least one of dark, bright, side.")
        self.dark = dark
        self.bright = bright
        self.side = side
        self.noise_percentile = noise_percentile
        self.key_percentile = key_percentile
        self.channel_quantiles = check_levels(channel_quantiles)
        self.layout = ParameterLayout(
            AxialDistance.layout.fields + quantile_fields(self.channel_quantiles)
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

    def axis_point(self, params: np.ndarray, axis: np.ndarray, end: str) -> np.ndarray:
        r"""A point on the axis, read from fitted parameters.

        :math:`m - \nu_{dark} a` for ``"noise_dark"``, :math:`m + \kappa_{bright} a` for
        ``"key_bright"``, etc.

        Parameters
        ----------
        params : np.ndarray
            Parameters (P, ...), e.g. one group (P,) or a grid of patches (P, R, C).
        axis : np.ndarray
            Main axis (3,) of the label (`fit_shared`).
        end : str
            One of `ENDS`.

        Returns
        -------
        np.ndarray
            Colours (3, ...).

        Raises
        ------
        ValueError
            If `end` is not one of `ENDS`.

        """
        if end not in self._SIGNS:
            raise ValueError(f"Axis ends must be among {self.ENDS}, got {end!r}.")
        axis = np.reshape(axis, (3,) + (1,) * (params.ndim - 1))
        distance = self.layout.get(params, end)
        return self.median(params) + self._SIGNS[end] * distance * axis

    def _coordinates(
        self, colors: np.ndarray, median: np.ndarray, axis: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Position `t` along the axis and distance `d` off it, relative to the median."""
        relative = colors - median
        t = relative @ axis
        d = np.linalg.norm(relative - t[:, None] * axis, axis=1)
        return t, d

    def fit(self, colors: np.ndarray, shared: np.ndarray) -> np.ndarray:
        """Median colour and noise/key percentiles of the distances along and off the axis.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3) of one group.
        shared : np.ndarray
            Main axis (3,) of the label (`fit_shared`).

        Returns
        -------
        np.ndarray
            Parameters (9 + 3L,), packed by `layout`.

        """
        median = np.median(colors, axis=0)
        t, d = self._coordinates(colors, median, shared)
        p = (self.noise_percentile, self.key_percentile)
        noise_dark, key_dark = percentiles(-t[t < 0], *p)
        noise_bright, key_bright = percentiles(t[t > 0], *p)
        noise_side, key_side = percentiles(d, *p)
        return self.layout.pack(
            median=median,
            noise_dark=noise_dark,
            key_dark=key_dark,
            noise_bright=noise_bright,
            key_bright=key_bright,
            noise_side=noise_side,
            key_side=key_side,
            **channel_quantiles(colors, self.channel_quantiles),
        )

    def evaluate(
        self, colors: np.ndarray, params: np.ndarray, shared: np.ndarray
    ) -> np.ndarray:
        """Score colours: the minimum of the switched-on scores along and off the axis.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3).
        params : np.ndarray
            Parameters, constant (P,) or per color (N, P).
        shared : np.ndarray
            Main axis (3,).

        Returns
        -------
        np.ndarray
            Values (N,) in [0, 1].

        """

        def get(field: str) -> np.ndarray:
            return self.layout.get(params, field, axis=-1)

        t, d = self._coordinates(colors, get("median"), shared)
        ones = np.ones(len(colors))
        dark = (
            linear_score(-t, get("noise_dark"), get("key_dark")) if self.dark else ones
        )
        bright = (
            linear_score(t, get("noise_bright"), get("key_bright"))
            if self.bright
            else ones
        )
        along = np.where(t < 0, dark, bright)
        if not self.side:
            return along
        return np.minimum(along, linear_score(d, get("noise_side"), get("key_side")))

    def plot_overlay(
        self,
        pairs: list[Axes],
        marginals: list[Axes],
        params: np.ndarray,
        shared: np.ndarray,
    ) -> None:
        r"""Draw the axis and the distances off it, projected.

        In a colour plane, the axis segment :math:`m + t a`,
        :math:`t \in [-\kappa_\text{dark}, \kappa_\text{bright}]`, with dots at the
        noise and crosses at the key distances along the axis. The distances off the
        axis bound the cylinder :math:`\{d \le r\}` around it; its projection is exactly
        the strip of half-width :math:`r` around the projected axis, drawn by lines at
        :math:`r = \nu_\text{side}` (dashed) and :math:`\kappa_\text{side}` (dotted).
        On a channel axis :math:`c`, the noise (dashed) and key (dotted) points along
        the axis project to :math:`m_c + t a_c`.

        Parameters
        ----------
        pairs : list[Axes]
            Three axes, the colour planes of `PAIRS`.
        marginals : list[Axes]
            Three axes, the channels r, g, b.
        params : np.ndarray
            Parameters (P,) of the group.
        shared : np.ndarray
            Main axis (3,).

        """

        def get(field: str) -> np.ndarray:
            return self.layout.get(params, field)

        median, axis = self.median(params), shared
        t_noise = np.array([-get("noise_dark"), get("noise_bright")])
        t_key = np.array([-get("key_dark"), get("key_bright")])
        sides = (
            (get("noise_side"), "--", "noise side"),
            (get("key_side"), ":", "key side"),
        )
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


class IsotropicDistance(ScalarColorStatistics):
    r"""Distance from the median colour, the same scale in every direction.

    Notes
    -----
    Group parameters (`fit`): the median :math:`m` and the noise and key percentiles
    :math:`(\nu, \kappa)` of :math:`|c - m|`. Score (`evaluate`):
    :math:`s(c) = \sigma(|c - m|; \nu, \kappa)`, with the linear score :math:`\sigma`
    of `AxialDistance`. The level sets are spheres: one scale in every direction, so
    for colours spread along one axis, colours off the axis are judged as leniently as
    those along it. Follows only a grey light (see `ColorStatistics`).

    """

    layout = ParameterLayout((("median", 3), ("noise", 1), ("key", 1)))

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
        self.layout = ParameterLayout(
            IsotropicDistance.layout.fields + quantile_fields(self.channel_quantiles)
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
            Parameters (5 + 3L,), packed by `layout`.

        """
        median = np.median(colors, axis=0)
        distance = np.linalg.norm(colors - median, axis=1)
        noise, key = percentiles(distance, self.noise_percentile, self.key_percentile)
        return self.layout.pack(
            median=median,
            noise=noise,
            key=key,
            **channel_quantiles(colors, self.channel_quantiles),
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
            Parameters, constant (P,) or per color (N, P).
        shared : np.ndarray
            Unused (empty).

        Returns
        -------
        np.ndarray
            Values (N,) in [0, 1].

        """

        def get(field: str) -> np.ndarray:
            return self.layout.get(params, field, axis=-1)

        distance = np.linalg.norm(colors - get("median"), axis=1)
        return linear_score(distance, get("noise"), get("key"))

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
            Parameters (P,) of the group.
        shared : np.ndarray
            Unused (empty).

        """
        median = self.median(params)
        noise, key = self.layout.get(params, "noise"), self.layout.get(params, "key")
        spheres = ((noise, "--", "noise"), (key, ":", "key"))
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
