"""Reference colours of a region for `ColorStatisticsIlluminationCorrection`.

A region (one material) has one colour distribution, the same in every patch, and a
reference colour is a discrete point of it: a statistic that follows the light,
``c_k(p) = L(p) rho_k``. The correction fits one light to all reference colours of all
regions; each reference colour gets its own colour ``rho_k`` and is compared only with
itself across patches. The variants describe the distribution at increasing resolution:

* `MedianColors`: one point, the centre (the median of a scalar statistic, e.g.
  `AxialDistance`; with `ChannelQuantiles` the level 50 of `QuantileColors`);
* `QuantileColors`: per-channel quantiles (`ChannelQuantiles`), the spread in each
  channel;
* `AxisColors`: points on the main colour axis, on its dark and bright side, typical
  dark and bright grains in colour space;
* `AxisQuantileColors`: points along each patch's own main axis (`AxisQuantiles`), the
  start, middle and end of the segment the colors spread along; they follow any affine
  map of line-shaped colors exactly (3-D histogram matching).

Under a product light every point reports the same light; points that disagree mean
that the shape of the distribution changes with the light, which no gain corrects.

**Histogram view.** Per channel, the quantiles are samples of the quantile function of
the distribution (the inverse of its cumulative histogram); the median is the 50 % level,
and ``QuantileColors((10, 50, 90))`` is a coarse histogram (the statistic,
`ChannelQuantiles`, must compute the levels). A gain shifts the log colours,
so every quantile moves with the light, while the count of a fixed colour bin does not:
a histogram enters the fit through its quantiles, not through bin counts. Per channel,
the Wasserstein-2 distance of two 1-D distributions is the L2 distance of their quantile
functions. It gives a score, how far the distribution of a region in a patch is from its
colour (the spread before and after the correction), and a map, the optimal transport
map ``T_p = Q o F_p`` that takes each colour of the patch to the colour at the same
level of the region (``F_p`` the cumulative histogram in the patch, ``Q`` the quantile
function of the region). The correction restricts this map to a shift of the log
colours, one gain per patch shared by all regions, fitted by least squares over the
levels: histogram matching under a gain. Per-channel quantiles are points of the 1-D
marginals, combined channel by channel; the axis points are points of the joint 3-D
distribution, on one axis per region.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from statistics import NormalDist
from typing import Callable

import numpy as np

from darsia.signals.color.statistics.joint import AxisQuantiles, segment_name
from darsia.signals.color.statistics.marginal import (
    ChannelQuantiles,
    check_levels,
    quantile_level,
    quantile_name,
)
from darsia.signals.color.statistics.patchwise import PatchwiseColorStatistics
from darsia.signals.color.statistics.scalar import AxialDistance, ScalarColorStatistics


class ReferenceColors(ABC):
    """Reference colours of a region per patch, from fitted colour statistics."""

    @abstractmethod
    def __call__(
        self, statistics: PatchwiseColorStatistics, k: int
    ) -> dict[str, np.ndarray]:
        """Reference colours of region `k`.

        Parameters
        ----------
        statistics : PatchwiseColorStatistics
            Fitted statistics.
        k : int
            Region.

        Returns
        -------
        dict[str, np.ndarray]
            Name to colours (3, R, C) per patch (encoded).

        """

    def weight(self, name: str) -> float:
        """Factor on the fit weight of reference colour `name` (default 1).

        Parameters
        ----------
        name : str
            Name of the reference colour, as returned by `__call__`.

        Returns
        -------
        float
            Factor on the weight :math:`n_k m_k^2` of the fit.

        """
        return 1.0


def normal_quantile_weight(level: float) -> float:
    r"""Inverse sampling variance of a quantile relative to the median, normal colours.

    The quantile at level :math:`\alpha` of :math:`n` samples of a distribution with
    density :math:`f` has variance :math:`\alpha (1 - \alpha) / (n f(q_\alpha)^2)`. For a
    normal distribution, relative to the median,

    .. math::

        \frac{\varphi(z_\alpha)^2}{4 \alpha (1 - \alpha)\, \varphi(0)^2},

    with :math:`\varphi` the standard normal density and :math:`z_\alpha` its quantile:
    1 at 50 %, 0.85 at 25/75 %, 0.54 at 10/90 %, 0.35 at 5/95 %. It counts sampling
    noise only, not a shape of the distribution that changes with the light.

    Parameters
    ----------
    level : float
        Level in percent, in (0, 100).

    Returns
    -------
    float
        Weight factor, 1 at the median.

    """
    alpha = check_levels((level,))[0] / 100
    normal = NormalDist()
    density = normal.pdf(normal.inv_cdf(alpha))
    return density**2 / (4 * alpha * (1 - alpha) * normal.pdf(0) ** 2)


class MedianColors(ReferenceColors):
    """The median colour of the region, from a scalar statistic.

    The median is the centre of the scalar statistics (`AxialDistance`,
    `IsotropicDistance`), read by `ScalarColorStatistics.median`. For `ChannelQuantiles`
    use ``QuantileColors((50,))``, the same colour.

    """

    def __call__(
        self, statistics: PatchwiseColorStatistics, k: int
    ) -> dict[str, np.ndarray]:
        """Median colour of region `k`.

        Parameters
        ----------
        statistics : PatchwiseColorStatistics
            Fitted statistics.
        k : int
            Region.

        Returns
        -------
        dict[str, np.ndarray]
            ``{"median": (3, R, C)}``.

        Raises
        ------
        TypeError
            If the statistic is not a `ScalarColorStatistics`.

        """
        if not isinstance(statistics.model, ScalarColorStatistics):
            raise TypeError(
                f"MedianColors needs a scalar statistic, got "
                f"{type(statistics.model).__name__}; use QuantileColors((50,)) with "
                "ChannelQuantiles."
            )
        return {"median": statistics.model.median(statistics.grids[k])}


class QuantileColors(ReferenceColors):
    """Per-channel quantiles of the region, one reference colour per level.

    Darker and brighter colours of the same material (e.g. its grains); the level 50 is
    the median. They follow a per-channel light exactly. The statistic must be
    `ChannelQuantiles` and compute the levels. The levels sample the quantile function,
    e.g. ``QuantileColors((10, 50, 90))``. Levels away from the median are noisier;
    `weight` can weight them down, e.g.
    ``QuantileColors((10, 50, 90), weight=normal_quantile_weight)``.

    """

    def __init__(
        self,
        levels: tuple[float, ...] | None = None,
        weight: Callable[[float], float] | None = None,
    ) -> None:
        """Choose the levels and their weights.

        Parameters
        ----------
        levels : tuple[float, ...], optional
            Levels (percent) to use (default: all levels of the statistic).
        weight : Callable[[float], float], optional
            Factor on the fit weight as a function of the level (percent), e.g.
            `normal_quantile_weight` (default: 1 for all levels).

        """
        self.levels = None if levels is None else check_levels(levels)
        self.level_weight = weight

    def __call__(
        self, statistics: PatchwiseColorStatistics, k: int
    ) -> dict[str, np.ndarray]:
        """Quantile colours of region `k`.

        Parameters
        ----------
        statistics : PatchwiseColorStatistics
            Statistics fitted with `ChannelQuantiles`.
        k : int
            Region.

        Returns
        -------
        dict[str, np.ndarray]
            ``{"q10": (3, R, C), ...}``, one entry per level.

        Raises
        ------
        TypeError
            If the statistic is not `ChannelQuantiles`.
        ValueError
            If it lacks a chosen level.

        """
        if not isinstance(statistics.model, ChannelQuantiles):
            raise TypeError(
                "QuantileColors needs statistics fitted with ChannelQuantiles, got "
                f"{type(statistics.model).__name__}."
            )
        model = statistics.model
        levels = model.levels if self.levels is None else self.levels
        grid = statistics.grids[k]
        return {quantile_name(level): model.color(grid, level) for level in levels}

    def weight(self, name: str) -> float:
        """Factor on the fit weight of the level of `name` (``"q10"``: 10).

        Parameters
        ----------
        name : str
            Name of the reference colour, ``"q<level>"``.

        Returns
        -------
        float
            `weight` of the level, 1 without.

        """
        if self.level_weight is None:
            return 1.0
        return float(self.level_weight(quantile_level(name)))


class AxisColors(ReferenceColors):
    r"""Points on the main colour axis, :math:`m - \nu_{dark} a`, :math:`m + \nu_{bright} a`.

    Needs `AxialDistance`. The axis :math:`a` is one per region, so under a light that
    changes colour over the rig the ends follow the light only approximately (the axis
    turns, see `ColorStatistics`); the median and the channel quantiles follow it
    exactly.

    """

    def __init__(self, ends: tuple[str, ...] = ("noise_dark", "noise_bright")) -> None:
        """Choose the ends.

        Parameters
        ----------
        ends : tuple[str, ...]
            Ends among `AxialDistance.ENDS`. Default: the noise ends (90 % on each
            side); the key ends (99.5 %) are extreme colours, often reflections or other
            grains.

        """
        unknown = sorted(set(ends) - set(AxialDistance.ENDS))
        if unknown or not ends:
            raise ValueError(
                f"Axis ends must be among {AxialDistance.ENDS}, got {ends}."
            )
        self.ends = tuple(ends)

    def __call__(
        self, statistics: PatchwiseColorStatistics, k: int
    ) -> dict[str, np.ndarray]:
        """Axis-point colours of region `k`.

        Parameters
        ----------
        statistics : PatchwiseColorStatistics
            Statistics fitted with `AxialDistance`.
        k : int
            Region.

        Returns
        -------
        dict[str, np.ndarray]
            ``{"noise_dark": (3, R, C), ...}``, one entry per end.

        """
        model = statistics.model
        if not isinstance(model, AxialDistance):
            raise TypeError("AxisColors needs statistics fitted with AxialDistance.")
        grid, axis = statistics.grids[k], statistics.shared[k]
        return {end: model.axis_point(grid, axis, end) for end in self.ends}


class AxisQuantileColors(ReferenceColors):
    """Points along each patch's own main axis of the region, one per level.

    Needs `AxisQuantiles`, which must compute the levels. The axis is fitted per patch,
    so the points follow a light that turns the axis; for line-shaped colors they
    follow any affine map exactly (see `AxisQuantiles`). Under a per-channel gain only,
    they report the same light as `QuantileColors` up to the width of the colors.

    """

    def __init__(self, levels: tuple[float, ...] | None = None) -> None:
        """Choose the levels.

        Parameters
        ----------
        levels : tuple[float, ...], optional
            Levels (percent) to use (default: all levels of the statistic).

        """
        self.levels = None if levels is None else check_levels(levels)

    def __call__(
        self, statistics: PatchwiseColorStatistics, k: int
    ) -> dict[str, np.ndarray]:
        """Axis points of region `k`.

        Parameters
        ----------
        statistics : PatchwiseColorStatistics
            Statistics fitted with `AxisQuantiles`.
        k : int
            Region.

        Returns
        -------
        dict[str, np.ndarray]
            ``{"s10": (3, R, C), ...}``, one entry per level.

        Raises
        ------
        TypeError
            If the statistic is not `AxisQuantiles`.
        ValueError
            If it lacks a chosen level.

        """
        model = statistics.model
        if not isinstance(model, AxisQuantiles):
            raise TypeError(
                "AxisQuantileColors needs statistics fitted with AxisQuantiles, got "
                f"{type(model).__name__}."
            )
        levels = model.levels if self.levels is None else self.levels
        grid = statistics.grids[k]
        return {segment_name(level): model.point(grid, level) for level in levels}
