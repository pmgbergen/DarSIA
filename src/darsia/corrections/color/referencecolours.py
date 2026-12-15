"""Reference colours of a region for `ColorStatisticsIlluminationCorrection`.

A region (one material) has one colour distribution, the same in every patch, and a
reference colour is a discrete point of it: a statistic that follows the light,
``c_k(p) = L(p) rho_k``. The correction fits one light to all reference colours of all
regions; each reference colour gets its own colour ``rho_k`` and is compared only with
itself across patches. The variants describe the distribution at increasing resolution:

* `MedianColours`: one point, the centre;
* `QuantileColours`: per-channel quantiles, the spread in each channel;
* `ArmColours`: the ends of the dark and bright arm, typical dark and bright grains in
  colour space.

Under a product light every point reports the same light; points that disagree mean
that the shape of the distribution changes with the light, which no gain corrects.

**Histogram view.** Per channel, the quantiles are samples of the quantile function of
the distribution (the inverse of its cumulative histogram); the median is the 50 % level
(`MedianColours`), and ``QuantileColours((10, 50, 90))`` is a coarse histogram (the
statistic must compute the levels, `channel_quantiles`). A gain shifts the log colours,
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
marginals, combined channel by channel; the arm ends are points of the joint 3-D
distribution, on one axis per region.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from darsia.signals.color.statistics.arms import ArmStatistics
from darsia.signals.color.statistics.base import check_levels
from darsia.signals.color.statistics.patched import PatchedColorStatistics


class ReferenceColours(ABC):
    """Reference colours of a region per patch, from fitted colour statistics."""

    @abstractmethod
    def __call__(
        self, statistics: PatchedColorStatistics, k: int
    ) -> dict[str, np.ndarray]:
        """Reference colours of region `k`.

        Parameters
        ----------
        statistics : PatchedColorStatistics
            Fitted statistics.
        k : int
            Region.

        Returns
        -------
        dict[str, np.ndarray]
            Name to colours (3, R, C) per patch (encoded).

        """


class MedianColours(ReferenceColours):
    """The median colour of the region (the default reference colour).

    The median parameters of the statistic, which every statistic computes; it equals
    the 50 % level of the per-channel quantiles and needs no channel quantiles.

    """

    def __call__(
        self, statistics: PatchedColorStatistics, k: int
    ) -> dict[str, np.ndarray]:
        """Median colour of region `k`.

        Parameters
        ----------
        statistics : PatchedColorStatistics
            Fitted statistics.
        k : int
            Region.

        Returns
        -------
        dict[str, np.ndarray]
            ``{"median": (3, R, C)}``.

        """
        return {"median": statistics.grids[k][0:3]}


class QuantileColours(ReferenceColours):
    """Per-channel quantiles of the region, one reference colour per level.

    Darker and brighter colours of the same material (e.g. its grains). Like the median
    they follow a per-channel light exactly. The statistic must compute the levels
    (`channel_quantiles` of `ArmStatistics` or `NormStatistics`). The levels sample the
    quantile function, e.g. ``QuantileColours((10, 50, 90))``; the level 50 equals the
    median.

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
        self, statistics: PatchedColorStatistics, k: int
    ) -> dict[str, np.ndarray]:
        """Quantile colours of region `k`.

        Parameters
        ----------
        statistics : PatchedColorStatistics
            Fitted statistics with channel quantiles.
        k : int
            Region.

        Returns
        -------
        dict[str, np.ndarray]
            ``{"q10": (3, R, C), ...}``, one entry per level.

        """
        available = getattr(statistics.statistics, "channel_quantiles", ())
        levels = available if self.levels is None else self.levels
        missing = sorted(set(levels) - set(available))
        if missing or not levels:
            raise ValueError(
                f"The colour statistic has no channel quantiles {missing or ''}; "
                "set channel_quantiles of the statistic."
            )
        names = statistics.statistics.parameter_names
        grid = statistics.grids[k]
        return {
            f"q{level:g}": grid[[names.index(f"q{level:g}_{c}") for c in "rgb"]]
            for level in levels
        }


class ArmColours(ReferenceColours):
    r"""Ends of the dark and bright arm, :math:`m - \nu_{dark} a`, :math:`m + \nu_{bright} a`.

    Needs `ArmStatistics`. The axis :math:`a` is one per region, so under a light that
    changes colour over the rig the ends follow the light only approximately (the axis
    turns, see `ColorStatistics`); the median and the channel quantiles follow it
    exactly.

    """

    ENDS = ("noise_dark", "noise_bright", "key_dark", "key_bright")
    """Arm ends to choose from (parameters of `ArmStatistics`)."""

    def __init__(self, ends: tuple[str, ...] = ("noise_dark", "noise_bright")) -> None:
        """Choose the ends.

        Parameters
        ----------
        ends : tuple[str, ...]
            Ends among `ENDS`. Default: the noise ends (90 % of each arm); the key ends
            (99.5 %) are extreme colours, often reflections or other grains.

        """
        unknown = sorted(set(ends) - set(self.ENDS))
        if unknown or not ends:
            raise ValueError(f"Arm ends must be among {self.ENDS}, got {ends}.")
        self.ends = tuple(ends)

    def __call__(
        self, statistics: PatchedColorStatistics, k: int
    ) -> dict[str, np.ndarray]:
        """Arm-end colours of region `k`.

        Parameters
        ----------
        statistics : PatchedColorStatistics
            Statistics fitted with `ArmStatistics`.
        k : int
            Region.

        Returns
        -------
        dict[str, np.ndarray]
            ``{"noise_dark": (3, R, C), ...}``, one entry per end.

        """
        if not isinstance(statistics.statistics, ArmStatistics):
            raise TypeError("ArmColours needs statistics fitted with ArmStatistics.")
        names = statistics.statistics.parameter_names
        grid = statistics.grids[k]
        axis = statistics.shared[k][:, None, None]
        sign = {"dark": -1.0, "bright": 1.0}
        return {
            end: grid[0:3] + sign[end.split("_")[1]] * grid[names.index(end)] * axis
            for end in self.ends
        }
