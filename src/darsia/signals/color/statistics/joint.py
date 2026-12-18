"""Joint color statistics: structures of the colors in 3-D color space."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import PAIRS, ColorStatistics, ParameterLayout
from .marginal import check_levels

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def principal_axis(colors: np.ndarray) -> np.ndarray:
    """Main axis of colors: their first principal component (SVD).

    Parameters
    ----------
    colors : np.ndarray
        Colors (N, 3); centred on their mean here.

    Returns
    -------
    np.ndarray
        Unit axis (3,), oriented so that its components sum to at least 0 (brighter
        along the axis).

    """
    _, _, vt = np.linalg.svd(colors - colors.mean(axis=0), full_matrices=False)
    axis = vt[0]
    return axis if axis.sum() >= 0 else -axis


def segment_name(level: float) -> str:
    """Name of the position at a level along the axis, e.g. ``"s10"`` for 10."""
    return f"s{level:g}"


class JointColorStatistics(ColorStatistics):
    r"""Color statistics of the joint 3-D distribution of the colors.

    Notes
    -----
    Joint statistics describe how the channels change together, e.g. the main axis
    along which a group's colors spread (darker and brighter grains). A colored light
    :math:`c \mapsto D c` turns such an axis, :math:`a \mapsto D a / |D a|`, so joint
    statistics see what per-channel statistics miss: they can tell a light that is
    not a per-channel gain (a rotation or mixing of the channels) by the tilt of the
    axes it causes. Points taken along a group's own axis (`AxisQuantiles`) follow
    any affine map :math:`c \mapsto M c + b` exactly when the colors lie on a line,
    as channel quantiles follow a per-channel gain.

    Joint statistics have no score: their parameters are colors and directions, read
    by reference colors (:class:`~darsia.AxisQuantileColors`).

    """


class AxisQuantiles(JointColorStatistics):
    r"""Points along the main axis of each group's colors, at chosen levels.

    Notes
    -----
    Group parameters (`fit`): the marginal median :math:`m`, the group's own main
    axis :math:`a` (`principal_axis`, unit, :math:`\sum_c a_c \ge 0`), and for each
    level :math:`\alpha` the :math:`\alpha`-percentile :math:`s_\alpha` of the
    positions :math:`t_i = (c_i - m) \cdot a` along the axis. `point` returns
    :math:`x_\alpha = m + s_\alpha a`: with levels 10, 50, 90 the start, middle and
    end of the segment the colors spread along, the joint counterpart of
    `ChannelQuantiles`. `median` reads :math:`m`; the middle of the segment,
    ``point(params, 50)``, is the median of the positions along the axis, a different
    color for a skewed group.

    **Segment matching.** For colors on a line, :math:`c = m + t a`, an affine map
    :math:`c \mapsto M c + b` gives the line :math:`(M m + b) + t\, M a`, whose
    positions keep their order; so the points follow it exactly,
    :math:`x_\alpha \mapsto M x_\alpha + b`. Matching the points of two groups
    matches their 3-D histograms as far as these are line-shaped (the colors of a
    facies mostly are). For a cloud of some width the points follow the map only
    approximately. Unlike the axis of `AxialDistance` (one per label), the axis here
    is fitted per group, so it turns with the light.

    Smoothing and interpolation (`PatchwiseColorStatistics`) average axes, which then
    lose their unit length; `axis` and `point` normalize them.

    """

    def __init__(self, levels: tuple[float, ...] = (10.0, 50.0, 90.0)) -> None:
        """Choose the levels.

        Parameters
        ----------
        levels : tuple[float, ...]
            Levels (percent) along the axis, distinct and in (0, 100); default the
            start, middle and end of the segment.

        """
        self.levels = check_levels(levels)
        if not self.levels:
            raise ValueError("AxisQuantiles needs at least one level.")
        self.layout = ParameterLayout(
            (("median", 3), ("axis", 3))
            + tuple((segment_name(level), 1) for level in self.levels)
        )

    def axis(self, params: np.ndarray) -> np.ndarray:
        """The main axis, read from fitted parameters and normalized.

        Parameters
        ----------
        params : np.ndarray
            Parameters (P, ...), e.g. one group (P,) or a grid of patches (P, R, C).

        Returns
        -------
        np.ndarray
            Unit axes (3, ...).

        """
        axis = self.layout.get(params, "axis")
        return axis / np.maximum(np.linalg.norm(axis, axis=0), 1e-12)

    def point(self, params: np.ndarray, level: float) -> np.ndarray:
        r"""The point at one level along the axis, :math:`m + s_\alpha a`.

        Parameters
        ----------
        params : np.ndarray
            Parameters (P, ...), e.g. one group (P,) or a grid of patches (P, R, C).
        level : float
            Level (percent), one of `levels`.

        Returns
        -------
        np.ndarray
            Colors (3, ...).

        Raises
        ------
        ValueError
            If the level is not one of `levels`.

        """
        level = check_levels((level,))[0]
        if level not in self.levels:
            raise ValueError(
                f"AxisQuantiles{self.levels} lacks the level {level:g}; add it to its "
                "levels."
            )
        position = self.layout.get(params, segment_name(level))
        return self.layout.get(params, "median") + position * self.axis(params)

    def fit(self, colors: np.ndarray, shared: np.ndarray) -> np.ndarray:
        """Median, main axis and positions along the axis of one group of colors.

        Parameters
        ----------
        colors : np.ndarray
            Colors (N, 3) of one group.
        shared : np.ndarray
            Unused (empty).

        Returns
        -------
        np.ndarray
            Parameters (6 + L,), packed by `layout`.

        """
        median = np.median(colors, axis=0)
        axis = principal_axis(colors)
        positions = np.percentile((colors - median) @ axis, self.levels)
        names = (segment_name(level) for level in self.levels)
        return self.layout.pack(median=median, axis=axis, **dict(zip(names, positions)))

    def plot_overlay(
        self,
        pairs: list[Axes],
        marginals: list[Axes],
        params: np.ndarray,
        shared: np.ndarray,
    ) -> None:
        """Draw the segment through the points along the axis, projected.

        Parameters
        ----------
        pairs : list[Axes]
            Three axes, the color planes of `PAIRS`.
        marginals : list[Axes]
            Three axes, the channels r, g, b.
        params : np.ndarray
            Parameters (P,) of the group.
        shared : np.ndarray
            Unused (empty).

        """
        points = np.array([self.point(params, level) for level in self.levels])
        for n, (ax, (i, j)) in enumerate(zip(pairs, PAIRS)):
            ax.plot(
                *points[:, [i, j]].T,
                "o-",
                color="C3",
                lw=1.2,
                ms=4,
                label="axis points" if n == 0 else None,
            )
        for c, ax in enumerate(marginals):
            for value in points[:, c]:
                ax.axvline(value, color="C3", ls="--", lw=1.0)
