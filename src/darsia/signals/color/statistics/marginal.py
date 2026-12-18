"""Marginal colour statistics: per-channel 1-D statistics of colours."""

from __future__ import annotations

import numpy as np

from .base import ColorStatistics, ParameterLayout


def check_levels(levels: tuple[float, ...]) -> tuple[float, ...]:
    """Quantile levels (percent) as floats in (0, 100), without duplicates."""
    levels = tuple(float(level) for level in levels)
    if any(not 0 < level < 100 for level in levels) or len(set(levels)) < len(levels):
        raise ValueError(
            f"Quantile levels must be distinct and in (0, 100), got {levels}."
        )
    return levels


def quantile_name(level: float) -> str:
    """Name of a quantile level, e.g. ``"q10"`` for 10 (inverse of `quantile_level`)."""
    return f"q{level:g}"


def quantile_level(name: str) -> float:
    """Level (percent) of a quantile name, e.g. 10 for ``"q10"`` (see `quantile_name`)."""
    try:
        if not name.startswith("q"):
            raise ValueError
        return check_levels((float(name[1:]),))[0]
    except ValueError:
        raise ValueError(f"{name!r} is not a quantile name like 'q10'.") from None


class MarginalColorStatistics(ColorStatistics):
    r"""Colour statistics from the per-channel (marginal) distributions of the colours.

    Notes
    -----
    Each channel is described on its own by 1-D statistics, e.g. quantiles. Under a
    light :math:`c \mapsto D c`, :math:`D = \operatorname{diag}(L_r, L_g, L_b)`, a
    positive gain keeps the order of the values of each channel, so per-channel
    statistics follow even a coloured light exactly, :math:`q \mapsto D q`. This makes
    them the statistics to estimate the light from
    (:class:`~darsia.ColorStatisticsIlluminationCorrection`). They see each channel
    alone, so they miss how hue and brightness change together (see
    `ColorStatistics`).

    Marginal statistics have no score: their parameters are colours, read by the
    reference colours of the illumination correction (:class:`~darsia.QuantileColors`).

    """


class ChannelQuantiles(MarginalColorStatistics):
    r"""Per-channel quantiles of the colours at chosen levels.

    Notes
    -----
    Group parameters (`fit`): for each level :math:`\alpha` the colour
    :math:`q_\alpha = (P_\alpha c_r, P_\alpha c_g, P_\alpha c_b)`, the
    :math:`\alpha`-percentiles of the channels, named ``q<level>_r``, ``q<level>_g``,
    ``q<level>_b`` (e.g. ``q10_r``): one color field ``q<level>`` per level in
    `layout`. The level 50 is the marginal median, read by `median` as for the other
    families. Levels away from 50 describe darker or brighter colors of the group
    (e.g. its grains); the levels together sample the quantile function of each
    channel, a coarse histogram. `color` reads the color of one level. Levels whose
    names coincide (e.g. 33.33333 and 33.333334, both ``q33.3333``) are rejected.

    """

    def __init__(self, levels: tuple[float, ...] = (50.0,)) -> None:
        """Choose the levels.

        Parameters
        ----------
        levels : tuple[float, ...]
            Levels (percent), distinct and in (0, 100); default the median.

        """
        self.levels = check_levels(levels)
        if not self.levels:
            raise ValueError("ChannelQuantiles needs at least one level.")
        self.layout = ParameterLayout(
            tuple((quantile_name(level), 3) for level in self.levels)
        )

    def color(self, params: np.ndarray, level: float) -> np.ndarray:
        """The quantile colour at one level, read from fitted parameters.

        Parameters
        ----------
        params : np.ndarray
            Parameters (P, ...), e.g. one group (P,) or a grid of patches (P, R, C).
        level : float
            Level (percent), one of `levels`.

        Returns
        -------
        np.ndarray
            Colours (3, ...): the channels r, g, b at the level (a view of `params`).

        Raises
        ------
        ValueError
            If the level is not one of `levels`.

        """
        level = check_levels((level,))[0]
        if level not in self.levels:
            raise ValueError(
                f"ChannelQuantiles{self.levels} lacks the level {level:g}; add it to "
                "its levels."
            )
        return self.layout.get(params, quantile_name(level))

    def median(self, params: np.ndarray) -> np.ndarray:
        """The median color, the level 50, read from fitted parameters.

        Parameters
        ----------
        params : np.ndarray
            Parameters (P, ...), e.g. one group (P,) or a grid of patches (P, R, C).

        Returns
        -------
        np.ndarray
            Colors (3, ...): the channels r, g, b of the median (a view of `params`).

        Raises
        ------
        ValueError
            If 50 is not one of `levels`.

        """
        return self.color(params, 50)

    def fit(self, colors: np.ndarray, shared: np.ndarray) -> np.ndarray:
        """Per-channel quantiles of one group of colours.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3) of one group.
        shared : np.ndarray
            Unused (empty).

        Returns
        -------
        np.ndarray
            Parameters (3L,), packed by `layout`.

        """
        values = np.percentile(colors, self.levels, axis=0)
        names = (quantile_name(level) for level in self.levels)
        return self.layout.pack(**dict(zip(names, values)))
