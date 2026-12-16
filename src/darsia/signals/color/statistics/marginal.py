"""Marginal colour statistics: per-channel 1-D statistics of colours."""

from __future__ import annotations

import numpy as np

from .base import ColorStatistics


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
    ``q<level>_b`` (e.g. ``q10_r``). The level 50 is the marginal median. Levels away
    from 50 describe darker or brighter colours of the group (e.g. its grains); the
    levels together sample the quantile function of each channel, a coarse histogram.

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
        self.parameter_names = quantile_names(self.levels)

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
            Parameters (3L,), in the order of `parameter_names`.

        """
        return channel_quantiles(colors, self.levels)
