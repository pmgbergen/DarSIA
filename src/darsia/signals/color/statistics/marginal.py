"""Marginal colour statistics: per-channel 1-D statistics (helpers for now).

Per-channel quantiles follow a coloured light exactly (see `ColorStatistics`). Today they
are computed as an add-on of the scalar statistics (`channel_quantiles`); the family
class `MarginalColorStatistics` follows.
"""

import numpy as np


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
