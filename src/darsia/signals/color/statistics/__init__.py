"""Colour statistics: parameters of pixel colour groups, by family of colour analysis.

`ColorStatistics` is the base. Its subclasses belong to one of three families, which
differ in how their parameters follow a change of light (see `ColorStatistics`):

- *marginal* (`MarginalColorStatistics`): per-channel 1-D statistics; they follow a
  coloured light exactly and are used to estimate it
  (:class:`~darsia.ColorStatisticsIlluminationCorrection`): `ChannelQuantiles`;
- *scalar* (`ScalarColorStatistics`): colours condensed to distances from a typical
  colour and scored in [0, 1], used by the image porosity: `AxialDistance` (along and
  off the main colour axis), `IsotropicDistance` (same scale in every direction);
- *joint*: structures in 3-D colour space. For now the main colour axis (SVD) of
  `AxialDistance`; outside this package the colour spectra
  (:class:`~darsia.ColorSpectrum`, 3-D histograms) and colour paths
  (:class:`~darsia.ColorPath`).

`PatchwiseColorStatistics` fits any of them per patch and label and interpolates the
parameters smoothly over the image. Each statistic declares the fields of its parameter
vector once, in a `ParameterLayout`.
"""

from .base import ColorStatistics, ParameterLayout
from .marginal import ChannelQuantiles, MarginalColorStatistics
from .patchwise import PatchwiseColorStatistics
from .scalar import AxialDistance, IsotropicDistance, ScalarColorStatistics

__all__ = [
    "AxialDistance",
    "ChannelQuantiles",
    "ColorStatistics",
    "IsotropicDistance",
    "MarginalColorStatistics",
    "ParameterLayout",
    "PatchwiseColorStatistics",
    "ScalarColorStatistics",
]
