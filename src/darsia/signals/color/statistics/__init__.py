"""Colour statistics: parameters of pixel colour groups, by family of colour analysis.

`ColorStatistics` is the base. Its subclasses belong to one of three families, which
differ in how their parameters follow a change of light (see `ColorStatistics`):

- *marginal* (`MarginalColorStatistics`): per-channel 1-D statistics; they follow a
  coloured light exactly and are used to estimate it
  (:class:`~darsia.ColorStatisticsIlluminationCorrection`): `ChannelQuantiles`;
- *scalar* (`ScalarColorStatistics`): colours condensed to distances from a typical
  colour and scored in [0, 1], used by the image porosity: `AxialDistance` (along and
  off the main colour axis), `IsotropicDistance` (same scale in every direction);
- *joint* (`JointColorStatistics`): structures in 3-D color space; they couple hue and
  brightness, so a colored light turns them: `AxisQuantiles` (points along each
  group's own main axis, which follow an affine map of the colors exactly for
  line-shaped groups). The main axis (`principal_axis`) is also the shared parameter
  of `AxialDistance`. Outside this package: the color spectra
  (:class:`~darsia.ColorSpectrum`, 3-D histograms) and the color paths
  (:class:`~darsia.ColorPath`), fitted by ``ColorPathRegression``, which expands a
  spectrum along its principal axis and projects colors onto a polyline.

`PatchwiseColorStatistics` fits any of them per patch and label and interpolates the
parameters smoothly over the image. Each statistic declares the fields of its parameter
vector once, in a `ParameterLayout`.
"""

from .base import ColorStatistics, ParameterLayout
from .joint import AxisQuantiles, JointColorStatistics, principal_axis
from .marginal import ChannelQuantiles, MarginalColorStatistics
from .patchwise import PatchwiseColorStatistics
from .scalar import AxialDistance, IsotropicDistance, ScalarColorStatistics

__all__ = [
    "AxialDistance",
    "AxisQuantiles",
    "ChannelQuantiles",
    "ColorStatistics",
    "IsotropicDistance",
    "JointColorStatistics",
    "MarginalColorStatistics",
    "ParameterLayout",
    "PatchwiseColorStatistics",
    "ScalarColorStatistics",
    "principal_axis",
]
