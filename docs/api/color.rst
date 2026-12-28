###############
Colour analysis
###############

.. currentmodule:: darsia

Tools for describing colour in a way that supports concentration detection:
paths through colour space traced by a dye as its concentration changes, ranges
and spectra around reference colours, and maps associating labels with colours.

Colour paths, ranges and spectra
================================

.. autosummary::
   :toctree: generated/

   ColorPath
   define_color_path
   ColorRange
   DiscreteColorRange
   ColorSpectrum
   ColorMode
   get_mean_color

Label-to-colour maps
====================

.. autosummary::
   :toctree: generated/

   LabelColorMap
   LabelColorPathMap
   LabelColorSpectrumMap
   LabelColorPathMapRegression

Colour statistics
=================

Parameters of the colours of pixel groups (e.g. one facies in one patch), fitted
patch-wise and interpolated over the image. The families of colour analysis (marginal,
scalar, joint) and how they follow the light are in the Notes of `ColorStatistics`.
Scalar statistics score colours against the typical colour (image porosity); the
channel quantiles of marginal statistics and the axis points of joint statistics feed
:class:`~darsia.ColorStatisticsIlluminationCorrection`. The model and the formulas
are in the Notes of each class.

.. currentmodule:: darsia.signals.color.statistics

.. autosummary::
   :toctree: generated/

   ColorStatistics
   ParameterLayout
   MarginalColorStatistics
   ChannelQuantiles
   JointColorStatistics
   AxisQuantiles
   principal_axis
   ScalarColorStatistics
   AxialDistance
   IsotropicDistance
   PatchwiseColorStatistics
