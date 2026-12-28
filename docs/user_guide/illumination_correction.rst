#######################
Illumination correction
#######################

.. currentmodule:: darsia

Lab lighting is rarely uniform across a metre-wide rig, and it drifts over a
multi-hour experiment. Illumination corrections flatten this so that a colour
change means a concentration change, not a lamp getting warmer.

==============================================  ==================================================
:class:`IlluminationCorrection`                 global illumination model from reference images
:class:`PatchwiseIlluminationCorrection`        per-patch correction on an ``nw`` x ``nw`` grid;
                                                handles spatially varying lighting
:class:`DynamicIlluminationCorrection`          re-estimates illumination per frame for drift
:class:`ColorStatisticsIlluminationCorrection`  smooth gain per colour channel from the baseline
                                                itself: the colour of each region (facies) and
                                                the light per patch fitted together
==============================================  ==================================================

Like the other corrections, an illumination correction is constructed from one or
more baseline images plus a small config dict, then passed to :func:`imread` via
``transformations=``. See the class reference for the exact arguments, and
:func:`illumination_interpolation` for the underlying interpolation.

:class:`ColorStatisticsIlluminationCorrection` is set up from the baseline and a
region image instead (:meth:`~ColorStatisticsIlluminationCorrection.setup`). It needs
no extra images and keeps the contrast between the layers; it is fast to set up and
to apply. Its model, the fit and the assumptions are written out in the Notes of the
class reference; the gallery example :ref:`sphx_glr_auto_examples_corrections_plot_illumination_correction.py`
shows it on a photo, including what happens when layers of the same sand are given
as separate regions.

Choosing the patch resolution and which facies/labels drive the fit has a large
effect on quality -- see :doc:`gui/06-troubleshooting-faq`.

See also
========

* :doc:`color_correction`
* :doc:`../api/corrections`
