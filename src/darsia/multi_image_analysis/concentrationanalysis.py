"""Capabilities to analyze concentrations/saturation profiles based on image comparison."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from time import time
from typing import Optional, Union
from warnings import warn

import cv2
import matplotlib.pyplot as plt
import numpy as np
import skimage

import darsia

logger = logging.getLogger(__name__)


class ConcentrationAnalysis:
    """Class providing the capabilities to determine concentration/saturation
    profiles based on image comparison, and interpretation of intensity maps.

    """

    # ! ---- Setter methods ---- ! #

    def __init__(
        self,
        base: Optional[
            Union[
                darsia.Image,
                list[darsia.Image],
            ]
        ] = None,
        signal_reduction: Optional[darsia.SignalReduction] = None,
        balancing: Optional[darsia.Model] = None,
        restoration: Optional[Union[darsia.Restoration, darsia.Model]] = None,
        model: Optional[darsia.Model] = None,
        labels: Optional[darsia.Image] = None,  # TODO rm. not used?
        **kwargs,
    ) -> None:
        """Set up a concentration analysis.

        Each processing stage defaults to the identity when its argument is None.

        Parameters
        ----------
        base : darsia.Image or list of darsia.Image, optional
            Baseline image(s); several images define a cleaning filter. The analysis
            refers to the data of the (first) baseline instead of copying them, and
            never modifies them; they must not be modified in place while the analysis
            is in use. Replacing the data of the given image (`base.img = ...`) does not
            affect the analysis.
        signal_reduction : darsia.SignalReduction, optional
            Reduction from multi-channel to scalar data.
        balancing : darsia.Model, optional
            Operator balancing the signal, e.g. across facies.
        restoration : darsia.Restoration or darsia.Model, optional
            Restoration applied to the scalar signal (one restoration, or several in
            sequence, e.g. the restoration steps of the workflows).
        model : darsia.Model, optional
            Conversion of the signal to a physical quantity.
        labels : darsia.Image, optional
            Labelled image of the domain; None means a homogeneous medium.
        **kwargs
            Tuning parameters::

                "diff option"          "positive" | "negative" | "absolute"
                                       | "plain"   (how image differences are
                                       formed)
                "restoration -> model" if True, restoration runs before the
                                       model conversion
                "verbosity"            0 (none) | 1 (final only) | 2 (all
                                       intermediate results)
        """
        self.base: Optional[darsia.Image] = None
        """Baseline image."""
        self._base_collection: list[darsia.Image] = []
        """Collection of baseline images."""
        if base is not None:
            if not isinstance(base, list):
                base = [base]
            # Make sure that the image is converted to float for substraction
            if any(
                [img.img.dtype not in [float, np.float32, np.float64] for img in base]
            ):
                base = [img.img_as(float) for img in base]
                warn(
                    "The baseline image needed to be converted to float for substraction."
                )
            self.base = copy.copy(base[0])
            self._base_collection = base
            if self.base.space_dim != 2:
                raise NotImplementedError

        self.signal_reduction = signal_reduction
        """Reduction to scalar signal."""

        self.balancing = balancing
        """Balancing for heterogeneous signals."""

        self.model = model
        """Signal to data conversion model."""

        self.restoration = restoration
        """Restoration model."""

        self.labels = labels
        """Indicator for heterogeneous image."""

        self._diff_option = kwargs.get("diff option", "absolute")
        """Option for defining differences of images."""

        self.first_restoration_then_model = kwargs.get("restoration -> model", False)
        """Option for defining order of routines."""

        # Define a cleaning filter based on remaining images.
        self.find_cleaning_filter()

        self.mask: Optional[np.ndarray] = (
            None if self.base is None else np.ones(self.base.img.shape[:2], dtype=bool)
        )
        """Mask."""

        self.verbosity: int = kwargs.get("verbosity", 0)
        """Fetch verbosity. With increasing number, more intermediate results
        are displayed. Useful for parameter tuning."""

    def is_plain(self) -> bool:
        """Whether the analysis only subtracts the baseline, applies the model and then
        the restoration.

        Compiled single-pass evaluations of an analysis (e.g. in
        `HeterogeneousColorToMassAnalysis`) rely on this and replace `__call__` for a
        plain analysis. NOTE: Any new option which changes the result of `__call__`
        must be excluded here.

        Returns
        -------
        bool
            True if no other step of `__call__` is active (difference option "plain",
            no signal reduction, cleaning filter, balancing or inspection, and the
            restoration after the model), for this class itself (not a subclass).
        """
        return (
            type(self) is ConcentrationAnalysis
            and self._diff_option == "plain"
            and self.signal_reduction is None
            and self.threshold_cleaning_filter is None
            and self.balancing is None
            and self.verbosity == 0
            and not self.first_restoration_then_model
        )

    def update(
        self,
        base: Optional[darsia.Image] = None,
        mask: Optional[np.ndarray] = None,
    ) -> None:
        """Update of the baseline image or parameters.

        Parameters
        ----------
        base : Image, optional
            Image array.
        mask : np.ndarray, optional
            Boolean mask, detecting which pixels
            will be considered, all other will be ignored in the analysis.
        """
        if base is not None:
            self.base = base.copy()
            # Make sure that the image is converted to float for substraction
            if any(
                [img.img.dtype not in [float, np.float32, np.float64] for img in base]
            ):
                base = [img.img_as(float) for img in base]
                warn(
                    "The baseline image needed to be converted to float for substraction."
                )
        if mask is not None:
            self.mask = mask

    # ! ---- Cleaning filter methods ---- ! #

    def find_cleaning_filter(
        self,
        baseline_images: Optional[list[darsia.Image]] = None,
    ) -> None:
        """Determine structural noise by studying a series of baseline images.
        The resulting cleaning filter will be used prior to the conversion
        of signal to concentration. The cleaning filter should be understood
        as thresholding mask.

        Parameters
        ----------
        baseline_images : list of images
            Series of baseline_images; default: use
            internally available baseline images.
        """

        if baseline_images is None and self.base is not None:
            # Use internal baseline images, if available.
            baseline_images = self._base_collection[1:]
            if len(baseline_images) == 0:
                baseline_images = None

        self.threshold_cleaning_filter = None
        """Cleaning filter."""

        # Learn structural noise from collection of images
        if baseline_images is not None:
            self.threshold_cleaning_filter = np.zeros(
                self.base.img.shape[:2], dtype=float
            )

            # Combine the results of a series of images
            for img in baseline_images:
                probe_img = img.copy()

                # Take (unsigned) difference
                diff = self._subtract_background(probe_img)

                # Extract scalar version
                monochromatic_diff = self._reduce_signal(diff)

                # Consider elementwise max
                self.threshold_cleaning_filter = np.maximum(
                    self.threshold_cleaning_filter, monochromatic_diff
                )

    def read_cleaning_filter_from_file(self, path: Union[str, Path]) -> None:
        """Read cleaning filter from file.

        Parameters
        ----------
        path : str or Path
            Path to cleaning filter array.
        """
        # Fetch the threshold mask from file
        self.threshold_cleaning_filter = np.load(path)

        # Resize threshold mask if unmatching the size of the base image
        if self.base is not None:
            base_shape = self.base.img.shape[:2]
            if self.threshold_cleaning_filter.shape[:2] != base_shape:
                self.threshold_cleaning_filter = cv2.resize(
                    self.threshold_cleaning_filter, tuple(reversed(base_shape))
                )

    def write_cleaning_filter_to_file(self, path_to_filter: Union[str, Path]) -> None:
        """Store cleaning filter to file.

        Parameters
        ----------
        path_to_filter : str or Path
            Path for storage of the cleaning filter.
        """
        path_to_filter = Path(path_to_filter)
        path_to_filter.parents[0].mkdir(parents=True, exist_ok=True)
        np.save(path_to_filter, self.threshold_cleaning_filter)

    # ! ---- Main method ---- ! #

    def __call__(self, img: darsia.Image) -> darsia.Image:
        """Extract concentration based on a reference image and rescaling.

        Parameters
        ----------
        img : darsia.Image
            Probing image.

        Returns
        -------
        darsia.Image
            Concentration.
        """
        # Make sure that the image is converted to float for substraction
        if img.img.dtype not in [float, np.float32, np.float64]:
            probe_img = copy.deepcopy(img).img_as(float)
            warn(
                "The input for concentration analysis needed to be converted to float."
            )
        else:
            probe_img = copy.deepcopy(img)

        # Remove background image
        tic = time()
        diff = self._subtract_background(probe_img)
        logger.debug(f"subtraction: {time() - tic}")

        tic = time()

        # Provide possibility for tuning and inspection of intermediate results
        self._inspect(diff, title="Difference")

        # Extract monochromatic version and take difference wrt the baseline image
        signal = self._reduce_signal(diff)

        # Provide possibility for tuning and inspection of intermediate results
        self._inspect(signal, title="Scalar signal")

        # Clean signal
        clean_signal = self._clean_signal(signal)

        # Provide possibility for tuning and inspection of intermediate results
        self._inspect(clean_signal, title="Clean signal")

        # Balance signal (take into account possible heterogeneous effects)
        balanced_signal = self._balance_signal(clean_signal)
        self._inspect(balanced_signal, title="Balanced signal")

        logger.debug(f"processing: {time() - tic}")

        # Regularize/upscale signal to Darcy scale and convert from signal to concentration
        # or other way around.
        if self.first_restoration_then_model:
            tic = time()
            smooth_signal = self._restore_signal(balanced_signal)
            self._inspect(smooth_signal, title="Restored signal")
            logger.debug(f"restoration: {time() - tic}")
            tic = time()
            concentration = self._convert_signal(smooth_signal, diff)
            self._inspect(concentration, title="Concentration")
            logger.debug(f"conversion: {time() - tic}")
        else:
            tic = time()
            nonsmooth_concentration = self._convert_signal(balanced_signal, diff)
            self._inspect(nonsmooth_concentration, title="Nonsmooth concentration")
            logger.debug(f"conversion: {time() - tic}")
            tic = time()
            concentration = self._restore_signal(nonsmooth_concentration)
            self._inspect(concentration, title="Concentration")
            logger.debug(f"restoration: {time() - tic}")

        # Invoke plot
        if self.verbosity >= 1:
            plt.show()

        metadata = img.metadata()
        is_scalar = len(concentration.shape) == len(img.shape) - 1
        is_effectively_scalar = concentration.shape[-1] == 1
        if is_scalar:
            return darsia.ScalarImage(concentration, **metadata)
        elif is_effectively_scalar:
            return darsia.ScalarImage(concentration[..., 0], **metadata)
        else:
            return type(img)(concentration, **metadata)

    # ! ---- Inspection routines for debugging ---- ! #

    def _inspect(self, img: np.ndarray, title: str) -> None:
        """Routine allowing for plotting of intermediate results.
        Requires overwrite.

        Parameters
        ----------
        img : np.ndarray
            Image.
        title : str
            Title for the plot.
        """
        if self.verbosity >= 2:
            plt.figure(title)
            plt.imshow(img)

    # ! ---- Pre- and post-processing methods ---- ! #

    def _subtract_background(self, img: darsia.Image) -> np.ndarray:
        """Take difference between input image and cached baseline image.

        Parameters
        ----------
        img : darsia.Image
            Test image.

        Returns
        -------
        np.ndarray
            Difference with background image.
        """

        if self.base is None:
            if self._diff_option == "positive":
                diff = np.clip(img.img, 0, None)
            elif self._diff_option == "negative":
                diff = np.clip(-img.img, 0, None)
            elif self._diff_option == "absolute":
                diff = np.absolute(img.img)
            elif self._diff_option == "plain":
                diff = img.img
            else:
                raise ValueError(f"Diff option {self._diff_option} not supported")
        else:
            if self._diff_option == "positive":
                diff = np.clip(img.img - self.base.img, 0, None)
            elif self._diff_option == "negative":
                diff = np.clip(self.base.img - img.img, 0, None)
            elif self._diff_option == "absolute":
                diff = skimage.util.compare_images(
                    img.img, self.base.img, method="diff"
                )
            elif self._diff_option == "plain":
                diff = img.img - self.base.img
            else:
                raise ValueError(f"Diff option {self._diff_option} not supported")

        return diff

    def _reduce_signal(self, img: np.ndarray) -> np.ndarray:
        """Make a scalar image from potentially multi-colored image.

        Parameters
        ----------
        img : np.ndarray
            Image.

        Returns
        -------
        np.ndarray
            Monochromatic reduction of the array.
        """
        if self.signal_reduction is None:
            return img
        else:
            return self.signal_reduction(img)

    def _clean_signal(self, img: np.ndarray) -> np.ndarray:
        """Apply cleaning thresholds.

        Parameters
        ----------
        img : np.ndarray
            Input image.

        Returns
        -------
        np.ndarray
            Cleaned image.
        """
        return (
            img
            if self.threshold_cleaning_filter is None
            else np.clip(img - self.threshold_cleaning_filter, 0, None)
        )

    def _balance_signal(self, img: np.ndarray) -> np.ndarray:
        """Routine responsible for rescaling wrt segments.

        Here, it is assumed that only one segment is present.
        Thus, no rescaling is performed.

        Parameters
        ----------
        img : np.ndarray
            Image.

        Returns
        -------
        np.ndarray
            Balanced image.
        """
        return img if self.balancing is None else self.balancing(img)

    def _restore_signal(self, signal: np.ndarray) -> np.ndarray:
        """Apply restoration.

        Parameters
        ----------
        signal : np.ndarray
            Input signal.

        Returns
        -------
        np.ndarray
            Smooth signal.
        """
        return signal if self.restoration is None else self.restoration(signal)

    def _convert_signal(self, signal: np.ndarray, diff: np.ndarray) -> np.ndarray:
        """Postprocessing routine, essentially converting a continuous
        signal into physical data (binary, continuous concentration etc.)

        Parameters
        ----------
        signal : np.ndarray
            Clean continous signal with values
            in the range between 0 and 1.
        diff : np.ndarray
            Original difference of images, allowing
            to extract new information besides the signal.

        Returns
        -------
        np.ndarray
            Physical data.
        """
        return signal if self.model is None else self.model(signal)


class PriorPosteriorConcentrationAnalysis(ConcentrationAnalysis):
    """Special case of the ConcentrationAnalysis performing a
    prior-posterior analysis, i.e., allowing to review the
    conversion performed through a prior model.

    """

    def __init__(
        self,
        base: Union[
            darsia.Image,
            list[darsia.Image],
        ],
        signal_reduction: darsia.SignalReduction,
        balancing: Optional[darsia.Model],
        restoration: Optional[Union[darsia.Restoration, darsia.Model]],
        prior_model: darsia.Model,
        posterior_model: darsia.Model,
        labels: Optional[darsia.Image] = None,
        **kwargs,
    ) -> None:
        # Cache the posterior model
        self.posterior_model = posterior_model

        # Define the concentration analysis (note the prior_model is stored under self.model)
        super().__init__(
            base,
            signal_reduction,
            balancing,
            restoration,
            prior_model,
            labels,
            **kwargs,
        )

    def _convert_signal(self, signal: np.ndarray, diff: np.ndarray) -> np.ndarray:
        """Postprocessing routine, essentially converting a continuous
        signal into physical data (binary, continuous concentration etc.)
        Use a prior-posterior approach, allowing to review the prior choice.

        Parameters
        ----------
        signal : np.ndarray
            Mooth signal.
        diff : np.ndarray
            Original difference of images, allowing
            to extract new information besides the signal.

        Returns
        -------
        np.ndarray
            Physical data.
        """
        # Determine prior
        prior = self.model(signal, self.mask)

        # Determine posterior
        posterior = self.posterior_model(signal, prior, diff)

        if self.verbosity >= 2:
            plt.figure("Prior")
            plt.imshow(prior)
            plt.figure("Posterior")
            plt.imshow(posterior)

        return posterior
