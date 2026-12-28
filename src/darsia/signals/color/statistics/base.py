"""Base class of colour statistics; the families are in the Notes of `ColorStatistics`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PAIRS = ((0, 1), (0, 2), (1, 2))
"""Channel pairs (r-g, r-b, g-b) of the colour planes in figures."""


class ParameterLayout:
    """Named fields of the flat parameter vector of a color statistic.

    The single place where a statistic declares what each entry of its vector means:
    the parameter names, the packing in `ColorStatistics.fit` and every read derive
    from it. A field is one value (size 1) or one color (size 3, the channels r, g,
    b, named ``<field>_r``, ``<field>_g``, ``<field>_b``).

    Example: ``ParameterLayout((("median", 3), ("noise", 1)))`` has the parameter
    names ``median_r, median_g, median_b, noise``.

    """

    def __init__(self, fields: Sequence[tuple[str, int]] = ()) -> None:
        """Declare the fields.

        Parameters
        ----------
        fields : Sequence[tuple[str, int]]
            Name and size (1 or 3) of each field, in the order of the vector.

        Raises
        ------
        ValueError
            If a size is not 1 or 3, or two parameter names coincide.

        """
        self.fields = tuple((str(name), int(size)) for name, size in fields)
        self._keys: dict[str, int | slice] = {}
        names: list[str] = []
        for name, size in self.fields:
            if size == 1:
                self._keys[name] = len(names)
                names.append(name)
            elif size == 3:
                self._keys[name] = slice(len(names), len(names) + 3)
                names.extend(f"{name}_{c}" for c in "rgb")
            else:
                raise ValueError(f"Field {name!r} has size {size}; must be 1 or 3.")
        if len(set(names)) < len(names) or len(self._keys) < len(self.fields):
            raise ValueError(f"Parameter names must be unique, got {names}.")
        self.names = tuple(names)
        """Parameter names, in the order of the vector."""
        self.size = len(names)
        """Number of parameters."""
        self.colors = tuple(name for name, size in self.fields if size == 3)
        """Names of the color fields (size 3)."""

    def _key(self, field: str) -> int | slice:
        """Index or slice of a field in the vector."""
        try:
            return self._keys[field]
        except KeyError:
            raise ValueError(
                f"Unknown parameter field {field!r}; fields: {list(self._keys)}."
            ) from None

    def get(self, params: np.ndarray, field: str, axis: int = 0) -> np.ndarray:
        """One field of parameters (a view).

        Parameters
        ----------
        params : np.ndarray
            Parameters with the vector along `axis`: (P, ...) for ``axis=0``, e.g. one
            group (P,) or a grid of patches (P, R, C); (..., P) for ``axis=-1``, e.g.
            per color (N, P) in `ScalarColorStatistics.evaluate`. For ``axis=0`` also a
            list with one entry per parameter, e.g. the fields of
            `PatchwiseColorStatistics`.
        field : str
            Field name.
        axis : int
            Axis of the vector, 0 or -1.

        Returns
        -------
        np.ndarray
            A value field: (...). A color field: (3, ...) for ``axis=0``, (..., 3)
            for ``axis=-1``.

        Raises
        ------
        ValueError
            If the field is unknown or `axis` is not 0 or -1.

        """
        key = self._key(field)
        if axis == 0:
            return params[key]
        if axis == -1:
            return params[..., key]
        raise ValueError(f"axis must be 0 or -1, got {axis}.")

    def pack(self, **values: np.ndarray | float) -> np.ndarray:
        """The vector (P,) from the values of all fields.

        Parameters
        ----------
        **values : np.ndarray | float
            One value per field: a number for a value field, three for a color field.

        Returns
        -------
        np.ndarray
            Parameters (P,), in the order of `names`.

        Raises
        ------
        ValueError
            If a field is missing, unknown or has the wrong size.

        """
        missing = [name for name in self._keys if name not in values]
        unknown = [name for name in values if name not in self._keys]
        if missing or unknown:
            raise ValueError(
                f"pack needs exactly the fields {list(self._keys)}; missing "
                f"{missing}, unknown {unknown}."
            )
        parts = []
        for name, size in self.fields:
            part = np.ravel(np.asarray(values[name], dtype=float))
            if part.size != size:
                raise ValueError(
                    f"Field {name!r} needs {size} values, got {part.size}."
                )
            parts.append(part)
        return np.concatenate(parts) if parts else np.zeros(0)


class ColorStatistics(ABC):
    r"""Parameters of a group of pixel colours; base of the three families.

    Notes
    -----
    A group :math:`G` is a set of pixels whose colours :math:`c_i \in \mathbb{R}^3`
    follow one distribution, e.g. one label in one patch (`PatchwiseColorStatistics`).
    A subclass defines

    - shared parameters :math:`\eta` (`fit_shared`), from all groups of a label;
    - group parameters :math:`\theta_G \in \mathbb{R}^P` (`fit`), a flat vector, so
      that it can be interpolated in space. Its fields are declared once in `layout`
      (`ParameterLayout`), from which `parameter_names` follow; packing and reads go
      through the layout, never through positions.

    **Families.** How a colour distribution is analysed decides how its parameters
    follow a light :math:`c \mapsto D c`, :math:`D = \operatorname{diag}(L_r, L_g,
    L_b)`, and so what they are used for:

    - *marginal* (`MarginalColorStatistics`): per-channel 1-D statistics (medians,
      quantiles, `ChannelQuantiles`). They keep their
      order under a positive gain and follow a coloured light exactly,
      :math:`q \mapsto D q`: the basis to estimate the light
      (:class:`~darsia.ColorStatisticsIlluminationCorrection`);
    - *scalar* (`ScalarColorStatistics`): colours condensed to a distance from a
      typical colour, scored in [0, 1] (image porosity). Euclidean distances follow
      only a grey light, :math:`D = \lambda I`; a coloured light stretches them
      unevenly and rotates a colour axis;
    - *joint* (`JointColorStatistics`): structures in 3-D colour space (a principal
      axis, histograms, colour paths), coupling hue and brightness; they rotate under
      a coloured light. Points along a group's own axis (`AxisQuantiles`) follow any
      affine map of line-shaped colors exactly.

    Statistics used to estimate a per-channel light must therefore be marginal; joint
    ones can tell a light that also mixes the channels.

    **Median.** Every family centres a group at its marginal median
    :math:`m = (\operatorname{med}_i c_{i,r}, \operatorname{med}_i c_{i,g},
    \operatorname{med}_i c_{i,b})`: three 1-D medians, robust against outliers, but for
    a group of two colour populations possibly the colour of neither. It follows a
    per-channel light exactly in every family. `median` reads it: the color field
    ``median`` of the scalar and joint statistics, the level 50 of `ChannelQuantiles`.

    **Channel quantiles.** Per-channel quantiles :math:`q_\alpha = (P_\alpha c_r,
    P_\alpha c_g, P_\alpha c_b)`, three per level :math:`\alpha`, are the parameters of
    `ChannelQuantiles`. Like the median they follow a per-channel light exactly, but
    describe darker or brighter colors of the group (e.g. its grains). They do not
    enter a score.

    """

    layout: ParameterLayout = ParameterLayout()
    """Fields of the parameters of one group (default: none)."""

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Names of the parameters of one group, in the order of the fitted vector."""
        return self.layout.names

    @property
    def num_parameters(self) -> int:
        """Number of parameters of one group."""
        return self.layout.size

    def median(self, params: np.ndarray) -> np.ndarray:
        """The median color, the centre of a group, read from fitted parameters.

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
            If the statistic does not store the median (no color field ``median``).

        """
        return self.layout.get(params, "median")

    def fit_shared(self, groups: list[np.ndarray]) -> np.ndarray:
        """Shared parameters of several groups of colours (default: none).

        Parameters
        ----------
        groups : list[np.ndarray]
            Colours (N_i, 3) of each group.

        Returns
        -------
        np.ndarray
            Shared parameters (S,).

        """
        return np.zeros(0)

    @abstractmethod
    def fit(self, colors: np.ndarray, shared: np.ndarray) -> np.ndarray:
        """Parameters of one group of colours.

        Parameters
        ----------
        colors : np.ndarray
            Colours (N, 3).
        shared : np.ndarray
            Shared parameters (`fit_shared`).

        Returns
        -------
        np.ndarray
            Parameters (P,), packed by `layout`.

        """

    def plot_overlay(
        self,
        pairs: list[Axes],
        marginals: list[Axes],
        params: np.ndarray,
        shared: np.ndarray,
    ) -> None:
        """Draw the model of one group over its colours (default: nothing).

        Used by `PatchwiseColorStatistics.patch_figure`. Everything drawn is an
        orthogonal projection of the model in colour space: onto the colour planes
        of `PAIRS` and onto the channel axes.

        Parameters
        ----------
        pairs : list[Axes]
            Three axes, the colour planes of `PAIRS` (first channel horizontal).
        marginals : list[Axes]
            Three axes, the channels r, g, b (horizontal).
        params : np.ndarray
            Parameters (P,) of the group.
        shared : np.ndarray
            Shared parameters.

        """


def linear_score(
    distance: np.ndarray, noise: np.ndarray, key: np.ndarray
) -> np.ndarray:
    """Linear score of distances: 1 up to `noise`, 0 from `key` on.

    A degenerate range (`key <= noise`, no outliers) scores 1 everywhere.

    Parameters
    ----------
    distance : np.ndarray
        Distances (N,).
    noise, key : np.ndarray
        Noise and key distance, scalars or (N,).

    Returns
    -------
    np.ndarray
        Values (N,) in [0, 1].

    """
    width = key - noise
    valid = width > 1e-12
    safe_width = np.where(valid, width, 1.0)
    value = 1.0 - np.clip((distance - noise) / safe_width, 0.0, 1.0)
    return np.where(valid, value, 1.0)


def percentiles(values: np.ndarray, noise: float, key: float) -> tuple[float, float]:
    """Noise and key percentile of values; (0, 0) for no values."""
    if values.size == 0:
        return 0.0, 0.0
    low, high = np.percentile(values, [noise, key])
    return float(low), float(high)
