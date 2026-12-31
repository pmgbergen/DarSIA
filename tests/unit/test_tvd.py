"""TVD: properties of the minimizer, whatever the solver.

Total variation denoising minimizes ``E(u) = 1/2 sum omega (u - f)^2 + sum mu |grad
u|``. The tests check properties of the minimizer, not of an algorithm, so they hold
for today's split Bregman as for a later solver (another inner solver, compiled
kernels, a primal-dual method); only the calls change:

- ``mu / omega`` is a length in pixels: a disk of radius R and contrast 1 keeps the
  value ``1 - 2 mu / (omega R)`` under isotropic TV, also when centered on the image
  border (the boundary condition mirrors the image there);
- the minimizer keeps the omega-weighted mean (a constant shift leaves the TV as it is);
- it reaches the energy of an independent solver (Chambolle, scikit-image);
- TV inpainting (omega = 0 in the holes) of constant data gives that constant;
- a call does not depend on the calls before it;
- split Bregman refuses a field with channels;
- isotropic split Bregman takes float32 and any dim (a field constant along the third
  axis gives the 2D result in each slice), and refuses a mu or ell per pixel;
- split Bregman takes 8-bit images (scaled to [0, 1], as scikit-image) and computes in
  float32 for float32 input.

Tests marked ``xfail(strict=True)`` fail with today's code for the reason they name,
and pass once it is removed; strict, so pytest reports the fix and the marker comes
off. Each names the exception it expects, so a failure of another kind still fails.
"""

import numpy as np
import pytest
import skimage

import darsia

RADIUS = 15
"""Radius of the disk [px]."""
LENGTH = 1.5
"""The length mu / omega [px]."""
EXPECTED = 1 - 2 * LENGTH / RADIUS
"""The value inside the disk after isotropic TV: 0.8."""
CHECKERBOARD = (
    "one Jacobi sweep per Bregman iteration (the default solver) leaves a checkerboard "
    "where omega = 0"
)


def _disk(position: str) -> tuple[np.ndarray, np.ndarray]:
    """A disk of value 1 on 0, and its inner half (one value there by the theory): at
    the center of the image, or centered on the mirror line of the boundary condition,
    half a pixel above the first row, where the half disk inside acts as a whole one."""
    rows, cols = np.indices((80, 80))
    center_row = 40 if position == "center" else -0.5
    distance = np.hypot(rows - center_row, cols - 40)
    return (distance < RADIUS).astype(np.float64), distance < RADIUS / 2


def _field() -> np.ndarray:
    """Two steps that reach the first row and the first column, and noise."""
    rows, cols = np.indices((48, 48))
    noise = np.random.default_rng(0).standard_normal((48, 48))
    return (cols < 15) + 0.5 * (rows < 8) + 0.05 * noise


def _pores(shape: tuple[int, int]) -> np.ndarray:
    """Three quarters of the pixels, at random: the pixels with data."""
    return np.random.default_rng(2).random(shape) > 0.25


def _isotropic_energy(u: np.ndarray, f: np.ndarray, mu: float) -> float:
    """``1/2 sum (u - f)^2 + mu sum |grad u|``, isotropic, with forward differences
    (0 in the last row and column), as Chambolle and split Bregman discretize it."""
    gradient = [
        np.diff(u, axis=axis, append=np.take(u, [-1], axis=axis)) for axis in (0, 1)
    ]
    return float(0.5 * np.sum((u - f) ** 2) + mu * np.sum(np.hypot(*gradient)))


def test_chambolle_weight_is_the_length():
    """Chambolle's weight is mu / omega, in pixels: today's meaning of the config key
    ``weight`` for ``method = "chambolle"``."""
    disk, inside = _disk("center")
    restored = darsia.TVD(
        method="chambolle", weight=LENGTH, max_num_iter=2000, eps=1e-8
    )(disk)
    assert restored[inside].mean() == pytest.approx(EXPECTED, abs=0.01)


@pytest.mark.parametrize("position", ["center", "border"])
@pytest.mark.parametrize("omega", [1.0, 2.0])
def test_split_bregman_length_is_mu_over_omega(position, omega):
    """Only the ratio mu / omega counts, and it is the length of the theory, also at
    the border."""
    disk, inside = _disk(position)
    restored = darsia.split_bregman_tvd(
        disk,
        mu=LENGTH * omega,
        omega=omega,
        ell=omega,
        isotropic=True,
        max_num_iter=300,
        solver=darsia.Jacobi(maxiter=10),
    )
    assert restored[inside].mean() == pytest.approx(EXPECTED, abs=0.01)


@pytest.mark.parametrize("omega, isotropic", [("uniform", True), ("pores", False)])
def test_split_bregman_keeps_the_weighted_mean(omega, isotropic):
    """At the minimum, sum omega (u - f) = 0: a constant shift of u changes only the
    data term. With the pores as omega, the mean over the pores is kept."""
    f = _field()
    weight = np.ones(f.shape) if omega == "uniform" else _pores(f.shape) * 1.0
    restored = darsia.split_bregman_tvd(
        f,
        mu=0.5,
        omega=weight,
        ell=1.0,
        isotropic=isotropic,
        max_num_iter=1000,
        eps=None,
        solver=darsia.Jacobi(maxiter=10),
    )
    shift = np.sum(weight * (restored - f)) / np.sum(weight)
    assert shift == pytest.approx(0, abs=1e-6)


def test_split_bregman_reaches_the_minimum():
    """Isotropic split Bregman reaches the energy of Chambolle (scikit-image), an
    independent solver of the same discrete problem."""
    f = _field()
    mu = 0.5
    restored = darsia.split_bregman_tvd(
        f,
        mu=mu,
        omega=1.0,
        ell=1.0,
        isotropic=True,
        max_num_iter=1000,
        eps=None,
        solver=darsia.Jacobi(maxiter=10),
    )
    reference = darsia.TVD(
        method="chambolle", weight=mu, max_num_iter=20000, eps=1e-12
    )(f)
    assert _isotropic_energy(restored, f, mu) == pytest.approx(
        _isotropic_energy(reference, f, mu), rel=1e-3
    )


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=CHECKERBOARD)
def test_tv_inpainting_of_constant_data_gives_the_constant():
    """With omega = 0 in the holes and the data 1 elsewhere, the minimizer is 1
    everywhere (no total variation, no data error), with the default solver and number
    of iterations. Off by 1.1 today (one Jacobi sweep); 6e-4 with one red-black
    Gauss-Seidel sweep."""
    pores = _pores((48, 48))
    data = np.where(pores, 1.0, 0.0)
    restored = darsia.split_bregman_tvd(data, mu=0.5, omega=pores * 1.0, ell=1.0)
    assert np.abs(restored - 1).max() < 1e-2


def test_split_bregman_call_does_not_depend_on_earlier_calls():
    """With the default solver, the same call gives the same result after a call with
    another penalty ell as with a fresh solver."""
    signal = np.random.default_rng(0).random((32, 32))
    darsia.split_bregman_tvd(signal, mu=0.1, ell=0.73, max_num_iter=10)
    after_another_call = darsia.split_bregman_tvd(
        signal, mu=0.1, ell=0.11, max_num_iter=10
    )
    with_a_fresh_solver = darsia.split_bregman_tvd(
        signal, mu=0.1, ell=0.11, max_num_iter=10, solver=darsia.Jacobi()
    )
    np.testing.assert_allclose(after_another_call, with_a_fresh_solver)


def test_split_bregman_takes_a_single_channel():
    """A field with channels is refused, not restored with its channels coupled."""
    with pytest.raises(ValueError, match="single-channel"):
        darsia.split_bregman_tvd(np.zeros((8, 8, 3)), max_num_iter=1)


def test_isotropic_split_bregman_takes_float32():
    """A float32 signal gives the float64 result in float32."""
    signal = np.random.default_rng(1).random((16, 16))

    def restore(values: np.ndarray) -> np.ndarray:
        return darsia.split_bregman_tvd(
            values,
            mu=0.1,
            isotropic=True,
            max_num_iter=5,
            solver=darsia.Jacobi(maxiter=10),
        )

    restored = restore(signal.astype(np.float32))
    assert restored.dtype == np.float32
    np.testing.assert_allclose(restored, restore(signal), atol=1e-5)


@pytest.mark.parametrize("weight", ["mu", "ell", "adaptive"])
def test_isotropic_split_bregman_refuses_a_weight_per_pixel(weight):
    """A weight of the gradient term lives on the faces between pixels; isotropic split
    Bregman refuses one per pixel (the adaptive ell is one)."""
    signal = np.zeros((8, 8))
    per_pixel = {
        "mu": {"mu": np.full(signal.shape, 0.1)},
        "ell": {"ell": np.full(signal.shape, 0.2)},
        "adaptive": {"adaptive": lambda iteration: True},
    }[weight]
    with pytest.raises(ValueError, match="scalar mu and ell"):
        darsia.split_bregman_tvd(signal, isotropic=True, max_num_iter=1, **per_pixel)


def test_isotropic_split_bregman_in_3d():
    """A field constant along the third axis gives the 2D result in each slice: its 3D
    total variation is the 2D one times the number of slices."""
    rows, cols = np.indices((24, 24))
    noise = np.random.default_rng(0).standard_normal((24, 24))
    field = (cols < 9) + 0.5 * (rows < 5) + 0.05 * noise

    def restore(values: np.ndarray) -> np.ndarray:
        return darsia.split_bregman_tvd(
            values,
            mu=0.5,
            omega=1.0,
            ell=1.0,
            dim=values.ndim,
            isotropic=True,
            max_num_iter=100,
            solver=darsia.Jacobi(maxiter=50),
        )

    stacked = restore(np.repeat(field[:, :, None], 3, axis=2))
    planar = np.broadcast_to(restore(field)[:, :, None], stacked.shape)
    np.testing.assert_allclose(stacked, planar, atol=1e-6)


@pytest.mark.parametrize("isotropic", [True, False])
def test_split_bregman_takes_8_bit_input(isotropic):
    """An 8-bit image is scaled to [0, 1] as in scikit-image: the result is the one of
    the scaled image, back in 8 bits."""
    cols = np.indices((16, 16))[1]
    noise = np.random.default_rng(2).standard_normal((16, 16))
    field = skimage.img_as_ubyte(np.clip(0.2 + 0.6 * (cols < 7) + 0.05 * noise, 0, 1))

    def restore(values: np.ndarray) -> np.ndarray:
        return darsia.split_bregman_tvd(
            values, mu=0.1, isotropic=isotropic, max_num_iter=5, solver=darsia.Jacobi()
        )

    restored = restore(field)
    assert restored.dtype == np.uint8
    np.testing.assert_array_equal(
        restored, skimage.img_as_ubyte(restore(skimage.img_as_float(field)))
    )


class _RecordingJacobi(darsia.Jacobi):
    """``darsia.Jacobi`` that records the dtypes of its input and result."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.dtypes: set[np.dtype] = set()

    def __call__(self, x0: np.ndarray, rhs: np.ndarray, h: float = 1.0) -> np.ndarray:
        result = super().__call__(x0=x0, rhs=rhs, h=h)
        self.dtypes |= {x0.dtype, rhs.dtype, result.dtype}
        return result


@pytest.mark.parametrize("isotropic", [True, False])
def test_split_bregman_works_in_float32(isotropic):
    """float32 input stays float32 throughout: neither a float64 array omega nor an
    np.float64 mu promotes the arrays of the inner solver."""
    signal = np.random.default_rng(3).random((16, 16)).astype(np.float32)
    omega = np.random.default_rng(4).random((16, 16)) + 0.5
    solver = _RecordingJacobi()
    restored = darsia.split_bregman_tvd(
        signal,
        mu=np.float64(0.1),
        omega=omega,
        isotropic=isotropic,
        max_num_iter=3,
        solver=solver,
    )
    assert solver.dtypes == {np.dtype(np.float32)}
    assert restored.dtype == np.float32
