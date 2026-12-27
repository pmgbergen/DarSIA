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
- the isotropic shrinkage takes float32 and a mu per pixel.

Tests marked ``xfail(strict=True)`` fail with today's code for the reason they name,
and pass once it is removed; strict, so pytest reports the fix and the marker comes
off. Each names the exception it expects, so a failure of another kind still fails.
"""

import inspect

import numpy as np
import pytest

import darsia

RADIUS = 15
"""Radius of the disk [px]."""
LENGTH = 1.5
"""The length mu / omega [px]."""
EXPECTED = 1 - 2 * LENGTH / RADIUS
"""The value inside the disk after isotropic TV: 0.8."""
ADJOINT = (
    "the divergence of split_bregman_tvd is not the adjoint of its gradient in the first "
    "row and column (backward_diff / forward_diff)"
)
CHECKERBOARD = (
    "one Jacobi sweep per Bregman iteration (the default solver) leaves a checkerboard "
    "where omega = 0"
)
SHARED = (
    "the default solver is one Jacobi shared by every call, and it keeps the diagonal of "
    "its first call"
)
SHRINKAGE = (
    "the compiled isotropic shrinkage has a fixed float64 signature with a scalar "
    "threshold"
)


def _clear_default_solver() -> None:
    """Forget what the default solver of split_bregman_tvd cached (today one shared
    Jacobi); nothing to do once there is no shared default."""
    default = inspect.signature(darsia.split_bregman_tvd).parameters["solver"].default
    cache = getattr(default, "__dict__", {})
    for name in ("const_diag", "const_diag_scaled"):
        cache.pop(name, None)


@pytest.fixture
def default_solver():
    """The default solver of split_bregman_tvd without what earlier calls cached, and
    cleared again afterwards, so tests do not depend on each other and leave no
    diagonal of their shape behind for other test files."""
    _clear_default_solver()
    yield
    _clear_default_solver()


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


@pytest.mark.parametrize(
    "position",
    [
        "center",
        pytest.param(
            "border",
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=ADJOINT),
        ),
    ],
)
@pytest.mark.parametrize("omega", [1.0, 2.0])
def test_split_bregman_length_is_mu_over_omega(position, omega):
    """Only the ratio mu / omega counts, and it is the length of the theory, also at
    the border (theory 0.8; today 0.898 there)."""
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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=ADJOINT)
@pytest.mark.parametrize("omega, isotropic", [("uniform", True), ("pores", False)])
def test_split_bregman_keeps_the_weighted_mean(omega, isotropic):
    """At the minimum, sum omega (u - f) = 0: a constant shift of u changes only the
    data term. With the pores as omega, the mean over the pores is kept. Off by 1.6e-2
    (uniform) and 2.6e-2 (pores) today; below 1e-9 with the divergence fixed."""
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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=ADJOINT)
def test_split_bregman_reaches_the_minimum():
    """Isotropic split Bregman reaches the energy of Chambolle (scikit-image), an
    independent solver of the same discrete problem. 3.1e-2 above it today; 7e-5 with
    the divergence fixed (1000 iterations)."""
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
def test_tv_inpainting_of_constant_data_gives_the_constant(default_solver):
    """With omega = 0 in the holes and the data 1 elsewhere, the minimizer is 1
    everywhere (no total variation, no data error), with the default solver and number
    of iterations. Off by 1.1 today; 2e-3 with one red-black Gauss-Seidel sweep, 6e-4
    with the divergence fixed too."""
    pores = _pores((48, 48))
    data = np.where(pores, 1.0, 0.0)
    restored = darsia.split_bregman_tvd(data, mu=0.5, omega=pores * 1.0, ell=1.0)
    assert np.abs(restored - 1).max() < 1e-2


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=SHARED)
def test_split_bregman_call_does_not_depend_on_earlier_calls(default_solver):
    """The same call gives the same result after a call with another penalty ell as
    from a clean state, with the default solver."""
    signal = np.random.default_rng(0).random((32, 32))
    darsia.split_bregman_tvd(signal, mu=0.1, ell=0.73, max_num_iter=10)
    after_another_call = darsia.split_bregman_tvd(
        signal, mu=0.1, ell=0.11, max_num_iter=10
    )
    _clear_default_solver()
    from_clean_state = darsia.split_bregman_tvd(
        signal, mu=0.1, ell=0.11, max_num_iter=10
    )
    np.testing.assert_allclose(after_another_call, from_clean_state)


@pytest.mark.xfail(strict=True, raises=TypeError, reason=SHRINKAGE)
@pytest.mark.parametrize("case", ["float32 signal", "mu per pixel"])
def test_isotropic_split_bregman_takes_float32_and_mu_per_pixel(case):
    """The isotropic shrinkage takes a float32 signal (the float64 result in float32)
    and a mu per pixel (a constant one gives the result of the scalar)."""
    signal = np.random.default_rng(1).random((16, 16))

    def restore(values: np.ndarray, mu) -> np.ndarray:
        return darsia.split_bregman_tvd(
            values,
            mu=mu,
            isotropic=True,
            max_num_iter=5,
            solver=darsia.Jacobi(maxiter=10),
        )

    expected = restore(signal, 0.1)
    if case == "float32 signal":
        restored = restore(signal.astype(np.float32), 0.1)
        assert restored.dtype == np.float32
        np.testing.assert_allclose(restored, expected, atol=1e-5)
    else:
        restored = restore(signal, np.full(signal.shape, 0.1))
        np.testing.assert_allclose(restored, expected, atol=1e-12)
