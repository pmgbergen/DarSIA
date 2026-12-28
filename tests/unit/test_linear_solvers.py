"""Linear solvers for ``mass_coeff * x - diffusion_coeff * laplace(x) = rhs``."""

import numpy as np

import darsia


def _jacobi(mass_coeff: float, diffusion_coeff: float) -> darsia.Jacobi:
    """A Jacobi of five sweeps with the given coefficients."""
    solver = darsia.Jacobi(maxiter=5)
    solver.update_params(mass_coeff=mass_coeff, diffusion_coeff=diffusion_coeff, dim=2)
    return solver


def test_jacobi_solves_the_system_of_its_current_coefficients():
    """After update_params, a Jacobi that has run before gives the result of a fresh one
    with the new coefficients: it keeps no diagonal from an earlier call."""
    rhs = np.random.default_rng(0).random((12, 12))
    solver = _jacobi(1.0, 0.73)
    solver(x0=rhs, rhs=rhs)
    solver.update_params(mass_coeff=2.0, diffusion_coeff=0.11)
    np.testing.assert_allclose(
        solver(x0=rhs, rhs=rhs), _jacobi(2.0, 0.11)(x0=rhs, rhs=rhs)
    )
