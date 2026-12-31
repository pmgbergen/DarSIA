"""Linear solvers for ``mass_coeff * x - diffusion_coeff * laplace(x) = rhs``."""

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.sparse.linalg as spsla

import darsia


def _neumann(n: int) -> sps.csr_matrix:
    """The 1D Laplacian with no flux across the ends: -1, 2, -1, and 1 in the
    corners."""
    laplacian = sps.diags(
        [-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]
    ).tolil()
    laplacian[0, 0] = laplacian[-1, -1] = 1
    return laplacian.tocsr()


def _direct(rhs: np.ndarray, mass: np.ndarray, ell: float, h: float) -> np.ndarray:
    """The solution of ``mass * x - ell * laplace(x) = rhs`` by a sparse direct solve,
    with the neighbors of darsia.Jacobi: a pixel at the border counts itself as its
    missing neighbor (no flux across the border)."""
    rows, cols = rhs.shape
    laplacian = sps.kron(_neumann(rows), sps.eye(cols)) + sps.kron(
        sps.eye(rows), _neumann(cols)
    )
    matrix = sps.diags(mass.ravel()) + ell / h**2 * laplacian
    return spsla.spsolve(matrix.tocsc(), rhs.ravel()).reshape(rhs.shape)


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


def test_jacobi_keeps_float32():
    """A float32 system stays float32: neither Python-float coefficients nor a float64
    array coefficient promote it, and the result is the float64 one to float32
    precision."""
    rhs = np.random.default_rng(0).random((12, 12))
    mass = np.random.default_rng(1).random((12, 12)) + 0.5
    solver = darsia.Jacobi(maxiter=5)
    solver.update_params(mass_coeff=mass, diffusion_coeff=0.73, dim=2)
    single = rhs.astype(np.float32)
    restored = solver(x0=single, rhs=single)
    assert restored.dtype == np.float32
    np.testing.assert_allclose(restored, solver(x0=rhs, rhs=rhs), rtol=1e-5)
    solver.update_params(mass_coeff=1.0)
    assert solver(x0=single, rhs=single).dtype == np.float32


@pytest.mark.parametrize("tol", [None, 1e-13])
@pytest.mark.parametrize("name", ["Jacobi", "GaussSeidel"])
def test_solvers_converge_to_the_direct_solve(name, tol):
    """Jacobi and GaussSeidel converge to the solution of their system, with a mass
    coefficient per pixel and a mesh diameter: the system of a sparse direct solve."""
    rhs = np.random.default_rng(0).random((16, 12))
    mass = np.random.default_rng(1).random((16, 12)) + 0.5
    solver = getattr(darsia, name)(maxiter=1000, tol=tol)
    solver.update_params(mass_coeff=mass, diffusion_coeff=0.73, dim=2)
    np.testing.assert_allclose(
        solver(x0=rhs, rhs=rhs, h=0.5), _direct(rhs, mass, 0.73, 0.5), rtol=1e-9
    )


def test_gauss_seidel_keeps_float32_and_its_start():
    """A float32 system stays float32, as with Jacobi, and the initial guess is not
    overwritten (split Bregman measures its increment against it)."""
    rhs = np.random.default_rng(0).random((12, 12))
    mass = np.random.default_rng(1).random((12, 12)) + 0.5
    solver = darsia.GaussSeidel(maxiter=5)
    solver.update_params(mass_coeff=mass, diffusion_coeff=0.73, dim=2)
    single = rhs.astype(np.float32)
    start = single.copy()
    restored = solver(x0=single, rhs=single)
    assert restored.dtype == np.float32
    np.testing.assert_allclose(restored, solver(x0=rhs, rhs=rhs), rtol=1e-5)
    np.testing.assert_array_equal(single, start)
