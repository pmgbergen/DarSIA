"""TV denoising for numpy arrays allowing for heterogeneous weights."""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import skimage
from numba import njit

import darsia


@njit(cache=True, fastmath=True)
def _isotropic_shrinkage(dub, d, b, threshold):  # pragma: no cover
    """Isotropic shrinkage of ``dub`` = Du + b by the scalar ``threshold`` = mu / ell,
    into ``d`` and ``b``: all three of the shape ``(pixels, dim)``, one row per pixel,
    for any dim; compiled for the float dtypes it meets:

    s = np.linalg.norm(dub, 2, axis=-1)
    shrinkage_factor = np.maximum(s - threshold, 0) / (s + 1e-18)
    d = dub * shrinkage_factor[..., None]
    b = dub - d

    """
    for p in range(dub.shape[0]):
        s = 0
        for k in range(dub.shape[1]):
            s += dub[p, k] ** 2
        s = s**0.5
        shrinkage = max(s - threshold, 0) / (s + 1e-18)
        for k in range(dub.shape[1]):
            d[p, k] = dub[p, k] * shrinkage
            b[p, k] = dub[p, k] * (1 - shrinkage)


def _in_dtype(value: float | np.ndarray, dtype: np.dtype) -> float | np.ndarray:
    """``value`` for arithmetic with arrays of the float ``dtype``: an array cast to it
    (no copy if it has it already), a scalar as a Python float, which does not promote
    float32 arrays (an ``np.float64`` scalar does, under NumPy 2)."""
    if np.ndim(value) > 0:
        return np.asarray(value, dtype=dtype)
    return float(value)


def split_bregman_tvd(
    img: np.ndarray,
    mu: Union[float, np.ndarray] = 1.0,
    omega: Union[float, np.ndarray] = 1.0,
    ell: Optional[Union[float, np.ndarray]] = None,
    dim: int = 2,
    max_num_iter: int = 100,
    eps: Optional[float] = None,
    x0: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    isotropic: bool = False,
    verbose: Union[bool, int] = False,
    solver: darsia.Solver | None = None,
    adaptive=None,
) -> np.ndarray:
    """Split Bregman algorithm for TV denoising.

    The Bregman iteration introduces a regularization term to the TV denoising allowing
    for a split of the problem into two subproblems. The first subproblem is a
    diffusion equation with a mass penalization term, the second subproblem is a
    shrinkage step. The regularization term is weighted by the parameter ell.

    Parameters
    ----------
    img : array
        Image array: a single-channel field with ``dim`` axes. Integers are scaled to
        [0, 1] as in scikit-image (``img_as_float``); the iteration runs in the float
        dtype of the image (float32 stays float32).
    mu : float or array
        TV penalization parameter. An array is for the anisotropic method only: it
        weights the face to the next pixel along each axis by the value of the pixel
        itself (one-sided). Arrays of ``mu``, ``omega`` and ``ell`` are cast to the
        dtype of the iteration.
    omega : float or array
        Mass penalization parameter.
    ell : float or array
        Regularization parameter; an array as for ``mu``.
    dim : int
        Spatial dimension of the image.
    max_num_iter : int
        Maximum number of iterations.
    eps : float
        Tolerance for relative increment of the energy functional.
    x0 : tuple of arrays, optional
        Initial guess for image and split Bregman
        variables.
    isotropic : bool
        Whether to use isotropic TV denoising.
    verbose : bool, int
        Verbosity (frequency if int).
    solver : darsia.Solver, optional
        Solver of the inner linear system; a fresh ``darsia.GaussSeidel()`` (one
        red-black sweep) per call if None.
    adaptive : lambda, Optional
        Adaptivity schedule.

    Returns
    -------
    array
        Denoised image, in the dtype of ``img``.

    Raises
    ------
    ValueError
        If ``img`` does not have ``dim`` axes (e.g. a field with channels), or if the
        isotropic method gets an array ``mu`` or ``ell``, or ``adaptive``.
    """
    if img.ndim != dim:
        raise ValueError(
            f"split_bregman_tvd takes a single-channel field with {dim} axes, "
            f"got the shape {img.shape}."
        )
    if isotropic and (np.ndim(mu) > 0 or np.ndim(ell) > 0 or adaptive is not None):
        raise ValueError(
            "isotropic split Bregman takes a scalar mu and ell (no adaptive ell); "
            "weights per pixel need a projection to the faces, not supported yet."
        )

    # Keep track of the input type; integers are scaled to [0, 1] as in scikit-image, and
    # float32 / float64 are kept. From here on everything uses this image.
    img_dtype = img.dtype
    img = skimage.img_as_float(img)

    # Norm of the input image for the convergence check
    img_nrm = np.linalg.norm(img)

    # Feed the solver with parameters, follow the suggestion to use double the weight
    # for the diffusion coefficient if no value is provided. The coefficients in the
    # dtype of the image, so that they do not promote float32 to float64.
    if ell is None:
        ell = 2 * mu
    mu, omega, ell = (_in_dtype(value, img.dtype) for value in (mu, omega, ell))
    if solver is None:
        solver = darsia.GaussSeidel()
    solver.update_params(
        mass_coeff=omega,
        diffusion_coeff=ell,
        dim=dim,
    )

    # Define energy functional for verbose: the energy minimized,
    # 1/2 sum omega (x - f)^2 + sum mu |grad x|, with the 2-norm if isotropic.
    def _functional(x: np.ndarray) -> float:
        grad = darsia.gradient(x)
        tv = np.linalg.norm(grad, axis=-1) if isotropic else np.abs(grad).sum(axis=-1)
        return float(0.5 * np.sum(omega * (x - img) ** 2) + np.sum(mu * tv))

    # Define shrinkage operator (shrinks element-wise by k)
    def _shrink(x: np.ndarray, k: Union[float, np.ndarray]) -> np.ndarray:
        return np.maximum(np.abs(x) - k, 0) * np.sign(x)

    # Define right hand side function: omega f + ell D'(d - b), with D' the adjoint of
    # the gradient, i.e., minus darsia.divergence.
    def _rhs_function(dt: np.ndarray, bt: np.ndarray, ellt) -> np.ndarray:
        ell_per_component = ellt[..., None] if isinstance(ellt, np.ndarray) else ellt
        flux = ell_per_component * (bt - dt)
        return np.multiply(omega, img) + darsia.divergence(flux)

    # Define initial guess if provided, otherwise start with input image and allovate
    # zero arrays for the split Bregman variables.
    if x0 is not None:
        img0, d0, b0 = x0
        img_iter = skimage.img_as_float(img0).astype(img.dtype, copy=False)
        # Contiguous, so that the (pixels, dim) views of the shrinkage write into them.
        d = np.ascontiguousarray(d0, dtype=img.dtype)
        b = np.ascontiguousarray(b0, dtype=img.dtype)
    else:
        img_iter = img.copy()
        d = np.zeros((*img.shape, dim), dtype=img.dtype)
        b = np.zeros((*img.shape, dim), dtype=img.dtype)

    if verbose if isinstance(verbose, bool) else verbose > 0:
        print(f"The energy functional starts at {_functional(img)}")

    # Bregman iterations
    for iter in range(max_num_iter):

        # First step - solve the stabilized diffusion system.
        # TODO: Moderate bottleneck - takes ca. 75% CPU time per iteration
        img_new = solver(x0=img_iter, rhs=_rhs_function(d, b, ell))

        # Second step - shrinkage of Du + b, with D the gradient whose adjoint enters the
        # right hand side.
        grad = darsia.gradient(img_new)
        if isotropic:
            _isotropic_shrinkage(
                (grad + b).reshape(-1, dim),
                d.reshape(-1, dim),
                b.reshape(-1, dim),
                mu / ell,
            )

        else:
            for j in range(dim):
                dub = grad[..., j] + b[..., j]
                d[..., j] = _shrink(dub, mu / ell)
                b[..., j] = dub - d[..., j]

        # Update ell
        if adaptive is not None and adaptive(iter):
            ell = 1.0 / np.maximum(np.linalg.norm(grad, ord=1, axis=-1), 1e-12)
            solver.update_params(
                mass_coeff=omega,
                diffusion_coeff=ell,
                dim=dim,
            )

        # Monitor performance
        relative_increment = np.linalg.norm(img_new - img_iter) / img_nrm
        if verbose if isinstance(verbose, bool) else iter % verbose == 0:
            print(
                f"""Split Bregman iteration {iter} - """
                f"""relative increment: {relative_increment}, """
                f"""energy functional: {_functional(img_new)}"""
            )

        # Update of result
        img_iter = img_new.copy()

        # Convergence check
        if eps is not None:
            if relative_increment < eps:
                break

    return darsia.convert_dtype(img_iter, img_dtype)
