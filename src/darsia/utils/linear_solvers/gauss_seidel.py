"""Red-black Gauss-Seidel solver for linear systems. To be used either as a solver or as
a smoother.

"""

from __future__ import annotations

import functools

import numpy as np

import darsia


class GaussSeidel(darsia.Jacobi):
    """Red-black Gauss-Seidel solver for the problem:
    mass_coeff * x - diffusion_coeff * laplace(x) = rhs

    The system, the diagonal and the neighbors of :class:`darsia.Jacobi`: a pixel at the
    border counts itself as its missing neighbor (no flux across the border). Each sweep
    updates the pixels of one color of a checkerboard (even sum of the indices) from
    their neighbors, then those of the other color from the new values. A pixel couples
    to its neighbors along the axes only, which have the other color, so the two colors
    decouple in any dimension.

    As a smoother, one sweep per outer iteration (e.g., per split Bregman iteration)
    suffices: where the mass coefficient is small, a Jacobi sweep only flips the sign of
    a checkerboard error, while a red-black sweep turns it into a constant.

    """

    def __call__(
        self,
        x0: np.ndarray,
        rhs: np.ndarray,
        h: float = 1.0,
    ) -> np.ndarray:
        """Sweeps of red-black Gauss-Seidel: ``maxiter`` of them, fewer with ``tol``.

        Computes in the dtype of ``x0`` and ``rhs`` (``np.result_type``), as
        :class:`darsia.Jacobi`; ``x0`` is left unchanged. With ``tol``, the sweeps stop
        once the increment of a sweep, relative to the norm of ``x0``, is below it.

        Parameters
        ----------
        x0 : np.ndarray
            Initial guess.
        rhs : np.ndarray
            Right hand side of the linear system.
        h : float
            Mesh diameter.

        Returns
        -------
        np.ndarray
            Approximation to the linear system.
        """
        # The update of Jacobi, x = rhs / diag + neighbors / (diag / coupling), with
        # the diagonal and its ratio to the coupling in the dtype of the system, so
        # that the coefficients do not promote float32 to float64.
        dtype = np.result_type(x0, rhs)
        diag = np.asarray(self._diag(h), dtype=dtype)
        diag_scaled = np.asarray(diag / (self.diffusion_coeff / h**2), dtype=dtype)
        rhs_scaled = np.asarray(rhs / diag, dtype=dtype)

        # Updated in place, so a copy: x0 stays unchanged.
        x = np.array(x0, dtype=dtype)

        # The two colors from the parity of the index sum, as the XOR of the parities
        # per axis: one boolean array, no integer array of the size of the image.
        odd = functools.reduce(
            np.logical_xor,
            (index % 2 == 1 for index in np.indices(x.shape, sparse=True)),
        )
        colors = (~odd, odd)

        for sweep in range(self.maxiter):
            x_old = x.copy() if self.tol is not None else None
            for color in colors:
                np.copyto(
                    x,
                    rhs_scaled + np.divide(self._neighbor_accumulation(x), diag_scaled),
                    where=color,
                )
            if self.tol is not None:
                increment = np.linalg.norm(x - x_old) / np.linalg.norm(x0)
                if self.verbose:
                    print(
                        f"Gauss-Seidel sweep {sweep} of {self.maxiter} completed with "
                        f"an increment of norm {increment}."
                    )
                if increment < self.tol:
                    break
            elif self.verbose:
                print(f"Gauss-Seidel sweep {sweep} of {self.maxiter} completed.")

        return x
