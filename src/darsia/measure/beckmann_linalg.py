"""Module containing linear solvers for the mixed form of Beckmann's problem."""

from __future__ import annotations

import warnings
from abc import abstractmethod
from enum import StrEnum
from warnings import warn

import numpy as np
import pyamg
import scipy.sparse as sps

import darsia
from darsia.utils import linalg


# Define BeckmannLinearSolverType
class BeckmannLinearSolverType(StrEnum):
    """Enumeration of the linear-solver backends for the Beckmann problem."""

    DIRECT = "direct"
    AMG = "amg"
    CG = "cg"
    KSP = "ksp"
    KSPFIELDSPLIT = "kspfieldsplit"
    DCT = "dct"
    """Matrix-free, for the flux_reduced formulation; built by the problem itself."""


class BeckmannFormulation(StrEnum):
    """Enumeration of the formulations of the linear systems of the Beckmann problem.

    The formulation states which unknowns are eliminated before the linear solve.
    """

    FULL = "full"
    """Nothing eliminated: flux, pressure and Lagrange multiplier at once."""
    FLUX_REDUCED = "flux_reduced"
    """Flux eliminated: pressure and Lagrange multiplier remain."""
    PRESSURE = "pressure"
    """Flux and Lagrange multiplier eliminated: the pressure remains."""


SUPPORTED_FORMULATIONS: dict[
    BeckmannLinearSolverType, tuple[BeckmannFormulation, ...]
] = {
    # LU factorization: any of the three systems
    BeckmannLinearSolverType.DIRECT: (
        BeckmannFormulation.FULL,
        BeckmannFormulation.FLUX_REDUCED,
        BeckmannFormulation.PRESSURE,
    ),
    # AMG and KSP (direct by default): not the saddle-point system of the full
    # formulation
    BeckmannLinearSolverType.AMG: (
        BeckmannFormulation.FLUX_REDUCED,
        BeckmannFormulation.PRESSURE,
    ),
    BeckmannLinearSolverType.KSP: (
        BeckmannFormulation.FLUX_REDUCED,
        BeckmannFormulation.PRESSURE,
    ),
    # CG needs a positive definite matrix; the flux-reduced system with the Lagrange
    # multiplier is indefinite
    BeckmannLinearSolverType.CG: (BeckmannFormulation.PRESSURE,),
    # The field split acts on the flux and pressure blocks of the full system
    BeckmannLinearSolverType.KSPFIELDSPLIT: (BeckmannFormulation.FULL,),
    # The DCT inverts the constant-coefficient Laplacian of the flux-reduced system
    BeckmannLinearSolverType.DCT: (BeckmannFormulation.FLUX_REDUCED,),
}
"""Formulations each linear solver supports; other pairs raise a ``ValueError``."""

PETSC_SOLVERS: tuple[BeckmannLinearSolverType, ...] = (
    BeckmannLinearSolverType.KSP,
    BeckmannLinearSolverType.KSPFIELDSPLIT,
)
"""Linear solvers built on PETSc; they need petsc4py."""


def check_petsc(linear_solver_type: BeckmannLinearSolverType, option: str) -> None:
    """Check that petsc4py is installed if the linear solver needs it.

    Reads ``darsia.utils.linalg.PETSC_AVAILABLE`` at call time.

    Parameters
    ----------
    linear_solver_type : BeckmannLinearSolverType
        Linear solver to check.
    option : str
        Option key that selects the linear solver, named in the error message.

    Raises
    ------
    ImportError
        If the linear solver is one of ``PETSC_SOLVERS`` and petsc4py is not
        installed.
    """
    if linear_solver_type in PETSC_SOLVERS and not linalg.PETSC_AVAILABLE:
        raise ImportError(
            f"{option} '{linear_solver_type}' needs petsc4py, which is not installed; "
            "install petsc4py or choose another solver."
        )


class BeckmannLinearSolver:
    """Class providing linear solver options for Beckmann's problem."""

    @abstractmethod
    def __call__(
        self,
        A: sps.csr_matrix,
        b: np.ndarray,
        x0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Solve linear system Ax = b.

        Parameters
        ----------
        A : sps.csr_matrix
            System matrix.
        b : np.ndarray
            Right hand side.
        x0 : np.ndarray, optional
            Initial guess.

        Returns
        -------
        tuple[np.ndarray, dict]
            Solution and info dictionary.
        """
        pass


class BeckmannDirectSolver(BeckmannLinearSolver):
    """Direct solver for Beckmann's problem.

    Parameters
    ----------
    options : dict
        Solver options (unused by the direct solver).
    """

    def __init__(self, options: dict) -> None:
        self.linear_solver: sps.linalg.splu | None = None
        """Initialize direct solver."""

    def setup(self, matrix: sps.csc_matrix) -> None:
        """Setup direct solver.

        Parameters
        ----------
        matrix : sps.csr_matrix
            System matrix.
        """
        self.linear_solver = sps.linalg.splu(matrix)

    def __call__(
        self,
        rhs: np.ndarray,
    ) -> np.ndarray:
        """Solve linear system Ax = b using a direct solver.

        Parameters
        ----------
        rhs : np.ndarray
            Right hand side.

        Returns
        -------
        np.ndarray
            Solution.
        """
        return self.linear_solver.solve(rhs)


class BeckmannAMGSolver(BeckmannLinearSolver):
    def __init__(self, amg_options: dict, linear_solver_options: dict) -> None:
        # Setup AMG options
        self.amg_options = {
            "strength": "symmetric",  # change the strength of connection
            "aggregate": "standard",  # use a standard aggregation method
            "smooth": ("jacobi"),  # prolongation smoother
            "presmoother": (
                "block_gauss_seidel",
                {"sweep": "symmetric", "iterations": 1},
            ),
            "postsmoother": (
                "block_gauss_seidel",
                {"sweep": "symmetric", "iterations": 1},
            ),
            "coarse_solver": "pinv2",  # pseudo inverse via SVD
            "max_coarse": 100,  # maximum number on a coarse level
        }
        """dict: options for the AMG solver"""

        # Allow to overwrite default options.
        self.amg_options.update(amg_options)

        # Setup linear solver options
        atol = linear_solver_options.get("atol", 1e-6)
        rtol = linear_solver_options.get("rtol", None)
        if not rtol:
            warn("rtol not used for AMG solver.")
        maxiter = linear_solver_options.get("maxiter", 100)
        self.residual_history: list[float] = []
        """list: history of residuals for the AMG solver"""
        self.solver_options = {
            "tol": atol,
            "maxiter": maxiter,
            "residuals": self.residual_history,
        }
        """dict: options for the iterative linear solver"""

        self.linear_solver: pyamg.amg_core.solve | None = None
        """Initialize AMG solver."""

    def setup(self, matrix: sps.csc_matrix) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Implicit conversion of A to CSR")
            self.linear_solver = pyamg.smoothed_aggregation_solver(
                matrix, **self.amg_options
            )

    def __call__(
        self,
        rhs: np.ndarray,
        x0: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve linear system Ax = b using an AMG solver.

        Parameters
        ----------
        rhs : np.ndarray
            Right hand side.
        x0 : np.ndarray, optional
            Initial guess.

        Returns
        -------
        np.ndarray
            Solution.
        """
        if x0 is None:
            x0 = np.zeros_like(rhs)

        # Solve system
        solution = self.linear_solver.solve(rhs, x0=x0, **self.solver_options)

        return solution


class BeckmannCGSolver(BeckmannLinearSolver):
    def __init__(self, amg_options: dict, linear_solver_options: dict) -> None:
        # Setup AMG options for preconditioner
        self.amg_options = {
            "strength": "symmetric",  # change the strength of connection
            "aggregate": "standard",  # use a standard aggregation method
            "smooth": ("jacobi"),  # prolongation smoother
            "presmoother": (
                "block_gauss_seidel",
                {"sweep": "symmetric", "iterations": 1},
            ),
            "postsmoother": (
                "block_gauss_seidel",
                {"sweep": "symmetric", "iterations": 1},
            ),
            "coarse_solver": "pinv2",  # pseudo inverse via SVD
            "max_coarse": 100,  # maximum number on a coarse level
        }
        """dict: options for the AMG solver"""

        # Allow to overwrite default options.
        self.amg_options.update(amg_options)

        # Define solver options; the factory passes options["linear_solver_options"]
        rtol = linear_solver_options.get("rtol", 1e-6)
        atol = linear_solver_options.get("atol", 0)
        maxiter = linear_solver_options.get("maxiter", 100)
        self.solver_options = {
            "rtol": rtol,
            "atol": atol,
            "maxiter": maxiter,
            # "M": amg, # Set in setup
        }
        """dict: options for the iterative linear solver"""

        self.linear_solver: linalg.CG | None = None
        """Initialize CG solver with AMG preconditioner."""

    def setup(self, matrix: sps.csc_matrix) -> None:
        """Setup an CG solver with AMG preconditioner for the given matrix.

        Parameters
        ----------
        matrix : sps.csc_matrix
            Matrix.

        Notes
        -----
        Sets up the AMG solver (``pyamg``) and a dict of AMG solver options.
        """
        # Define CG solver
        self.linear_solver = linalg.CG(matrix)

        # Define AMG preconditioner
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Implicit conversion of A to CSR")
            amg = pyamg.smoothed_aggregation_solver(
                matrix, **self.amg_options
            ).aspreconditioner(cycle="V")
        self.solver_options["M"] = amg
        self.linear_solver.setup(self.solver_options)

    def __call__(
        self,
        rhs: np.ndarray,
        x0: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve linear system Ax = b using a CG solver with AMG preconditioner.

        Parameters
        ----------
        rhs : np.ndarray
            Right hand side.
        x0 : np.ndarray, optional
            Initial guess.

        Returns
        -------
        np.ndarray
            Solution.
        """
        if x0 is None:
            x0 = np.zeros_like(rhs)

        # Solve system (tolerances and preconditioner set in setup)
        solution = self.linear_solver.solve(rhs, x0=x0)

        return solution


class BeckmannKSPSolver(BeckmannLinearSolver):
    def __init__(
        self,
        linear_solver_options: dict,
    ) -> None:
        # Define solver options
        rtol = linear_solver_options.get("rtol", 1e-6)
        atol = linear_solver_options.get("atol", 0)
        maxiter = linear_solver_options.get("maxiter", 100)
        approach = linear_solver_options.get("approach", "direct")

        if approach == "direct":
            self.solver_options = {
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
            }
        else:
            prec = linear_solver_options.get("pc_type", "hypre")
            self.solver_options = {
                "ksp_type": approach,
                # "ksp_monitor_true_residual": None,
                "ksp_rtol": rtol,
                "ksp_atol": atol,
                "ksp_max_it": maxiter,
                "pc_type": prec,
            }

        # self.field_ises = None
        # """list: list of (field name, indices) tuples to define block structure"""

        # self.nullspace = None
        # """ list of nullspace vectors of the matrix"""

    def setup(
        self,
        matrix: sps.csc_matrix,
    ) -> None:
        """Setup an KSP solver from PETSc for the given matrix.

        Parameters
        ----------
        matrix : sps.csc_matrix
            Matrix.

        Notes
        -----
        Sets up the PETSc KSP solver and a dict of KSP solver options.
        """
        if hasattr(self, "linear_solver"):
            self.linear_solver.kill()

        # Define CG solver
        self.linear_solver = linalg.KSP(
            matrix
            # , field_ises=self.field_ises, nullspace=self.nullspace
        )
        self.linear_solver.setup(self.solver_options)
        """dict: options for the iterative linear solver"""

    def __call__(
        self,
        rhs: np.ndarray,
        x0: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve linear system Ax = b using an AMG solver.

        Parameters
        ----------
        rhs : np.ndarray
            Right hand side.
        x0 : np.ndarray, optional
            Initial guess.

        Returns
        -------
        np.ndarray
            Solution.
        """
        if x0 is None:
            x0 = np.zeros_like(rhs)

        # Solve system
        solution = self.linear_solver.solve(rhs, x0=x0, **self.solver_options)

        return solution


class BeckmannKSPFieldSplitSolver(BeckmannLinearSolver):
    def __init__(
        self,
        linear_solver_options: dict,
        field_ises: list[tuple[str, np.ndarray]],
        nullspace: list[np.ndarray],
    ) -> None:
        # Define solver options
        rtol = linear_solver_options.get("rtol", 1e-6)
        atol = linear_solver_options.get("atol", 0)
        maxiter = linear_solver_options.get("maxiter", 100)
        approach = linear_solver_options.get("approach", "direct")

        if approach == "direct":
            self.solver_options = {
                "ksp_type": "preonly",  # do not apply Krylov iterations
                "pc_type": "lu",
                "pc_factor_shift_type": "inblocks",  # for the zero entries
                "pc_factor_mat_solver_type": "mumps",
            }
        else:
            prec = linear_solver_options.get("pc_type", "hypre")
            # Block preconditioning approach
            # the the 0 and 1 in fieldsplit_0 and fieldsplit_1 are the strings
            # passed to the field_ises
            self.solver_options = {
                "ksp_type": approach,
                "ksp_rtol": rtol,
                "ksp_atol": atol,
                "ksp_max_it": maxiter,
                "ksp_monitor": None,
                # "ksp_monitor_true_residual": None, #this is for debugging
                "pc_type": "fieldsplit",
                "pc_fieldsplit_type": "schur",
                "pc_fieldsplit_schur_fact_type": "full",
                # use a full factorization of the Schur complement
                # other options are "diag","lower","upper"
                "pc_fieldsplit_schur_precondition": "selfp",
                # selfp -> form an approximate Schur complement
                # using S=-B diag(A)^{-1} B^T
                # which is the exact Schur complement in our case
                # https://petsc.org/release/manualpages/PC/PCFieldSplitSetSchurPre/
                "fieldsplit_flux_ksp_type": "preonly",
                "fieldsplit_flux_pc_type": "jacobi",
                # use the diagonal of the flux (it is the inverse)
                "fieldsplit_pressure": {
                    "ksp_type": "preonly",
                    "pc_type": prec,
                },
                # an example of the nested dictionary
            }

        self.ndof_flux = field_ises[0][1].size
        self.ndof_pressure = field_ises[1][1].size
        self.ndof = self.ndof_flux + self.ndof_pressure

        self.field_ises = field_ises
        """list: list of (field name, indices) tuples to define block structure"""

        self.nullspace: list[np.ndarray] = nullspace
        """ list of nullspace vectors of the matrix"""

        # self.setup(self.solver_options)
        # """dict: options for the iterative linear solver"""

    def setup(
        self,
        matrix: sps.csc_matrix,
    ) -> None:
        """Setup an KSP solver from PETSc for the given matrix.

        Args:
            matrix (sps.csc_matrix): matrix

        Defines:
            PETSc.ksp: KSP solver
            dict: options for the KSP solver
        """
        if hasattr(self, "linear_solver"):
            self.linear_solver.kill()

        # TODO: find a more efficient way to assign this matrix
        #     # Maybe fix J = (0, grad) + (D_flux, 0          )
        #     #               (-div, 0) + (0,      -D_pressure)

        # Define Krylov solver with field splits and nullspace
        self.linear_solver = linalg.KSP(
            matrix[0 : self.ndof, 0 : self.ndof],
            field_ises=self.field_ises,
            nullspace=self.nullspace,
        )
        # setup solver with options
        self.linear_solver.setup(self.solver_options)
        """dict: options for the iterative linear solver"""

    def __call__(
        self,
        rhs: np.ndarray,
        x0: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve linear system Ax = b KSP block solver.

        Args:
            rhs (np.ndarray): right hand side
            x0 (np.ndarray, optional): initial guess

        Returns:
            np.ndarray: solution

        """
        if x0 is None:
            x0 = np.zeros_like(rhs)

        # Solve system
        solution = np.zeros_like(rhs)
        solution[0 : self.ndof] = self.linear_solver.solve(
            rhs[0 : self.ndof], x0=x0[0 : self.ndof], **self.solver_options
        )

        return solution


class BeckmannLinearSolverFactory:
    """Factory constructing a :class:`BeckmannLinearSolver` from a type and options."""

    @staticmethod
    def create(
        solver_type: BeckmannLinearSolverType,
        options: dict,
        flux_indices: np.ndarray | None = None,
        pressure_indices: np.ndarray | None = None,
    ) -> BeckmannLinearSolver:
        """Factory method to create a linear solver for Beckmann's problem.

        Parameters
        ----------
        solver_type : BeckmannLinearSolverType
            Type of linear solver.
        options : dict
            Options for the linear solver.

        Returns
        -------
        BeckmannLinearSolver
            Instance of the linear solver.
        """

        if solver_type == BeckmannLinearSolverType.DIRECT:
            return darsia.BeckmannDirectSolver({})
        elif solver_type == BeckmannLinearSolverType.AMG:
            return darsia.BeckmannAMGSolver(
                options.get("amg_options", {}),
                options.get("linear_solver_options", {}),
            )
        elif solver_type == BeckmannLinearSolverType.CG:
            return darsia.BeckmannCGSolver(
                options.get("amg_options", {}),
                options.get("linear_solver_options", {}),
            )
        elif solver_type == BeckmannLinearSolverType.KSP:
            return darsia.BeckmannKSPSolver(options.get("linear_solver_options", {}))
        elif solver_type == BeckmannLinearSolverType.KSPFIELDSPLIT:
            nullspace = [
                np.concatenate(
                    [np.zeros_like(flux_indices), np.ones_like(pressure_indices)]
                )
            ]
            nullspace /= np.linalg.norm(nullspace)
            solver = darsia.BeckmannKSPFieldSplitSolver(
                options.get("linear_solver_options", {}),
                field_ises=[
                    ("flux", flux_indices),
                    ("pressure", pressure_indices),
                ],
                nullspace=nullspace,
            )
            return solver

        else:
            raise NotImplementedError("Linear solver not implemented.")
