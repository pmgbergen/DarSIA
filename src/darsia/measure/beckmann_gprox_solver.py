"""Wasserstein distance computed using the GproxPDHG algorithm."""

from __future__ import annotations

import time
import tracemalloc
import warnings
from typing import override

import numpy as np
import pyamg
import scipy.sparse as sps

import darsia
from darsia.measure.beckmann_linalg import BeckmannLinearSolverType, check_petsc
from darsia.measure.beckmann_problem import NORM_FLOOR, TRANSPORT_DENSITY_FLOOR
from darsia.utils import linalg

POISSON_SOLVERS: tuple[BeckmannLinearSolverType, ...] = (
    BeckmannLinearSolverType.CG,
    BeckmannLinearSolverType.KSP,
    BeckmannLinearSolverType.DCT,
)
"""Solvers of the unweighted Poisson problem of every PDHG iteration."""

TDENS_POISSON_SOLVERS: tuple[BeckmannLinearSolverType, ...] = (
    BeckmannLinearSolverType.CG,
    BeckmannLinearSolverType.KSP,
)
"""Solvers of the transport-density-weighted Poisson problem (the DCT cannot)."""


class BeckmannGproxPGHDSolver(darsia.BeckmannProblem):
    """
    This contains the implementation of the GproxPDHG algorithm
    described in "SOLVING LARGE-SCALE OPTIMIZATION PROBLEMS WITH
    A CONVERGENCE RATE INDEPENDENT OF GRID SIZE"
    """

    # ! ---- Setup routines ----

    def __init__(
        self,
        grid: darsia.Grid,
        weight: darsia.Image | None = None,
        options: dict = {},
    ) -> None:
        """Initialize the GProx solver.

        Parameters
        ----------
        grid : darsia.Grid
            Tensor grid associated with the images.
        weight : darsia.Image, optional
            Weight; only a uniform unit weight (or None) is supported.
        options : dict, optional
            Solver options. The two Poisson solvers are set with these keys (solver
            types are values of ``BeckmannLinearSolverType``), with defaults::

                poisson_solver (str)          "cg"  unweighted Poisson of every
                                                    PDHG iteration: "cg", "ksp",
                                                    "dct"; "ksp" needs petsc4py
                poisson_solver_options        {}    "rtol" (1e-6), "maxiter" (100)
                tdens_poisson_solver (str)    "cg"  transport-density-weighted
                                                    Poisson of the Kantorovich
                                                    potential: "cg", "ksp"
                                                    ("ksp" needs petsc4py)
                tdens_poisson_solver_options  {}    "rtol" (1e-6), "maxiter" (100)

            ``linear_solver`` and ``linear_solver_options``, read by the Newton and
            Bregman solvers, are ignored here (with a ``FutureWarning``).
        """
        # Cache geometrical infos
        self.grid = grid
        """darsia.Grid: grid"""

        self.voxel_size = grid.voxel_size
        """np.ndarray: voxel size"""

        self.weight = weight
        """darsia.Image | None: weight"""
        # Gprox solves the unweighted Beckmann problem. A weight is therefore only
        # admissible if it is the uniform unit weight (equivalent to no weight), in
        # any of the formats accepted by the other solvers: None, a scalar field of
        # shape (rows, cols), or a diagonal tensor field of shape (rows, cols, dim).
        if not self._is_unit_weight(weight):
            raise NotImplementedError(
                "Weighted Gprox is not implemented: only a uniform unit weight "
                "(equal to 1.0 everywhere) is supported."
            )
        # Normalize the trivial weight to the unweighted path.
        self.weight = None

        # Cache solver options
        self.options = options
        """dict: options for the solver"""

        self.verbose = self.options.get("verbose", False)
        """bool: verbosity"""

        self.callbacks = self.options.get("callbacks", None)
        """list: list of callbacks to be called at each iteration"""

        self.norm_mode = self.options.get("norm_mode", "l2")
        """str: mode for computing the norm: l2 or manhattan"""

        # ``update_kantorovich_potential`` controls whether the Kantorovich
        # potential is refreshed inside the PDHG loop by re-solving the
        # transport-density-weighted Poisson problem. Supported modes:
        #   "none"     : never update (default; matches the historical loop).
        #   "adaptive" : update only when the relative residual of the current
        #                potential against the current weighted Laplacian
        #                exceeds ``update_kantorovich_potential_tol`` (default
        #                1e-1).
        #   "all"      : update at every iteration.
        # The wall-clock time spent on these updates is collected in the
        # convergence history under ``time_kantorovich_potential`` and is
        # intentionally excluded from the run-time totals.
        self.update_kantorovich_potential_mode = self.options.get(
            "update_kantorovich_potential", "none"
        )
        assert self.update_kantorovich_potential_mode in (
            "none",
            "adaptive",
            "all",
        ), (
            "update_kantorovich_potential must be one of 'none', 'adaptive', 'all';"
            f" got {self.update_kantorovich_potential_mode!r}"
        )
        self.update_kantorovich_potential_tol = self.options.get(
            "update_kantorovich_potential_tol", 1e-1
        )

        self._setup_variables()
        self._setup_l1_quadrature()
        self._setup_discretization()

    @staticmethod
    def _is_unit_weight(weight: darsia.Image | None) -> bool:
        """Check whether a weight is the trivial uniform unit weight.

        Accepts the formats used by the other solvers: None, a scalar field
        (rows, cols), or a (diagonal) tensor field (rows, cols, dim).

        Args:
            weight (darsia.Image | None): weight to inspect.

        Returns:
            bool: True if the weight is equal to 1.0 everywhere (or None).

        """
        if weight is None:
            return True
        arr = np.asarray(weight.img, dtype=float)
        return bool(np.allclose(arr, 1.0))

    def _setup_variables(self) -> None:
        # Allocate space for main and auxiliary variables
        self.flux = np.zeros(self.grid.num_faces, dtype=float)
        """np.ndarray: flux"""

        self.kantorovich_potential = np.zeros(self.grid.num_cells, dtype=float)
        """ np.ndarray: Kantorovich potential"""

        self.poisson_pressure = np.zeros(self.grid.num_cells, dtype=float)
        """ np.ndarray: pressure of the poisson problem -div(p) = f = img1- img2"""

        self.gradient_poisson = np.zeros(self.grid.num_faces, dtype=float)
        """ varaible storing the gradient of the poisson problem"""

        self.rhs_forcing = np.zeros(self.grid.num_cells, dtype=float)
        """ variable storing the right hand side of the poisson problem"""

        self.div_free_flux = np.zeros(self.grid.num_faces, dtype=float)
        """ np.ndarray: divergence free flux"""

        self.u = np.zeros(self.grid.num_faces, dtype=float)
        """np.ndarray: u"""

        self.p = np.zeros(self.grid.num_faces, dtype=float)
        """np.ndarray: $p^{n}$"""

        self.p_bar = np.zeros(self.grid.num_faces, dtype=float)
        """np.ndarray: $\bar{p}$"""

        self.new_p = np.zeros(self.grid.num_faces, dtype=float)
        """np.ndarray: $p^{n+1}$"""

    def _setup_discretization(self) -> None:
        """Setup of fixed discretization operators.

        Add linear contribution of the optimality conditions of the Newton linearization.

        """

        # ! ---- Reference cell for normalizing the Kantorovich potential ----
        center_cell = np.array(self.grid.shape) // 2
        self.constrained_cell_flat_index = np.ravel_multi_index(
            center_cell, self.grid.shape
        )
        """int: flat index of the cell where the Kantorovich potential is zero"""

        # ! ---- Discretization operators ----
        self.div = darsia.FVDivergence(self.grid).mat
        """sps.csc_matrix: divergence operator: flat fluxes -> flat pressures"""

        self.grad = darsia.FVDivergence(self.grid).mat.T
        """sps.csc_matrix: grad operator:  flat pressures -> flat fluxes"""

        self.mass_matrix_cells = darsia.FVMass(self.grid).mat
        """sps.csc_matrix: mass matrix on cells: flat pressures -> flat pressures"""

        lumping = self.options.get("lumping", True)
        self.mass_matrix_faces = darsia.FVMass(self.grid, "faces", lumping).mat
        """sps.csc_matrix: mass matrix on faces: flat fluxes -> flat fluxes"""

        self.inverse_mass_matrix_faces = sps.diags(
            1.0 / self.mass_matrix_faces.diagonal(), format="csc"
        )
        """sps.csc_matrix: inverse of the (diagonal) of mass matrix on faces:"""
        """flat fluxes -> flat fluxes"""

        # Read the gprox-specific Poisson solver options. Note that gprox uses
        # ``poisson_solver``/``poisson_solver_options`` for the unweighted
        # Poisson solved every PDHG iteration, and ``tdens_poisson_solver``
        # for the transport-density-weighted Poisson (used inside
        # :meth:`compute_kantorovich_potential`).
        if "linear_solver" in self.options or "linear_solver_options" in self.options:
            # Read by gprox on dev; now only by the Newton and Bregman solvers
            warnings.warn(
                "GProx ignores 'linear_solver' and 'linear_solver_options'. Set its "
                "Poisson solvers with 'poisson_solver' / 'poisson_solver_options' "
                "(every PDHG iteration) and 'tdens_poisson_solver' / "
                "'tdens_poisson_solver_options' (Kantorovich potential).",
                FutureWarning,
                stacklevel=3,  # the caller of __init__
            )
        self.poisson_solver_type = BeckmannLinearSolverType(
            self.options.get("poisson_solver", BeckmannLinearSolverType.CG)
        )
        """darsia.BeckmannLinearSolverType: solver of the unweighted Poisson"""
        self.tdens_poisson_solver_type = BeckmannLinearSolverType(
            self.options.get("tdens_poisson_solver", BeckmannLinearSolverType.CG)
        )
        """darsia.BeckmannLinearSolverType: solver of the weighted Poisson"""
        if self.tdens_poisson_solver_type not in TDENS_POISSON_SOLVERS:
            raise ValueError(
                f"tdens_poisson_solver '{self.tdens_poisson_solver_type}' not "
                "supported. Use "
                + " or ".join(f"'{solver}'" for solver in TDENS_POISSON_SOLVERS)
                + "."
            )
        check_petsc(self.tdens_poisson_solver_type, "tdens_poisson_solver")
        check_petsc(self.poisson_solver_type, "poisson_solver")
        poisson_solver_options = self.options.get("poisson_solver_options", {})
        rtol = poisson_solver_options.get("rtol", 1e-6)
        maxiter = poisson_solver_options.get("maxiter", 100)
        self.Poisson_solver = self.setup_poisson_solver(
            "pure_poisson",
            linear_solver_type=self.poisson_solver_type,
            linear_solver_rtol=rtol,
            linear_solver_maxiter=maxiter,
        )
        """sps.linalg.KSP: Poisson solver for the inner PDHG Leray projection"""

        self.full_flux_reconstructor = darsia.FVFullFaceReconstruction(self.grid)
        """darsia.FVFullFaceReconstruction: full flux reconstructor"""

    # ! ---- Main methods ----

    @override
    def solve_beckmann_problem(
        self, flat_mass_diff: np.ndarray
    ) -> tuple[float, np.ndarray, dict]:
        """Solve the Beckmann problem using GproxPDHG.

        Parameters
        ----------
        flat_mass_diff : np.ndarray
            Difference of mass distributions.

        Returns
        -------
        tuple
            Distance, solution, info.
        """
        # Setup time and memory profiling
        tic = time.time()
        tracemalloc.start()

        # Solver parameters. By default tolerances for increment and distance are
        # set, such that they do not affect the convergence.
        num_iter = self.options.get("num_iter", 100)
        tol_residual = self.options.get("tol_residual", np.finfo(float).max)
        tol_increment = self.options.get("tol_increment", np.finfo(float).max)
        tol_distance = self.options.get("tol_distance", np.finfo(float).max)
        tol_duality_gap = self.options.get("tol_duality_gap", np.finfo(float).max)

        # Initialize with the solution of the Poisson problem
        self.integrated_mass_diff = self.mass_matrix_cells.dot(flat_mass_diff)
        mass_ref = np.linalg.norm(self.integrated_mass_diff, 1)
        tic = time.time()
        # manual setup of the poisson solver
        # self.Poisson_solver.ksp.setTolerances(rtol=tol_residual)
        self.poisson_pressure = self.Poisson_solver.solve(self.integrated_mass_diff)
        time_poisson = time.time() - tic
        tic = time.time()
        self.gradient_poisson_pressure = self.inverse_mass_matrix_faces.dot(
            self.grad.dot(self.poisson_pressure)
        )
        self.flux[:] = self.gradient_poisson_pressure[:]

        # Initialize distance in case below iteration fails
        new_distance = self.l1_dissipation(self.flux)
        mass_conservation_residual = self.div.dot(self.flux) - self.integrated_mass_diff

        time_extra = time.time() - tic
        stats_i = {
            "time_poisson": time_poisson,
            "time_extra": time_extra,
            "time_kantorovich_potential": 0.0,
        }

        # Initialize container for storing the convergence history
        self.convergence_history = {
            "distance": [new_distance],
            "distance_increment": [],
            "flux_increment": [],
            "timing": [stats_i],
            "primal": [],
            "dual": [],
            "run_time": [time_poisson + time_extra],
            "time_kantorovich_potential": [0.0],
            "mass_conservation_residual": [
                np.linalg.norm(mass_conservation_residual, 2) / mass_ref
            ],
        }
        convergence_history = self.convergence_history

        # Print  header for later printing performance to screen
        # - distance
        # - distance increment
        # - flux increment
        # - residual
        if self.verbose:
            print(
                "It.   | W^1        | Δ W^1    | Δ flux   | residual | ",
                "\n",
                "-----|------------|----------|----------|----------|",
            )

        p_bar = self.p_bar
        u = self.u
        p = self.p
        new_p = self.new_p
        self.iter = 0

        # PDHG iterations
        while self.iter <= num_iter:
            #
            start = time.time()
            tau = self.options.get("tau", 1.0)
            sigma = self.options.get("sigma", 1.0)
            if self.iter > 0:
                p[:] = new_p[:]
            time_extra = time.time() - start

            # eq 3.14
            tic = time.time()
            option = "simpler"
            # option = "as_in_paper"
            if option == "as_in_paper":
                div_free = self.leray_projection(p_bar)
                time_poisson = time.time() - tic
                tic = time.time()
                u -= tau * div_free
                convergence_history["flux_increment"].append(
                    np.linalg.norm(tau * div_free, 2)
                )

            elif option == "simpler":
                # update before the leray projection
                # to ensure the u is div-free
                u -= tau * p_bar
                old_u = u.copy()
                rhs = self.div.dot(old_u)
                poisson_solution = self.Poisson_solver.solve(rhs)
                update = self.inverse_mass_matrix_faces.dot(
                    self.grad.dot(poisson_solution)
                )
                u -= update
                convergence_history["flux_increment"].append(
                    np.linalg.norm(update + tau * p_bar, 2)
                )

            flux_increment = convergence_history["flux_increment"][-1] / mass_ref

            # new flux
            self.flux[:] = u[:] + self.gradient_poisson_pressure[:]

            # Optionally refresh the Kantorovich potential by solving the
            # transport-density-weighted Poisson with the current flux.
            tic_kp = time.time()
            if self.update_kantorovich_potential_mode == "all":
                self.compute_kantorovich_potential(flat_mass_diff, self.flux)
            elif self.update_kantorovich_potential_mode == "adaptive":
                if self._weighted_poisson_relative_residual(flat_mass_diff) > (
                    self.update_kantorovich_potential_tol
                ):
                    self.compute_kantorovich_potential(flat_mass_diff, self.flux)
            time_kantorovich_potential = time.time() - tic_kp

            # Second step of the PDHG
            # new_p = argmax_{|p|\leq 1} (p, u_{n+1})_{L^2} + \frac{1}{2 sigma}|p-p_n|_{L^2}^2
            #
            # where |p| is the Euclidean norm
            #

            # eq 3.15
            sigma_vel = p + sigma * self.flux
            new_p[:] = sigma_vel[:]

            self.norm_mode = "l2"
            if self.norm_mode == "manhattan":
                abs_sigma_vel = np.abs(sigma_vel)
                greater_than_1 = np.where(abs_sigma_vel > 1)
                new_p[greater_than_1] /= abs_sigma_vel[
                    greater_than_1
                ]  # normalize too +1 or -1
            elif self.norm_mode == "l2":
                # recosntruct the full velocity
                full_sigma_vel = self.full_flux_reconstructor(sigma_vel)
                # compute Euclidean norm
                abs_sigma_vel = np.linalg.norm(full_sigma_vel, axis=1)
                #
                # where abs_sigma_vel < 1, set to 1
                #
                abs_sigma_vel[abs_sigma_vel < 1] = 1.0
                # normalize the normal component
                new_p /= abs_sigma_vel

            # eq 3.16
            p_bar[:] = 2 * new_p[:] - p[:]

            # compute primal and dual value
            self.dual_value = self.compute_dual(p, self.gradient_poisson_pressure)
            self.primal_value = self.compute_primal(self.flux)
            self.duality_gap = (
                abs(self.dual_value - self.primal_value) / self.primal_value
            )
            time_extra += time.time() - tic
            # ``time_extra`` is measured over the whole iteration body and so
            # already includes the K-potential refresh interval. Subtract it
            # here so each second of wall time is charged to exactly one
            # bucket (gprox time_extra vs. diagnostic K-potential).
            time_extra -= time_kantorovich_potential

            convergence_history["primal"].append(self.primal_value)
            convergence_history["dual"].append(self.dual_value)

            stats_i = {
                "time_poisson": time_poisson,
                "time_extra": time_extra,
                "time_kantorovich_potential": time_kantorovich_potential,
            }
            convergence_history["time_kantorovich_potential"].append(
                time_kantorovich_potential
            )

            new_distance = self.primal_value

            # Update distance
            mass_conservation_residual = (
                self.div.dot(self.flux) - self.integrated_mass_diff
            )

            # Update convergence history
            old_distance = convergence_history["distance"][-1]
            convergence_history["distance"].append(new_distance)
            convergence_history["distance_increment"].append(
                abs(new_distance - old_distance) / new_distance
            )
            convergence_history["mass_conservation_residual"].append(
                np.linalg.norm(mass_conservation_residual, 2) / mass_ref
            )
            convergence_history["timing"].append(stats_i)

            # Extract current total run time
            current_run_time = self._sum_timings(convergence_history["timing"])["total"]
            convergence_history["run_time"].append(current_run_time)

            self.iter += 1
            self.iter_cpu = time.time() - start

            if self.verbose:
                distance_increment = convergence_history["distance_increment"][-1]
                flux_increment = convergence_history["flux_increment"][-1]
                print(
                    f"{self.iter:05d} | {new_distance:.4e} | "
                    + f"{distance_increment:.2e} | {flux_increment:.2e}"
                    + f" | {convergence_history['mass_conservation_residual'][-1]:.2e} |"
                    + f" gap={self.duality_gap:.2e}"
                    + f" dual={self.dual_value:.2e} primal={self.primal_value:.2e}"
                    + f" cpu={self.iter_cpu:.3f}"
                )

            if self.callbacks is not None:
                for callback in self.callbacks:
                    callback(self)

            if (
                self.iter > 1
                and self.duality_gap < tol_duality_gap
                and convergence_history["distance_increment"][-1] < tol_distance
                and convergence_history["mass_conservation_residual"][-1] < tol_residual
                and flux_increment < tol_increment
            ):
                break

        # Summarize profiling (time in seconds, memory in GB)
        # total_timings = self._sum_timings(convergence_history["timing"])
        # peak_memory_consumption = tracemalloc.get_traced_memory()[1] / 10**9

        # Define performance metric
        info = {
            "converged": self.iter < num_iter,
            "number_iterations": self.iter,
            "convergence_history": convergence_history,
            # "timings": total_timings,
            # "peak_memory_consumption": peak_memory_consumption,
        }

        return new_distance, self.flux, info

    @override
    def __call__(
        self,
        img_1: darsia.Image,
        img_2: darsia.Image,
    ) -> float:
        """L1 Wasserstein distance for two images with same mass.

        NOTE: Images need to comply with the setup of the object.

        Parameters
        ----------
        img_1 : darsia.Image
            Image 1, source distribution.
        img_2 : darsia.Image
            Image 2, destination distribution.

        Returns
        -------
        float
            Distance between img_1 and img_2.
            Dict (optional): solution.
            Dict (optional): info.
        """

        # Compatibilty check
        assert img_1.scalar and img_2.scalar
        self._compatibility_check(img_1, img_2)

        # Determine difference of distributions and define corresponding rhs
        mass_diff = img_2.img - img_1.img
        flat_mass_diff = np.ravel(mass_diff, "F")

        # Main method
        distance, solution, info = self.solve_beckmann_problem(flat_mass_diff)

        # Compute Kantorovich potential solving the weighed-Poisson problem
        pressure = self.compute_kantorovich_potential(flat_mass_diff, solution)
        pressure = self.normalize_kantorovich_potential(pressure)
        pressure = pressure.reshape(self.grid.shape, order="F")

        # reshape the solution
        flux_cells = darsia.face_to_cell(self.grid, solution)
        transport_density_cells = np.linalg.norm(flux_cells, axis=-1)
        if not hasattr(self, "face_reconstruction"):
            self._setup_face_reconstruction()
        flux_faces = self.face_reconstruction(solution)

        # Return solution
        return_info = self.options.get("return_info", False)
        if return_info:
            info.update(
                {
                    "grid": self.grid,
                    "mass_diff": mass_diff,
                    "poisson_pressure": self.poisson_pressure.reshape(
                        self.grid.shape, order="F"
                    ),
                    "gradient_poisson_pressure": darsia.face_to_cell(
                        self.grid, self.gradient_poisson_pressure
                    ),
                    "flux": flux_cells,
                    "flux_cells": flux_cells,
                    "normal_flux_faces": solution,
                    "flux_faces": flux_faces,
                    "pressure": pressure,
                    # "pressure": pressure,
                    "transport_density": transport_density_cells,
                    "src": img_1,
                    "dst": img_2,
                }
            )
            return distance, info
        else:
            return distance

    # ! ---- Effective quantities ----

    def compute_kantorovich_potential(
        self, flat_mass_diff: np.ndarray, flux: np.ndarray, tol=1e-6
    ) -> np.ndarray:
        """Compute the kantorovich potential from the normal flux

        Parameters
        ----------
        flat_mass_diff : np.ndarray
            Difference of mass distributions.
        flux : np.ndarray
            Flux on the faces.

        Returns
        -------
        np.ndarray
            Kantorovich potential.
        """
        full_flux = self.full_flux_reconstructor(flux)
        transport_density_faces = np.linalg.norm(full_flux, axis=1)
        # The transport-density-weighted Poisson uses its own option keys.
        tdens_solver_options = self.options.get("tdens_poisson_solver_options", {})
        rtol = tdens_solver_options.get("rtol", tdens_solver_options.get("tol", tol))
        maxiter = tdens_solver_options.get("maxiter", 100)
        # Floor the transport density so faces without flux keep the Laplacian
        # connected (otherwise hypre returns an indefinite preconditioner)
        weighted_Poisson_solver = self.setup_poisson_solver(
            "transport_density_weighted_poisson",
            linear_solver_type=self.tdens_poisson_solver_type,
            linear_solver_rtol=rtol,
            linear_solver_maxiter=maxiter,
            permeability_faces=transport_density_faces + TRANSPORT_DENSITY_FLOOR,
        )
        integrated_mass_diff = self.mass_matrix_cells.dot(flat_mass_diff)
        pressure = weighted_Poisson_solver.solve(
            integrated_mass_diff, x0=self.kantorovich_potential
        )
        # store the kantorovich potential
        self.kantorovich_potential[:] = pressure[:]
        if isinstance(weighted_Poisson_solver, linalg.KSP):
            weighted_Poisson_solver.kill()
        else:
            weighted_Poisson_solver = []
        return pressure

    def compute_dual(self, p, gradient_poisson):
        r"""Compute the value of the dual functional.

        .. math::

            \int_\Omega \mathrm{pot}\,(f^+ - f^-)
            = \int_\Omega \mathrm{pot}\,(-\operatorname{div} \mathrm{poisson})
            = \int_\Omega \nabla \mathrm{pot} \cdot \nabla \mathrm{poisson}
            = \int_\Omega p \cdot \nabla \mathrm{poisson}
        """
        return np.dot(p, gradient_poisson) * np.prod(self.grid.voxel_size)

    def compute_primal(self, flux):
        """
        Compute the value of the primal functional
        $int_{Domain} | flux | $
        """
        # full_flux = self.full_flux_reconstructor(flux)
        # transport_density_faces = np.linalg.norm(full_flux, axis=1)
        # NOTE the factor dim is considered to get the area of the diamond
        # w1 = np.sum(transport_density_faces) * np.prod(self.grid.voxel_size) / self.grid.dim

        w1 = self.l1_dissipation(flux)

        return w1

    # ! ---- Linear solver ----

    def setup_amg_options(self) -> None:
        """Setup the infrastructure for multilevel solvers.

        Basic default setup based on jacobi and block Gauss-Seidel smoothers.
        User-defined options can be passed via the options dictionary, using the key
        "amg_options". The options follow the pyamg interface.

        """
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

        # Allow to overwrite default options - use pyamg interface.
        user_defined_amg_options = self.options.get("amg_options", {})
        self.amg_options.update(user_defined_amg_options)

    def setup_poisson_solver(
        self,
        solver_prefix: str,
        linear_solver_type: BeckmannLinearSolverType = BeckmannLinearSolverType.CG,
        linear_solver_rtol: float = 1e-6,
        linear_solver_maxiter: int = 100,
        permeability_faces: np.ndarray | None = None,
    ):
        """Return a Poisson solver of the requested type.

        Parameters
        ----------
        solver_prefix : str
            Name used by the KSP backend.
        linear_solver_type : BeckmannLinearSolverType, optional
            One of CG, KSP, DCT: ``self.poisson_solver_type`` for the unweighted
            Poisson problem set up at problem construction,
            ``self.tdens_poisson_solver_type`` for the transport-density-weighted
            Poisson problem solved in :meth:`compute_kantorovich_potential`. Both are
            read from the options at construction. Defaults to CG.
        linear_solver_rtol : float, optional
            Relative tolerance. Defaults to 1e-6.
        linear_solver_maxiter : int, optional
            Maximum number of iterations. Defaults to 100.
        permeability_faces : np.ndarray, optional
            Face permeabilities for the weighted Poisson problem. Defaults to None
            (unweighted).

        Returns
        -------
        linalg.CG, linalg.KSP or DCTSolver
            Poisson solver.
        """
        # Safety checks
        if linear_solver_type not in POISSON_SOLVERS:
            raise ValueError(
                f"Poisson solver '{linear_solver_type}' not supported. Use "
                + " or ".join(f"'{solver}'" for solver in POISSON_SOLVERS)
                + "."
            )

        if (
            permeability_faces is not None
            and linear_solver_type == BeckmannLinearSolverType.DCT
        ):
            raise ValueError(
                "DCT solver does not support permeability faces. Use CG or KSP instead."
            )

        if linear_solver_type == BeckmannLinearSolverType.DCT:
            # dct is matrix-free
            from darsia.utils.linear_solvers.dct import DCTSolver

            Poisson_solver = DCTSolver(self.grid)
            return Poisson_solver

        # Pressure nullspace for the CG/KSP solvers (constant mode).
        kernel = np.ones(self.grid.num_cells, dtype=float) / np.sqrt(
            self.grid.num_cells
        )

        if permeability_faces is None:
            Laplacian_matrix = self.div * self.inverse_mass_matrix_faces * self.grad
        else:
            Laplacian_matrix = (
                self.div
                * sps.diags(permeability_faces)
                * self.inverse_mass_matrix_faces
                * self.grad
            )

        if linear_solver_type == BeckmannLinearSolverType.CG:
            # Define CG solver
            Poisson_solver = linalg.CG(Laplacian_matrix)

            # Define AMG preconditioner
            self.setup_amg_options()
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Implicit conversion of A to CSR"
                )
                amg = pyamg.smoothed_aggregation_solver(
                    Laplacian_matrix, **self.amg_options
                ).aspreconditioner(cycle="V")

            solver_options = {
                "rtol": linear_solver_rtol,
                "atol": 1e-15,
                "maxiter": linear_solver_maxiter,
                "M": amg,
            }
            Poisson_solver.setup(solver_options)

        elif linear_solver_type == BeckmannLinearSolverType.KSP:
            Poisson_solver = linalg.KSP(
                Laplacian_matrix,
                nullspace=[kernel],
                appctx={},
                solver_prefix=solver_prefix,
            )
            ksp_ctrl = {
                "ksp_type": "cg",
                "ksp_rtol": linear_solver_rtol,
                "ksp_max_it": linear_solver_maxiter,
                "pc_type": "hypre",
            }
            Poisson_solver.setup(ksp_ctrl)

        return Poisson_solver

    def _weighted_poisson_relative_residual(self, flat_mass_diff: np.ndarray) -> float:
        """Relative residual of the current Kantorovich potential against the
        transport-density-weighted Poisson problem at the current flux.

        Cheap (a few sparse mat-vec products) — used to decide whether the
        potential is stale enough to be worth resolving when
        ``update_kantorovich_potential == "adaptive"``.
        """
        full_flux = self.full_flux_reconstructor(self.flux)
        # The floor of the potential solve, so the residual is of the same operator
        transport_density_faces = (
            np.linalg.norm(full_flux, axis=1) + TRANSPORT_DENSITY_FLOOR
        )
        Ap = self.div.dot(
            transport_density_faces
            * self.inverse_mass_matrix_faces.dot(
                self.grad.dot(self.kantorovich_potential)
            )
        )
        integrated_mass_diff = self.mass_matrix_cells.dot(flat_mass_diff)
        ref = max(float(np.linalg.norm(integrated_mass_diff)), NORM_FLOOR)
        return float(np.linalg.norm(Ap - integrated_mass_diff)) / ref

    def leray_projection(self, p: np.ndarray) -> np.ndarray:
        """Leray projection of a vector fiels

        Parameters
        ----------
        p : np.ndarray
            Pressure.

        Returns
        -------
        np.ndarray
            Divergence free flux.
        """
        rhs = self.div.dot(p)
        poisson_solution = self.Poisson_solver.solve(rhs)
        return p - self.inverse_mass_matrix_faces.dot(self.grad.dot(poisson_solution))

    # ! ---- Utility methods ----

    def _sum_timings(self, timings: dict) -> dict:
        """Sum the timing of the current iteration.

        Utility function for self.solve_beckmann_problem().

        Parameters
        ----------
        timings : dict
            Timings.

        Returns
        -------
        dict
            Total time.
        """
        total_timings = {
            "poisson": sum([t["time_poisson"] for t in timings]),
            "extra": sum([t["time_extra"] for t in timings]),
            "kantorovich_potential": sum(
                t.get("time_kantorovich_potential", 0.0) for t in timings
            ),
        }
        # ``total`` accounts for every solver-side wall-clock cost, including
        # the optional diagnostic Kantorovich-potential refresh. Consumers
        # that want a gprox-only timing can subtract
        # ``kantorovich_potential`` (or read the dedicated key in the
        # convergence history).
        total_timings["total"] = (
            total_timings["poisson"]
            + total_timings["extra"]
            + total_timings["kantorovich_potential"]
        )

        return total_timings
