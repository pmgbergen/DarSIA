"""Wasserstein distance computed using the split Bregman method."""

from __future__ import annotations

import time
import tracemalloc
import warnings
from typing import override

import numpy as np
import scipy.sparse as sps

import darsia
from darsia.measure.beckmann_linalg import BeckmannLinearSolverType
from darsia.utils import linalg


class BeckmannBregmanSolver(darsia.BeckmannProblem):
    """Class to determine the Wasserstein distance solved with the Bregman method.

    Implements the :class:`darsia.BeckmannProblem` interface by specifying the method
    :meth:`darsia.BeckmannProblem.solve_beckmann_problem`.

    """

    def __init__(
        self,
        grid: darsia.Grid,
        weight: darsia.Image | None = None,
        options: dict = {},
    ) -> None:
        """Initialise the Bregman solver.

        Parameters
        ----------
        grid : darsia.Grid
            Tensor grid associated with the images.
        weight : darsia.Image, optional
            Weight for the heterogeneous case.
        options : dict, optional
            Solver options. Recognised keys, with defaults::

                L (float)              1.0    penalty parameter (face mobility)
                bregman_update         never  callable(iter) -> bool deciding
                                              when to update the regularisation
                num_iter (int)         100    max iterations
                tol_residual (float)   inf    relative mass-conservation residual
                tol_increment (float)  inf    relative aux/force increment
                tol_distance (float)   inf    relative distance increment
        """

        super().__init__(grid, weight, options)

        self.kantorovich_potential = np.zeros(self.grid.num_cells, dtype=float)
        """np.ndarray: Kantorovich potential, updated at the end of the Bregman iteration
        by solving a single Newton step."""

        self.L = options.get("L", 1.0)
        """Penalty parameter for the Bregman iteration, associated to face mobility."""

        self.bregman_update = options.get("bregman_update", lambda iter: False)
        """Function to determine whether/when to update the Bregman regularization."""

        self.convergence_criteria = darsia.BeckmannConvergenceCriteria(
            num_iter=options.get("num_iter", 100),
            tol_increment=options.get("tol_increment", np.finfo(float).max),
            tol_distance=options.get("tol_distance", np.finfo(float).max),
            tol_residual=options.get("tol_residual", np.finfo(float).max),
        )
        """Convergence criteria for the Bregman solver."""

    def _shrink(
        self,
        flux: np.ndarray,
        shrink_factor: float | np.ndarray,
    ) -> np.ndarray:
        """Shrink operation in the split Bregman method, operating on fluxes.

        To comply with the RT0 setting, the shrinkage operation merely determines the
        scalar. We still aim at following along the direction provided by the vectorial
        fluxes.

        Parameters
        ----------
        flux : np.ndarray
            Flux.
        shrink_factor : float or np.ndarray
            Shrink factor.

        Returns
        -------
        np.ndarray
            Shrunk fluxes.
        """
        _, face_weights_inv = self._compute_face_weight(flux)
        scaling = np.maximum(face_weights_inv - shrink_factor, 0) / (
            face_weights_inv + self.regularization
        )
        return scaling * flux

    def _compute_heterogeneous_bregman_regularization(self, flux: np.ndarray) -> tuple:
        """Update the regularization based on the current approximation of the flux.

        Parameters
        ----------
        flux : np.ndarray
            Flux.

        Returns
        -------
        tuple
            L_scheme_mixed_darcy, weight, shrink_factor.
        """

        # Assign the weight and shrink factor
        face_weights, face_weights_inv = self._compute_face_weight(flux)
        weight = sps.diags(face_weights)
        shrink_factor = face_weights_inv

        # Update the Darcy system
        l_scheme_mixed_darcy = sps.bmat(
            [
                [weight @ self.mass_matrix_faces, -self.div.T, None],
                [self.div, None, -self.pressure_constraint.T],
                [None, self.pressure_constraint, None],
            ],
            format="csc",
        )

        return l_scheme_mixed_darcy, weight, shrink_factor

    def compute_kantorovich_potential(
        self,
        flat_mass_diff: np.ndarray,
        flux: np.ndarray,
        kantorovich_potential: np.ndarray,
        tol=1e-6,
    ):
        """Compute the Kantorovich potential from the normal flux.

        Solves the weighted Poisson problem ``div(T M^-1 div^T) p = M_c mass_diff``,
        with ``T`` the transport density of the flux on the faces. Uses PETSc's KSP
        (minres, hypre) if petsc4py is installed, else CG with an AMG preconditioner
        (:class:`darsia.BeckmannCGSolver`), both with relative tolerance ``tol``.

        Parameters
        ----------
        flat_mass_diff : np.ndarray
            Difference of mass distributions.
        flux : np.ndarray
            Flux on the faces.
        kantorovich_potential : np.ndarray
            Initial guess for the Kantorovich potential, updated in-place with the
            solution.
        tol : float, optional
            Relative tolerance of the weighted Poisson solve. Defaults to 1e-6.
        """
        _, face_weights_inv = self._compute_face_weight(flux)
        transport_density_faces = self.transport_density_faces(flux)
        # Floor the transport density so faces with (near-)zero flux still
        # yield a well-defined Laplacian (mirrors beckmann_gprox_solver.py's
        # compute_kantorovich_potential; otherwise cg/hypre can see an
        # indefinite / disconnected operator).
        min_tdens = 1e-8
        Laplacian_matrix = (
            self.div
            * sps.diags(transport_density_faces + min_tdens)
            * self.inverse_weighted_mass_matrix_faces
            * self.div.T
        )
        rhs = self.mass_matrix_cells.dot(flat_mass_diff)

        # setup linear solve for weighted elliptic problem with zero Neumann bc
        unit_kernel = np.ones(self.grid.num_cells) / np.sqrt(self.grid.num_cells)
        try:
            ksp_solver = linalg.KSP(
                Laplacian_matrix,
                nullspace=[unit_kernel],
                solver_prefix="kantorovich_potential_solver_",
            )
        except ImportError:
            # petsc4py not installed
            ksp_solver = None

        # solve for the pressure
        if ksp_solver is not None:
            ksp_solver.setup(
                {
                    "ksp_type": "minres",
                    "ksp_rtol": tol,
                    "pc_type": "hypre",
                }
            )
            solution = ksp_solver.solve(rhs, x0=kantorovich_potential)
            # clean up the linear solver to free memory
            ksp_solver.kill()
        else:
            # CG with AMG preconditioner; the constant mode needs no special
            # treatment, as the rhs has zero mean
            cg_solver = darsia.BeckmannCGSolver({}, {"rtol": tol})
            cg_solver.setup(Laplacian_matrix)
            solution = cg_solver(rhs, x0=kantorovich_potential)
        kantorovich_potential[:] = solution[:]

    @override
    def solve_beckmann_problem(
        self, flat_mass_diff: np.ndarray
    ) -> tuple[float, np.ndarray, dict]:
        """Solve the Beckmann problem using the Bregman method.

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

        # Define right hand side
        rhs = np.concatenate(
            [
                np.zeros(self.grid.num_faces, dtype=float),
                self.mass_matrix_cells.dot(flat_mass_diff),
                np.zeros(1, dtype=float),
            ]
        )
        self.integrated_mass_diff = self.mass_matrix_cells.dot(flat_mass_diff)

        # Initialize Newton iteration with Darcy solution for unitary mobility
        solution = np.zeros_like(rhs, dtype=float)
        solution, _ = self.linear_solve(self.darcy_init.copy(), rhs.copy(), solution)

        # Initialize distance in case below iteration fails
        distance = 0

        # Initialize container for storing the convergence history
        convergence_history = darsia.BeckmannConvergenceHistory()
        self.convergence_history = convergence_history

        # Print header
        if self.verbose:
            print(
                """Bregman iter. \t| """
                """W^1 \t\t| """
                """Δ W^1/W^1 \t| """
                """Δ aux/force / flux \t| """
                """mass residual / mass"""
                """\n"""
                """---------------|"""
                """---------------|"""
                """---------------|"""
                """---------------|"""
                """---------------"""
            )

        # Relaxation parameter entering Bregman regularization
        weight = 1.0 / self.L * sps.diags(self.face_weights, format="csc")
        shrink_factor = self.L / self.face_weights

        # Initialize linear problem corresponding to Bregman regularization
        l_scheme_mixed_darcy = sps.bmat(
            [
                [weight @ self.mass_matrix_faces, -self.div.T, None],
                [self.div, None, -self.pressure_constraint.T],
                [None, self.pressure_constraint, None],
            ],
            format="csc",
        )

        # Initialize Bregman variables
        flux = self.flux_view(solution)
        old_aux_flux = self._shrink(flux, shrink_factor)
        old_force = flux - old_aux_flux
        old_distance = self.l1_dissipation(flux)

        # Cache the reference norm of the mass difference for the residual
        mass_diff_norm = np.linalg.norm(self.pressure_view(rhs), 2)

        for iter in range(self.convergence_criteria.num_iter):
            # Check whether to update the Bregman regularization, or to reuse it from
            # the previous iteration.
            if self.bregman_update(iter):
                # 0. Compute regularization
                tic = time.time()
                (
                    l_scheme_mixed_darcy,
                    weight,
                    shrink_factor,
                ) = self._compute_heterogeneous_bregman_regularization(flux)
                # 1. Make relaxation step (solve quadratic optimization problem)
                # Here, re-initialize the aux flux and force with zero values again.
                rhs_copy = rhs.copy()  # may change during direct solve
                time_assemble = time.time() - tic
                tic = time.time()
                try:
                    solution, timings = self.linear_solve(
                        l_scheme_mixed_darcy,
                        rhs_copy,
                        reuse_solver=False,  # force to update solver
                    )
                except NotImplementedError:
                    raise
                except Exception:
                    warnings.warn(
                        "Bregman iteration abruptly stopped due to some error."
                    )
                    break
                flux = self.flux_view(solution)
                timings["time_solve"] = time.time() - tic
                timings["time_assemble"] = time_assemble

                # 2. Shrink step for vectorial fluxes.
                tic = time.time()
                new_aux_flux = self._shrink(flux, shrink_factor)
                timings["time_shrink"] = time.time() - tic

                # 3. Update force
                tic = time.time()
                new_force = flux - new_aux_flux

            else:
                # 1. Make relaxation step (solve quadratic optimization problem)
                tic = time.time()
                rhs_copy = rhs.copy()
                rhs_copy[self.flux_slice] = weight @ self.mass_matrix_faces.dot(
                    old_aux_flux - old_force
                )
                time_assemble = time.time() - tic
                tic = time.time()
                try:
                    solution, timings = self.linear_solve(
                        l_scheme_mixed_darcy,
                        rhs_copy,
                        reuse_solver=iter > 0,  # force to reuse solver
                    )
                except NotImplementedError:
                    raise
                except Exception:
                    warnings.warn(
                        "Bregman iteration abruptly stopped due to some error."
                    )
                    break
                flux = self.flux_view(solution)
                timings["time_solve"] = time.time() - tic
                timings["time_assemble"] = time_assemble

                # 2. Shrink step for vectorial fluxes.
                tic = time.time()
                new_aux_flux = self._shrink(flux + old_force, shrink_factor)
                timings["time_shrink"] = time.time() - tic

                # 3. Update force
                tic = time.time()
                new_force = old_force + flux - new_aux_flux

            # Apply Anderson acceleration to flux contribution (the only nonlinear part).
            if self.anderson is not None:
                tic = time.time()
                # Prepare increments
                aux_inc = new_aux_flux - old_aux_flux
                force_inc = new_force - old_force
                bregman_increment = np.concatenate([aux_inc, force_inc])
                bregman_iteration = np.concatenate([new_aux_flux, new_force])
                # Apply Anderson acceleration
                aa_bregman_iteration = self.anderson(
                    bregman_iteration, bregman_increment, iter
                )
                # Split into flux and auxiliary variable
                new_aux_flux = aa_bregman_iteration[: self.grid.num_faces]
                new_force = aa_bregman_iteration[self.grid.num_faces :]
                timings["time_acceleration"] = time.time() - tic
            else:
                timings["time_acceleration"] = 0.0

            # Update distance and flux norm for reference
            distance = self.l1_dissipation(flux)
            # Safeguard against division by zero when normalising the increment
            # (in particular at iteration 0, where flux may be identically zero).
            flux_norm = max(np.linalg.norm(flux, 2), 1e-16)

            # Catch nan values
            if np.isnan(distance):
                info = {
                    "converged": False,
                    "number_iterations": iter,
                    "convergence_history": convergence_history.as_dict(),
                }
                return distance, solution, info

            # Compute the relative errors - supress overflow warnings.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="overflow encountered")

                # 0 - aux/force increments (fixed-point formulation)
                aux_increment = new_aux_flux - old_aux_flux
                force_increment = new_force - old_force
                absolute_bregman_increment = np.linalg.norm(
                    np.concatenate([aux_increment, force_increment]), 2
                )
                relative_bregman_increment = absolute_bregman_increment / flux_norm

                # 1 - distance increment (minimization formulation)
                absolute_distance_increment = abs(distance - old_distance)
                relative_distance_increment = absolute_distance_increment / distance

                # 2 - mass conservation residual (constraint in optimization formulation)
                mass_conservation_residual = self.div.dot(flux) - self.pressure_view(
                    rhs
                )
                absolute_mass_residual = np.linalg.norm(mass_conservation_residual, 2)
                relative_mass_residual = absolute_mass_residual / mass_diff_norm

            # Update convergence history
            convergence_history.append(
                distance=distance,
                distance_increment=relative_distance_increment,
                increment=relative_bregman_increment,
                residual=relative_mass_residual,
                timings=timings,
                total_run_time=np.nan,  # placeholder for total run time - update below
            )

            # Update total run time
            current_total_run_time = self._sum_timings(convergence_history.timings)[
                "total"
            ]
            convergence_history.total_run_time[-1] = current_total_run_time

            # Print status
            if self.verbose:
                print(
                    f"Iter. {iter} \t|"
                    f"{distance:.6e} \t| "
                    f"{relative_distance_increment:.6e} \t| "
                    f"{relative_bregman_increment:.6e} \t| "
                    f"{relative_mass_residual:.6e}"
                )

            self.solution = solution
            self.flux = flux
            self.pressure = self.pressure_view(solution)
            if self.callbacks is not None:
                for callback in self.callbacks:
                    callback(self)

            # Convergence check.
            convergence_status = self.convergence_criteria.check_convergence_status(
                iter=iter,
                increment=relative_bregman_increment,
                distance_increment=relative_distance_increment,
                residual=relative_mass_residual,
            )
            if iter > 1 and convergence_status in [
                darsia.ConvergenceStatus.CONVERGED,
                darsia.ConvergenceStatus.NOT_CONVERGED,
            ]:
                break

            # Update Bregman variables for next iteration.
            old_aux_flux = new_aux_flux.copy()
            old_force = new_force.copy()
            old_distance = distance

        # Solve for the pressure by solving a single Newton iteration.
        # NOTE: the residual must be negated before the linear solve
        tic_kp = time.time()
        solution = np.zeros_like(rhs)
        solution[self.flux_slice] = flux.copy()
        if self.linear_solver_type == BeckmannLinearSolverType.DCT:
            self.compute_kantorovich_potential(
                flat_mass_diff, flux, self.kantorovich_potential
            )
            solution[self.pressure_slice] = self.kantorovich_potential
        else:
            newton_jacobian, _, _ = self._compute_heterogeneous_bregman_regularization(
                flux
            )
            newton_residual = self.optimality_conditions(solution, rhs)
            newton_update, _ = self.linear_solve(
                newton_jacobian, -newton_residual, solution
            )
            solution[self.pressure_slice] = self.pressure_view(newton_update)
        time_kantorovich_potential = time.time() - tic_kp

        # Summarize profiling (time in seconds, memory in GB)
        total_timings = self._sum_timings(convergence_history.timings)
        total_timings["kantorovich_potential"] = time_kantorovich_potential
        total_timings["total"] += time_kantorovich_potential
        peak_memory_consumption = tracemalloc.get_traced_memory()[1] / 10**9

        # Compute l1 norm of the flux
        unweighted_transport_density = self.transport_density(flux, weighted=False)
        flux_l1_norm = self.mass_matrix_cells.dot(unweighted_transport_density).sum()

        # Define performance metric
        info = {
            "distance": distance,  # includes weight
            "flux_l1_norm": flux_l1_norm,  # without weight
            "converged": convergence_status == darsia.ConvergenceStatus.CONVERGED,
            "number_iterations": iter,
            "convergence_history": convergence_history.as_dict(),
            "timings": total_timings,
            "peak_memory_consumption": peak_memory_consumption,
        }

        return distance, solution, info
