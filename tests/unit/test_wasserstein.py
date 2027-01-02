"""Example for Wasserstein computations moving a square to another location."""

import numpy as np
import pytest
import scipy.sparse as sps

import darsia

try:
    import petsc4py

    HAVE_PETSC = True
except ImportError:
    HAVE_PETSC = False

# ! ---- 2d version ----

# Coarse src image
rows = 10
cols = rows
src_square_2d = np.zeros((rows, cols), dtype=float)
src_square_2d[2:5, 2:5] = 1
meta_2d = {"width": 1, "height": 1, "space_dim": 2, "scalar": True}
src_image_2d = darsia.Image(src_square_2d, **meta_2d)

# Coarse dst image
dst_squares_2d = np.zeros((rows, cols), dtype=float)
dst_squares_2d[1:3, 1:2] = 1
dst_squares_2d[4:7, 7:9] = 1
dst_image_2d = darsia.Image(dst_squares_2d, **meta_2d)

# Rescale
shape_meta_2d = src_image_2d.shape_metadata()
geometry_2d = darsia.Geometry(**shape_meta_2d)
src_image_2d.img /= geometry_2d.integrate(src_image_2d)
dst_image_2d.img /= geometry_2d.integrate(dst_image_2d)

# Reference value for comparison
true_distance_2d = 0.379543951823

# ! ---- 3d version ----

# Coarse src image
pages = 1
src_square_3d = np.zeros((rows, cols, pages), dtype=float)
src_square_3d[2:5, 2:5, 0] = 1
meta_3d = {"dimensions": [1, 1, 1], "space_dim": 3, "series": False, "scalar": True}
src_image_3d = darsia.Image(src_square_3d, **meta_3d)

# Coarse dst image
dst_squares_3d = np.zeros((rows, cols, pages), dtype=float)
dst_squares_3d[1:3, 1:2, 0] = 1
dst_squares_3d[4:7, 7:9, 0] = 1
dst_image_3d = darsia.Image(dst_squares_3d, **meta_3d)

# Rescale
shape_meta_3d = src_image_3d.shape_metadata()
geometry_3d = darsia.Geometry(**shape_meta_3d)
src_image_3d.img /= geometry_3d.integrate(src_image_3d)
dst_image_3d.img /= geometry_3d.integrate(dst_image_3d)

# Reference value for comparison
true_distance_3d = 0.379543951823

# ! ---- Data set ----
src_image = {
    2: src_image_2d,
    3: src_image_3d,
}

dst_image = {
    2: dst_image_2d,
    3: dst_image_3d,
}

true_distance = {
    2: true_distance_2d,
    3: true_distance_3d,
}

# ! ---- Solver options ----

# Linearization
newton_options = {
    # Scheme
    "L": 1e9,
}
bregman_std_options = {
    # Scheme
    "L": 1,
}
bregman_adaptive_options = {
    # Scheme
    "L": 1,
    "bregman_update": lambda iter: iter % 20 == 0,
}
linearizations = {
    "newton": [newton_options],
    "bregman": [
        bregman_std_options,
        bregman_adaptive_options,
    ],
}

# Acceleration
off_aa = {
    # Nonlinear solver
    "aa_depth": 0,
    "aa_restart": None,
}
on_aa = {
    # Nonlinear solver
    "aa_depth": 5,
    "aa_restart": 5,
}
accelerations = [off_aa, on_aa]

# Linear solver
lu_options = {
    # Linear solver
    "linear_solver": "direct",
    "formulation": "full",
}
lu_flux_reduced_options = {
    "linear_solver": "direct",
    "formulation": "flux_reduced",
}
amg_options = {
    "linear_solver": "amg",
    "linear_solver_options": {
        "atol": 1e-8,
    },
    "formulation": "pressure",
}
cg_options = {
    "linear_solver": "cg",
    "linear_solver_options": {
        "rtol": 1e-8,
    },
    "formulation": "pressure",
}
ksp_direct_options = {
    "linear_solver": "ksp",
    "linear_solver_options": {
        "approach": "direct",
    },
    "formulation": "pressure",
}
ksp_krylov_options = {
    "linear_solver": "ksp",
    "linear_solver_options": {
        "rtol": 1e-8,
        "approach": "cg",
        "pc_type": "hypre",
    },
    "formulation": "pressure",
}

ksp_block_krylov_options = {
    "linear_solver": "kspfieldsplit",
    "linear_solver_options": {
        "rtol": 1e-8,
        "approach": "gmres",
        "pc_type": "hypre",
    },
    "formulation": "full",
}


solvers = [lu_options, lu_flux_reduced_options, amg_options, cg_options]

if HAVE_PETSC:
    solvers += [
        ksp_direct_options,
        ksp_krylov_options,
        ksp_block_krylov_options,
    ]

solvers_gprox = [
    {
        "poisson_solver": "cg",
        "poisson_solver_options": {
            "rtol": 1e-8,
        },
        "tdens_poisson_solver": "cg",
        "tdens_poisson_solver_options": {
            "rtol": 1e-8,
        },
    }
]
if HAVE_PETSC:
    solvers_gprox += [
        {
            "poisson_solver": "ksp",
            "poisson_solver_options": {
                "rtol": 1e-8,
            },
            "tdens_poisson_solver": "ksp",
            "tdens_poisson_solver_options": {
                "rtol": 1e-8,
            },
        },
    ]

# General options
options = {
    # Method definition
    "l1_mode": darsia.L1Mode.CONSTANT_CELL_PROJECTION,
    "mobility_mode": darsia.MobilityMode.FACE_BASED,
    # Performance control
    "num_iter": 400,
    "tol_residual": 1e-3,
    "tol_increment": 1e-3,
    "tol_distance": 1e-3,
    "return_info": True,
    "verbose": False,
}

gprox_options = {
    "l1_mode": darsia.L1Mode.RAVIART_THOMAS,
}

# ! ---- Tests ----


def assert_normalized_potential(info):
    """Check that the Kantorovich potential vanishes in the constrained cell."""
    pressure = info["pressure"]
    shape = pressure.shape
    constrained_cell = np.ravel_multi_index(np.array(shape) // 2, shape)
    assert pressure.ravel("F")[constrained_cell] == 0.0


@pytest.mark.parametrize("a_key", range(len(accelerations)))
@pytest.mark.parametrize("s_key", range(len(solvers)))
@pytest.mark.parametrize("dim", [2, 3])
def test_newton(a_key, s_key, dim):
    """Test all combinations for Newton."""
    opts = {**options, **newton_options, **accelerations[a_key], **solvers[s_key]}
    distance, info = darsia.wasserstein_distance(
        src_image[dim],
        dst_image[dim],
        options=opts,
        method="newton",
    )
    assert np.isclose(distance, true_distance[dim], rtol=1e-2)
    assert info["converged"]
    assert_normalized_potential(info)


@pytest.mark.parametrize("a_key", range(len(accelerations)))
@pytest.mark.parametrize("s_key", range(len(solvers)))
@pytest.mark.parametrize("dim", [2, 3])
def test_std_bregman(a_key, s_key, dim):
    """Test all combinations for std Bregman."""
    opts = {
        **options,
        **bregman_std_options,
        **accelerations[a_key],
        **solvers[s_key],
    }
    distance, info = darsia.wasserstein_distance(
        src_image[dim],
        dst_image[dim],
        options=opts,
        method="bregman",
    )
    assert np.isclose(distance, true_distance[dim], rtol=1e-2)
    assert info["converged"]
    assert_normalized_potential(info)


@pytest.mark.parametrize("a_key", range(len(accelerations)))
@pytest.mark.parametrize("s_key", range(len(solvers)))
@pytest.mark.parametrize("dim", [2, 3])
def test_adaptive_bregman(a_key, s_key, dim):
    """Test all combinations for adaptive Bregman."""
    opts = {
        **options,
        **bregman_adaptive_options,
        **accelerations[a_key],
        **solvers[s_key],
    }
    distance, info = darsia.wasserstein_distance(
        src_image[dim],
        dst_image[dim],
        options=opts,
        method="bregman",
    )
    assert np.isclose(distance, true_distance[dim], rtol=1e-2)
    assert info["converged"]
    assert_normalized_potential(info)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("s_key", range(len(solvers_gprox)))
def test_gprox(dim, s_key):
    """Test all combinations for GProx."""
    opts = {**options, **gprox_options, **solvers_gprox[s_key]}
    distance, info = darsia.wasserstein_distance(
        src_image[dim],
        dst_image[dim],
        options=opts,
        method="gprox",
    )
    print(f"distance: {distance} true_distance: {true_distance[dim]}")
    assert np.isclose(distance, true_distance[dim], rtol=5e-2)
    assert info["converged"]
    assert_normalized_potential(info)


def test_gprox_warns_on_linear_solver_keys():
    """GProx warns that it ignores linear_solver; it reads poisson_solver."""
    grid = darsia.generate_grid(src_image[2])
    with pytest.warns(FutureWarning, match="poisson_solver"):
        darsia.BeckmannGproxPGHDSolver(grid, options={"linear_solver": "cg"})


# ! ---- Unsupported solver settings raise at construction ----


@pytest.mark.parametrize(
    "linear_solver, formulation",
    [
        ("amg", "full"),
        ("cg", "full"),
        ("ksp", "full"),
        ("dct", "full"),
        ("cg", "flux_reduced"),
        ("kspfieldsplit", "flux_reduced"),
        ("kspfieldsplit", "pressure"),
        ("dct", "pressure"),
    ],
)
def test_invalid_solver_formulation_raises(linear_solver, formulation):
    """A pair of linear solver and formulation that fails raises at construction."""
    grid = darsia.generate_grid(src_image[2])
    options = {"linear_solver": linear_solver, "formulation": formulation}
    with pytest.raises(ValueError, match=f"'{linear_solver}' does not support"):
        darsia.BeckmannNewtonSolver(grid, options=options)


@pytest.mark.parametrize("case", ["newton", "varying_weight"])
def test_dct_unsupported_raises(case):
    """The DCT raises at construction for Newton and for a varying weight."""
    grid = darsia.generate_grid(src_image[2])
    options = {"linear_solver": "dct", "formulation": "flux_reduced"}
    if case == "newton":
        with pytest.raises(ValueError, match="BeckmannNewtonSolver does not support"):
            darsia.BeckmannNewtonSolver(grid, options=options)
    else:
        weight = darsia.Image(
            np.linspace(1.0, 2.0, rows * cols).reshape(rows, cols), **meta_2d
        )
        with pytest.raises(ValueError, match="requires a uniform weight"):
            darsia.BeckmannBregmanSolver(grid, weight=weight, options=options)


@pytest.mark.parametrize("tdens_poisson_solver", ["amg", "dct"])
def test_gprox_invalid_tdens_solver_raises(tdens_poisson_solver):
    """An unsupported tdens Poisson solver raises at construction, not after PDHG."""
    grid = darsia.generate_grid(src_image[2])
    with pytest.raises(ValueError, match="tdens_poisson_solver"):
        darsia.BeckmannGproxPGHDSolver(
            grid, options={"tdens_poisson_solver": tdens_poisson_solver}
        )


@pytest.mark.parametrize(
    "method, petsc_options",
    [
        ("newton", {"linear_solver": "ksp", "formulation": "flux_reduced"}),
        ("newton", {"linear_solver": "kspfieldsplit", "formulation": "full"}),
        ("gprox", {"poisson_solver": "ksp"}),
        ("gprox", {"tdens_poisson_solver": "ksp"}),
    ],
)
def test_petsc_solver_without_petsc_raises(method, petsc_options, monkeypatch):
    """A PETSc linear solver raises at construction if petsc4py is not installed."""
    monkeypatch.setattr("darsia.utils.linalg.PETSC_AVAILABLE", False)
    grid = darsia.generate_grid(src_image[2])
    solver_class = {
        "newton": darsia.BeckmannNewtonSolver,
        "gprox": darsia.BeckmannGproxPGHDSolver,
    }[method]
    with pytest.raises(ImportError, match="petsc4py"):
        solver_class(grid, options=petsc_options)


# ! ---- DCT solver (2d only) ----


def dct_problem_and_rhs(grid=None):
    """Bregman problem with DCT solver, and a right hand side of the mixed system."""
    if grid is None:
        grid = darsia.generate_grid(src_image[2])
    problem = darsia.BeckmannBregmanSolver(
        grid, options={"linear_solver": "dct", "formulation": "flux_reduced"}
    )
    rng = np.random.default_rng(0)
    flux_rhs = rng.standard_normal(grid.num_faces)
    # Zero-mean mass difference, as required by the pure Neumann problem.
    mass_diff = rng.standard_normal(grid.num_cells)
    mass_diff -= np.mean(mass_diff)
    rhs = np.concatenate(
        [flux_rhs, problem.mass_matrix_cells.dot(mass_diff), np.zeros(1)]
    )
    return problem, rhs


@pytest.mark.parametrize(
    "shape, voxel_size",
    [
        ((10, 10), [0.1, 0.1]),  # unit square, square grid
        ((10, 20), [0.1, 0.05]),  # unit square, non-square grid
        ((10, 10), [0.2, 0.2]),  # non-unit domain
        ((10, 10), [0.1, 0.2]),  # non-square cells
    ],
)
@pytest.mark.parametrize("factor", [0.5, 1.0, 2.0])
def test_dct_scalar_flux_block(factor, shape, voxel_size):
    """DCT solves systems with a scalar multiple of the mass matrix as flux block."""
    problem, rhs = dct_problem_and_rhs(darsia.Grid(shape, voxel_size))
    matrix = problem.broken_darcy_with_custom_flux_block(
        factor * problem.mass_matrix_faces
    )
    solution, _ = problem.linear_solve(matrix, rhs)
    # Skip the constraint row: the DCT fixes the mean, not the constrained cell.
    residual = (matrix @ solution - rhs)[:-1]
    assert np.linalg.norm(residual) < 1e-10 * np.linalg.norm(rhs[:-1])


def test_dct_heterogeneous_flux_block_raises():
    """DCT refuses systems with a heterogeneous flux block."""
    problem, rhs = dct_problem_and_rhs()
    face_factors = np.random.default_rng(1).uniform(0.5, 2.0, problem.grid.num_faces)
    matrix = problem.broken_darcy_with_custom_flux_block(
        sps.diags(face_factors) @ problem.mass_matrix_faces
    )
    with pytest.raises(NotImplementedError):
        problem.linear_solve(matrix, rhs)


def test_dct_heterogeneous_iteration_raises():
    """Bregman updates with DCT raise instead of stopping with a warning.

    Newton with DCT raises already at construction (test_dct_unsupported_raises).
    """
    dct_options = {
        "l1_mode": darsia.L1Mode.CONSTANT_CELL_PROJECTION,
        "mobility_mode": darsia.MobilityMode.FACE_BASED,
        "num_iter": 10,
        "linear_solver": "dct",
        "formulation": "flux_reduced",
        **bregman_adaptive_options,
    }
    with pytest.raises(NotImplementedError):
        darsia.wasserstein_distance(
            src_image[2], dst_image[2], options=dct_options, method="bregman"
        )


@pytest.mark.parametrize(
    "petsc",
    [
        pytest.param(
            True, marks=pytest.mark.skipif(not HAVE_PETSC, reason="needs petsc4py")
        ),
        False,
    ],
    ids=["petsc", "no_petsc"],
)
def test_dct_bregman_potential(petsc, monkeypatch):
    """Bregman with DCT returns distance and potential, with and without PETSc."""
    if not petsc:
        monkeypatch.setattr("darsia.utils.linalg.PETSC_AVAILABLE", False)
    bregman_options = {
        **options,
        **bregman_std_options,
        **off_aa,
        "formulation": "flux_reduced",
    }
    distance, info = darsia.wasserstein_distance(
        src_image[2],
        dst_image[2],
        options={**bregman_options, "linear_solver": "dct"},
        method="bregman",
    )
    _, info_direct = darsia.wasserstein_distance(
        src_image[2],
        dst_image[2],
        options={**bregman_options, "linear_solver": "direct"},
        method="bregman",
    )
    assert np.isclose(distance, true_distance_2d, rtol=1e-2)
    assert_normalized_potential(info)
    assert np.allclose(info["pressure"], info_direct["pressure"], rtol=0, atol=1e-3)
