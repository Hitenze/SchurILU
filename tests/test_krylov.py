"""
Tests for Krylov solvers (fgmres, fgmrez, pcg, planczos).
"""

import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator

from schurilu import fgmres, fgmrez, pcg, planczos, ilu0
from tests.conftest import fd3d, tridiag


class TestFGMRES:
    """Tests for FGMRES solver."""

    def test_fgmres_converges(self):
        """FGMRES should converge for well-conditioned system."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        x, info = fgmres(A, b, tol=1e-10, maxiter=100)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-8)

    def test_fgmres_with_preconditioner(self):
        """FGMRES should work with ILU preconditioner."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        M = ilu0(A)
        x, info = fgmres(A, b, M=M, tol=1e-10, maxiter=50)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-8)

    def test_fgmres_callable_preconditioner(self):
        """FGMRES should work with callable preconditioner."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        ilu = ilu0(A)
        x, info = fgmres(A, b, M=lambda v: ilu.solve(v), tol=1e-10, maxiter=50)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-7)

    def test_fgmres_restart(self):
        """FGMRES should handle restart correctly."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        x, info = fgmres(A, b, restart=10, tol=1e-10, maxiter=100)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-7)

    def test_fgmres_x0(self):
        """FGMRES should use initial guess."""
        A = tridiag(4, -1, -1, 10)
        x_true = np.random.randn(10)
        b = A @ x_true

        # Start close to solution
        x0 = x_true + 0.01 * np.random.randn(10)
        x, info = fgmres(A, b, x0=x0, tol=1e-10, maxiter=50)

        assert info == 0

    def test_fgmres_linear_operator(self):
        """FGMRES should work with LinearOperator."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]

        def matvec(v):
            return A @ v

        A_op = LinearOperator((n, n), matvec=matvec)
        b = np.ones(n)

        x, info = fgmres(A_op, b, tol=1e-8)
        assert info == 0

    def test_fgmres_float32(self):
        """FGMRES should work with float32."""
        A = fd3d(5, 5, 1, dtype=np.float32)
        n = A.shape[0]
        b = np.ones(n, dtype=np.float32)

        x, info = fgmres(A, b, tol=1e-6)
        assert np.all(np.isfinite(x))


class TestFGMREZ:
    """Tests for FGMREZ (complex) solver."""

    def test_fgmrez_complex_system(self):
        """FGMREZ should solve complex system."""
        from scipy.sparse import eye as speye
        A = fd3d(5, 5, 1).astype(np.complex128)
        n = A.shape[0]
        A = A + 0.1j * speye(n, format='csr', dtype=np.complex128)

        x_true = np.random.randn(n) + 1j * np.random.randn(n)
        b = A @ x_true

        x, info = fgmrez(A, b, tol=1e-10, maxiter=100)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-8)

    def test_fgmrez_with_preconditioner(self):
        """FGMREZ should work with complex ILU preconditioner."""
        from scipy.sparse import eye as speye
        A = fd3d(5, 5, 1).astype(np.complex128)
        n = A.shape[0]
        A = A + 0.1j * speye(n, format='csr', dtype=np.complex128)

        x_true = np.random.randn(n) + 1j * np.random.randn(n)
        b = A @ x_true

        M = ilu0(A)
        x, info = fgmrez(A, b, M=M, tol=1e-10, maxiter=100)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-8)


class TestPCG:
    """Tests for Preconditioned Conjugate Gradient solver."""

    def test_pcg_converges(self):
        """PCG should converge for SPD system."""
        A = fd3d(5, 5, 1)  # SPD matrix
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        x, info = pcg(A, b, tol=1e-10, maxiter=100)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-8)

    def test_pcg_with_preconditioner(self):
        """PCG should work with ILU preconditioner."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        M = ilu0(A)
        x, info = pcg(A, b, M=M, tol=1e-10, maxiter=50)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-7)

    def test_pcg_callable_preconditioner(self):
        """PCG should work with callable preconditioner."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        ilu = ilu0(A)
        x, info = pcg(A, b, M=lambda v: ilu.solve(v), tol=1e-10, maxiter=50)

        assert info == 0

    def test_pcg_x0(self):
        """PCG should use initial guess."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        x0 = x_true + 0.01 * np.random.randn(n)
        x, info = pcg(A, b, x0=x0, tol=1e-10, maxiter=50)

        assert info == 0

    def test_pcg_zero_rhs(self):
        """PCG with zero RHS should return zero."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        b = np.zeros(n)

        x, info = pcg(A, b, tol=1e-10)

        assert info == 0
        np.testing.assert_allclose(x, np.zeros(n), atol=1e-12)

    def test_pcg_not_converged_returns_info(self):
        """PCG should return info > 0 when not converged."""
        A = fd3d(10, 10, 1)
        n = A.shape[0]
        b = np.ones(n)

        x, info = pcg(A, b, tol=1e-15, maxiter=2)

        assert info > 0

    def test_pcg_float32(self):
        """PCG should work with float32."""
        A = fd3d(5, 5, 1, dtype=np.float32)
        n = A.shape[0]
        b = np.ones(n, dtype=np.float32)

        x, info = pcg(A, b, tol=1e-5)
        assert np.all(np.isfinite(x))


class TestPlanczos:
    """Tests for Preconditioned Lanczos eigenvalue estimation."""

    def test_planczos_returns_eigenvalues(self):
        """Planczos should return eigenvalue estimates."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        v0 = np.ones(n)

        eigs = planczos(A, v0, m=10)

        assert len(eigs) > 0
        assert len(eigs) <= 10

    def test_planczos_eigenvalues_positive(self):
        """Planczos eigenvalues should be positive for SPD matrix."""
        A = fd3d(5, 5, 1)  # SPD matrix
        n = A.shape[0]
        v0 = np.ones(n)

        eigs = planczos(A, v0, m=10)

        assert np.all(eigs > 0)

    def test_planczos_extreme_eigenvalues(self):
        """Planczos should estimate extreme eigenvalues reasonably."""
        A = tridiag(4, -1, -1, 20)
        A_dense = A.toarray()
        true_eigs = np.linalg.eigvalsh(A_dense)
        v0 = np.ones(20)

        eigs = planczos(A, v0, m=30)

        # Lanczos should capture extreme eigenvalues
        assert np.min(eigs) < 1.5 * np.min(true_eigs)
        assert np.max(eigs) > 0.7 * np.max(true_eigs)

    def test_planczos_with_preconditioner(self):
        """Planczos should work with ILU preconditioner."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        v0 = np.ones(n)
        M = ilu0(A)

        eigs = planczos(A, v0, M=M, m=10)

        assert len(eigs) > 0
        assert np.all(eigs > 0)

    def test_planczos_condition_number(self):
        """Planczos should estimate condition number."""
        A = fd3d(5, 5, 1)
        n = A.shape[0]
        v0 = np.ones(n)

        eigs = planczos(A, v0, m=20)
        cond_est = np.max(eigs) / np.min(eigs)

        # Condition number should be reasonable for FD matrix
        assert cond_est > 1
        assert cond_est < 1000

    def test_planczos_float32(self):
        """Planczos should work with float32."""
        A = fd3d(5, 5, 1, dtype=np.float32)
        n = A.shape[0]
        v0 = np.ones(n, dtype=np.float32)

        eigs = planczos(A, v0, m=10)

        assert len(eigs) > 0


class TestIntegration:
    """Integration tests with larger problems."""

    def test_fgmres_10x10x10(self):
        """FGMRES convergence on 10x10x10 3D problem."""
        np.random.seed(42)
        A = fd3d(10, 10, 10)
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        ilu = ilu0(A)
        x, info = fgmres(A, b, M=ilu, tol=1e-10, maxiter=200)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-7)

    def test_pcg_10x10x10(self):
        """PCG convergence on 10x10x10 3D problem."""
        np.random.seed(43)
        A = fd3d(10, 10, 10)
        n = A.shape[0]
        x_true = np.random.randn(n)
        b = A @ x_true

        ilu = ilu0(A)
        x, info = pcg(A, b, M=ilu, tol=1e-10, maxiter=200)

        assert info == 0
        np.testing.assert_allclose(x, x_true, rtol=1e-7)


@pytest.mark.parametrize("solver,A,expected", [
    (fgmres, [[0, 1], [1, 0]], [0, 1]),
    (fgmrez, [[0, -1j], [1j, 0]], [0, 1j]),
    (fgmres, [[2, 1], [1, 3]], [0.6, -0.2]),
    (fgmrez, [[2, 1], [1, 3]], [0.6, -0.2]),
])
def test_last_arnoldi_column(solver, A, expected):
    A = np.array(A)
    calls = []
    def matvec(v):
        calls.append(v.copy())
        assert len(calls) <= 6, "breakdown retried beyond iteration budget"
        return A @ v

    b = np.array([1., 0.])
    history = []
    x, info = solver(matvec, b, x0=np.zeros(2), restart=2, maxiter=2,
                     tol=1e-13, callback=history.append)
    assert info == 0
    np.testing.assert_allclose(x, expected, atol=1e-14, rtol=1e-14)
    assert len(history) == 2
    np.testing.assert_array_equal(calls[-1], x)


@pytest.mark.parametrize("solver", [fgmres, fgmrez])
def test_flexible_rank_loss(solver):
    directions = iter([np.array([[1., 1.], [1., 2.]]), np.array([[2., 1.], [1., 1.]])])
    b = np.array([1., 0.])
    history = []
    x, info = solver(np.eye(2), b, M=lambda v: next(directions) @ v,
                     restart=2, maxiter=2, callback=history.append)
    assert info == len(history) == 2
    assert np.isfinite(history).all()
    np.testing.assert_allclose(x, [0.5, 0.5], atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(history[-1], np.linalg.norm(b - x), rtol=1e-14)


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
def test_float32_true_residual(solver):
    h = 2.**-15
    A = np.array([[1., 1.], [1., 1. + h]], dtype=np.float32)
    b = np.array([0., -h], dtype=np.float32)
    history = []
    x, info = solver(A, b, maxiter=2, tol=1e-7, atol=0, callback=history.append)
    relative = np.linalg.norm((b - A.astype(np.float64) @ x) / h)
    assert np.isfinite(relative)
    assert (info == 0) == (relative <= 1e-7)
    assert len(history) == 2


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("power", [-700, 700])
def test_scaled_rhs(solver, power):
    b = np.array([2.**power])
    calls = []
    def matvec(v):
        calls.append(None)
        assert len(calls) <= 4
        return v.copy()
    x, info = solver(matvec, b, x0=np.zeros(1), tol=.1, atol=0, maxiter=1)
    assert info == 0
    assert abs((b - x)[0] / b[0]) <= .1


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("atol", [0., 1e-7])
def test_zero_rhs_absolute_tolerance(solver, atol):
    history = []
    x, info = solver(np.eye(1), np.zeros(1), x0=np.array([1e-8]),
                     atol=atol, maxiter=1, callback=history.append)
    assert info == 0
    assert abs(x[0]) <= atol
    assert len(history) == (1 if atol == 0 else 0)


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("x0,converged", [(1.-1e-9, True), (0., False)])
def test_initial_guess_zero_budget(solver, x0, converged):
    history = []
    x, info = solver(np.eye(1), np.ones(1), x0=np.array([x0]),
                     maxiter=0, callback=history.append)
    np.testing.assert_array_equal(x, [x0])
    assert (info == 0) == converged
    assert history == []


@pytest.mark.parametrize("solver", [fgmres, fgmrez])
@pytest.mark.parametrize("restart", [0, -1, 1.5, True])
def test_invalid_restart(solver, restart):
    with pytest.raises(ValueError, match="restart"):
        solver(np.eye(1), np.ones(1), restart=restart, maxiter=1)


def test_planczos_noncommuting_spd():
    A = np.array([[2., 1.], [1., 2.]])
    inv = np.diag([1., 9.])
    eigs = planczos(A, np.array([1., 0.]), M=lambda v: inv @ v, m=2)
    np.testing.assert_allclose(eigs, [10 - np.sqrt(73), 10 + np.sqrt(73)], rtol=1e-13)


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("budget", [1, 2])
def test_estimated_zero_requires_a_true_residual_check(solver, budget):
    b = np.ones(1)
    history = []
    products = []
    def matvec(v):
        products.append(None)
        assert len(products) <= 1 + 2 * budget
        return v.copy()

    x, info = solver(matvec, b, x0=np.array([2.**60]), maxiter=budget,
                     tol=1e-12, callback=history.append)
    assert len(history) == budget
    if budget == 1:
        assert info == 1
        np.testing.assert_array_equal(x, [0.])
    else:
        assert info == 0
        np.testing.assert_array_equal(x, b)
    np.testing.assert_array_equal(history, [1., 0.][:budget])


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
def test_rhs_norm_exceeds_float64_range(solver):
    b = np.full(2, .75 * np.finfo(np.float64).max)
    x, info = solver(np.eye(2), b, maxiter=2, tol=.1, atol=0)
    assert info == 0
    assert np.linalg.norm((b - x) / b[0]) <= .1 * np.sqrt(2.)


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("exponent", [-700, 0, 700])
def test_relative_tolerance_boundary(solver, exponent):
    b = np.ldexp([3., 4.], exponent)
    x0 = np.ldexp([1.75, 4.], exponent)
    at_boundary = .25
    just_below = np.nextafter(at_boundary, 0.)
    for tol, converged in [(at_boundary, True), (just_below, False)]:
        _, info = solver(np.eye(2), b, x0=x0, tol=tol, maxiter=0)
        assert (info == 0) == converged


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
def test_extreme_finite_relative_tolerance(solver):
    tiny = 2.**-1074
    for coefficient in (1., .75):
        b = np.array([coefficient * 2.**700, 0.])
        x0 = np.array([b[0], 2.**-374])
        _, info = solver(np.eye(2), b, x0=x0, tol=tiny, atol=0, maxiter=0)
        assert (info == 0) == (x0[1] <= tiny * b[0])

    b = np.full(4, .75 * 2.**-500)
    tol = float(np.finfo(np.float64).max)
    x0 = b.copy()
    x0[0] = 2.**530
    assert x0[0] - b[0] > tol * (2. * b[0])
    _, info = solver(np.eye(4), b, x0=x0, tol=tol, atol=0, maxiter=0)
    assert info > 0


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
def test_combined_tolerance_after_one_step(solver):
    A = np.diag([1., 3.])
    b = np.ones(2)
    for tol, atol, converged in [(.4, .5, False), (.6, 0., True), (0., .75, True)]:
        history = []
        x, info = solver(A, b, M=lambda v: .0625 * v, maxiter=1,
                         tol=tol, atol=atol, callback=history.append)
        residual = np.linalg.norm(b - A @ x)
        assert (residual <= max(atol, tol * np.sqrt(2.))) == converged
        assert (info == 0) == converged
        np.testing.assert_allclose(history, [residual], rtol=1e-14)


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("key", ["tol", "atol"])
def test_invalid_tolerance(solver, key):
    for invalid in (-1., np.nan, np.inf):
        with pytest.raises(ValueError, match=key):
            solver(np.eye(1), np.ones(1), maxiter=0, **{key: invalid})


@pytest.mark.parametrize("solver", [pcg, fgmres])
def test_single_precision_linear_operator(solver):
    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import splu

    lu = splu(csc_matrix(np.diag([1., .5]), dtype=np.float32))
    A = LinearOperator((2, 2), matvec=lu.solve, dtype=np.float32)
    x, info = solver(A, np.ones(2, dtype=np.float32), maxiter=2)
    assert info == 0
    np.testing.assert_allclose(x, [1., .5], rtol=1e-6)


def test_fgmres_single_precision_preconditioner():
    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import splu

    A = np.diag([1., 2.])
    b = np.array([1., 0.], dtype=np.float32)
    M = splu(csc_matrix(A, dtype=np.float32))
    x, info = fgmres(A, b, M=M, maxiter=2)
    assert info == 0
    assert x.dtype == b.dtype
    np.testing.assert_array_equal(A @ x, b)


def test_planczos_zero_steps():
    assert planczos(np.eye(2), np.ones(2), m=0).shape == (0,)


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("power", [-1000, -600, 600, 1000])
def test_extreme_preconditioner_scaling(solver, power):
    diag = np.array([1., 1.5, 2., 2.5])
    b = np.array([-1., 2., 3., 4.])
    history = []
    x, info = solver(np.diag(diag), b, M=lambda v: (v / diag) * 2. ** power,
                     tol=1e-12, maxiter=1, callback=history.append)
    assert len(history) == 1 and info == 0
    np.testing.assert_allclose(diag * x, b, rtol=1e-12)


@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez, planczos])
def test_column_operator_outputs(solver):
    diag = np.arange(1., 5.)
    b = np.ones(4)

    def operator(v):
        return (diag * v)[:, None]

    def inverse(v):
        return (v / diag)[:, None]

    if solver is planczos:
        np.testing.assert_allclose(solver(operator, b, M=inverse), 1.)
    else:
        x, info = solver(operator, b, M=inverse, maxiter=1)
        assert info == 0
        np.testing.assert_allclose(diag * x, b)
    with pytest.raises(ValueError, match="shape"):
        solver(lambda v: v[:1], b)


@pytest.mark.parametrize("power", [-1000, 1000])
def test_scaled_eigenvector_starts(power):
    from schurilu import arnoldi

    d = np.arange(1., 5.)
    v = d * 2. ** power
    A = np.diag(d)
    np.testing.assert_allclose(planczos(A, v), d)
    V, H, rank, _ = arnoldi(A, 4, neig=4, v0=v)
    assert rank == 4
    np.testing.assert_allclose(A @ V, V @ H, atol=1e-12)


@pytest.mark.parametrize("solver", [fgmres, fgmrez, pcg, planczos])
def test_missing_system_matrix(solver):
    with pytest.raises(TypeError):
        solver(None, np.ones(3))


def test_fgmres_preserves_rhs_precision_and_verifies_the_residual():
    A = np.diag([3., 1.])
    b = np.ones(2, dtype=np.float32)
    x, status = fgmres(A, b, tol=1e-12, maxiter=2)
    assert x.dtype == np.float32 and status == 2
    assert np.linalg.norm(A @ x - b) > 1e-12 * np.linalg.norm(b)


@pytest.mark.parametrize("solver", [fgmres, pcg])
def test_mixed_operator_precision(solver):
    A = np.diag([3., 1.])
    b = np.ones(2, dtype=np.float32)
    x, status = solver(A, b, x0=np.zeros(2), tol=1e-12, maxiter=2)
    assert x.dtype == np.float64 and status == 0
    np.testing.assert_allclose(A @ x, b, rtol=1e-12)

    M = np.diag([1/3, 1.]).astype(np.complex128)
    x, status = solver(A.astype(np.float32), b, M=M, tol=1e-12, maxiter=1)
    assert x.dtype == np.complex128 and status == 0
    np.testing.assert_allclose(A @ x, b, rtol=1e-12)
