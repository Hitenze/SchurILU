"""Run with one, two or four MPI ranks and a launcher timeout."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu.distributed import RowLayout, RowOperator, pcg, pcg_snapshots
from schurilu.distributed._pcg import _pcg
from schurilu.krylov import pcg as serial_pcg
from schurilu.krylov._shared import true_residual
from schurilu.krylov._vectors import Vectors
from schurilu.utils import fd3d

COMM = MPI.COMM_WORLD


def diagonal(n=9, dtype=float):
    rows = RowLayout.from_global_size(n)
    d = np.arange(1., n+1, dtype=dtype)[rows.rows]
    return RowOperator(rows, lambda x: d*x, matmat=lambda X: d[:, None]*X, dtype=dtype), d


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64, np.complex128])
def test_hermitian_block(dtype):
    rows = RowLayout.from_global_size(11)
    rng = np.random.default_rng(123)
    C = rng.random((11, 11)) - 0.5
    rhs = rng.standard_normal((11, 2))
    if np.dtype(dtype).kind == "c":
        C = C + 1j * rng.random((11, 11))
        rhs = rhs + 1j*rhs[::-1]
    A = (C.conj().T @ C + 3*np.eye(11)).astype(dtype)
    B = np.column_stack([rhs, np.zeros(11), rhs[:, 0]]).astype(dtype)
    b = rows.local(B)
    op = RowOperator.from_local_matrix(rows, rows.local(A))
    tol = 2.e-5 if np.finfo(dtype).eps > 1.e-8 else 1.e-10
    history = []
    X, info = pcg(op, b, method="pseudo", tol=[tol, tol/10, tol, tol],
                  atol=[0., 0., 0., 0.], maxiter=100, callback=history.append)
    assert X.dtype == dtype and X.shape == b.shape
    np.testing.assert_array_equal(info, np.zeros(4))
    assert history and all(h.shape == (4,) and h[2] == 0. for h in history)
    full = rows.allgather(X)
    residual = np.linalg.norm(A @ full - B, axis=0)
    assert np.all(residual <= 1.2*tol*np.linalg.norm(B, axis=0))
    np.testing.assert_allclose(full, np.linalg.solve(A, B), atol=5*tol, rtol=5*tol)
    np.testing.assert_allclose(history[-1], residual, atol=tol/5)
    np.testing.assert_array_equal(rows.allgather(b), B)


def test_scalar_status_and_true_norm():
    op, d = diagonal(19)
    rows = op.layout
    b = rows.random(44)
    original = b.copy()
    history = []

    def inverse(v):
        v /= d
        return v

    x, info = pcg(op, b[:, None], tol=[1e-10], M=inverse, callback=history.append)
    assert info == 0 and x.shape == b.shape and isinstance(info, int)
    assert len(history) == 1 and isinstance(history[0], float)
    assert rows.norm(op @ x - b) < 1e-10
    np.testing.assert_array_equal(b, original)
    history.clear()
    x0 = x.copy()
    x, info = pcg(op, b, x0=x0[:, None], callback=history.append)
    assert info == 0 and not history
    np.testing.assert_array_equal(x, x0)
    x, info = pcg(op, b, maxiter=0, tol=0)
    assert info == 1
    np.testing.assert_array_equal(x, 0.)
    x, info = pcg(op, b, maxiter=2, tol=0., callback=history.append)
    assert info == len(history) == 2
    np.testing.assert_allclose(history[-1], rows.norm(b - op @ x))


def test_scaled_columns_and_empty_ranks():
    for n in (1, 7):
        op, d = diagonal(n)
        rows = op.layout
        factors = np.array([1.e-300, 1.e300, 1.])
        B = rows.random(100, 3) * factors
        X, info = pcg(op, B, tol=2.e-10)
        np.testing.assert_array_equal(info, 0)
        np.testing.assert_allclose(X / factors, B / factors / d[:, None], atol=1.e-11)
        X, info = pcg(op, B[:, :0])
        assert info.size == 0 and X.shape == (rows.nloc, 0)
        X, info = pcg(op, B, atol=1.e-280, maxiter=0)
        np.testing.assert_array_equal(info, [0, 1, 1])


def test_mixed_convergence_and_breakdown():
    op, _ = diagonal()
    rows = op.layout
    d = np.arange(1., 10.)
    d[-1] = -1.
    I = rows.local(np.eye(9))
    B = I[:, [0, 1, -1]].copy()
    B[:, 1] += I[:, 3]
    A = RowOperator(rows, lambda x: d[rows.rows]*x)
    record = []
    X, info = pcg(A, B, callback=record.append)
    np.testing.assert_array_equal(info, [0, 0, -1])
    assert len(record) == 2
    np.testing.assert_allclose(record[-1], rows.column_norms(B - A @ X), atol=1e-14)
    _, info = pcg(op, B, M=lambda v: -v)
    np.testing.assert_array_equal(info, [-1, -1, -1])
    _, info = pcg(op, B.astype(complex), M=lambda v: (1.+1.j)*v)
    np.testing.assert_array_equal(info, [-1, -1, -1])


def test_huge_unscaled_updates():
    rows = RowLayout.from_global_size(9)
    A = RowOperator(rows, lambda v: v)
    B = np.broadcast_to([1e308, 1e-307, -1e308], (rows.nloc, 3))
    X, info = pcg(A, B, x0=-B)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(X / B, 1.)
    A.is_symmetric = False
    with pytest.raises(ValueError, match="positive definite"):
        pcg(A, B)


def test_block_preconditioner_and_snapshots():
    op, d = diagonal()
    rows = op.layout
    B = rows.random(10, 4)
    B[:, 0] = 0.
    x0 = np.zeros_like(B)
    x0[:, 3] = B[:, 3] / d
    sizes = []
    states = []

    def observe(step, X, active):
        assert not X.flags.writeable and X.shape == B.shape
        states.append((step, X.copy(), active.copy()))

    def solve(X):
        sizes.append(X.shape[1])
        X /= d[:, None]
        return X

    def callback(v):
        v[:] = 111

    M = SimpleNamespace(layout=rows, accepts_blocks=True, solve=solve)
    X, info = _pcg(op, B, x0=x0, M=M, callback=callback, _observe=observe)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(X, B/d[:, None])
    assert sizes == [2]
    assert [step for step, _, _ in states] == [0, 1]
    np.testing.assert_array_equal(states[0][1], x0)
    np.testing.assert_array_equal(states[0][2], [0, 1, 2, 3])
    np.testing.assert_array_equal(states[1][1], X)
    np.testing.assert_array_equal(states[1][2], [1, 2])
    P = RowOperator(rows, lambda x: x/d, matmat=lambda X: X/d[:, None])
    Y, info = pcg(op, B, M=P)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(X, Y)


def test_preconditioner_with_a_product_uses_solve():
    op, d = diagonal()
    rows = op.layout
    M = SimpleNamespace(layout=rows, shape=op.shape, accepts_blocks=True, matvec=op.matvec,
                        matmat=op.matmat, solve=lambda X: X/d.reshape((-1,)+(1,)*(X.ndim-1)))
    b = rows.random(24, 2)
    X, info = pcg(op, b, M=M, tol=1.e-10, method="pseudo", maxiter=1)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(op @ X, b, atol=1.e-11)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_preconditioner_that_is_not_symmetric(dtype):
    """It is rejected if it says so. Otherwise convergence still means a small residual."""
    class Triangle:
        is_symmetric = is_hermitian = False

        def __init__(self, T):
            self.T = T

        def solve(self, x):
            return np.linalg.solve(self.T, x) if len(x) else x

        __call__ = solve

    n = 24
    rows = RowLayout.from_global_size(n)
    A = (2.05 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)).astype(dtype)
    op = RowOperator.from_local_matrix(rows, rows.local(A))
    rng = np.random.default_rng(4)
    B = rng.standard_normal((n, 3)).astype(dtype)
    single = np.finfo(dtype).eps > 1e-8
    solved = 0
    for weight in (.3, 1., 3., 30.):
        T = np.tril(rows.local(A)[:, rows.start:rows.start + rows.nloc])
        T += weight * np.tril(np.random.default_rng(rows.rank).random(T.shape), -1).astype(dtype)
        M = Triangle(T)
        for method in ("pseudo", "block"):
            for P in (M, M.solve, M.__call__):
                with pytest.raises(ValueError, match="Hermitian positive definite precond"):
                    pcg(op, rows.local(B), M=P, method=method)
            for tol in (1e-2, 1e-5 if single else 1e-10):
                history = []
                X, info = pcg(op, rows.local(B), M=lambda x: M.solve(x), method=method,
                              tol=tol, maxiter=60, callback=history.append)
                full = rows.allgather(X)
                assert np.isfinite(full).all()
                residual = np.linalg.norm(A.astype(complex) @ full - B, axis=0)
                good = info == 0
                assert np.all(residual[good] <= 1.001 * tol * np.linalg.norm(B, axis=0)[good])
                np.testing.assert_allclose(history[-1][good], residual[good], rtol=1e-3)
                solved += good.sum()
    assert solved


def test_callback_cannot_change_expected_shape_in_place():
    rows = RowLayout.from_local_size(2)

    def reshape(x):
        if not rows.rank:
            x.shape = (x.size, 1)
        return x

    bad = RowOperator(rows, reshape, matmat=reshape)
    for columns in (None, 2):
        with pytest.raises(ValueError, match="result shape"):
            bad @ rows.random(10, columns)

    A = RowOperator(rows, np.copy)
    M = SimpleNamespace(accepts_blocks=True, solve=reshape)
    with pytest.raises(ValueError, match="preconditioner output must have shape"):
        pcg(A, rows.random(11, 2), M=M)
    # A vector-only solve can still return a single column.
    b = rows.random(12)
    x, info = pcg(A, b, M=reshape)
    assert info == 0 and x.shape == b.shape
    np.testing.assert_allclose(x, b)


def test_failure_propagation():
    op, d = diagonal()
    rows = op.layout
    b = rows.random(3)
    fail = rows.rank == rows.size-1

    def boom(v):
        if fail:
            raise ValueError("injected")
        return v

    with pytest.raises(ValueError, match="PCG callback"):
        pcg(op, b, callback=boom)
    with pytest.raises(ValueError, match="PCG preconditioner"):
        pcg(op, np.column_stack([b, -b]), M=boom)
    with pytest.raises(ValueError, match="local rows"):
        pcg(op, b[:-1] if fail else b)
    with pytest.raises(ValueError, match="tol"):
        pcg(op, b, tol=-1. if fail else 1.)
    with pytest.raises(ValueError, match="shape"):
        pcg(op, b, x0=b[:-1] if fail else b)
    with pytest.raises(TypeError, match="callback"):
        pcg(op, b, callback=True)
    with pytest.raises(ValueError, match="block_size"):
        pcg(op, b, block_size=2, method="pseudo")
    with pytest.raises(ValueError, match="method"):
        pcg(op, b, method="wrong")
    if rows.size > 1:
        with pytest.raises(ValueError, match="same on all"):
            pcg(op, b, maxiter=rows.rank)
        with pytest.raises(ValueError, match="same on all"):
            pcg(op, b, M=boom if fail else None)
        with pytest.raises(ValueError, match="same on all"):
            pcg(op, b if fail else np.column_stack([b, b]))
        with pytest.raises(ValueError, match="layout"):
            other, _ = diagonal(25)
            pcg(op, b, M=other)
    x, info = pcg(op, b, M=lambda v: v/d)
    assert info == 0 and rows.norm(op @ x-b) < 1e-10


@pytest.mark.parametrize("wrap", [np.asarray, csr_matrix])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_coefficients_near_the_limits_of_the_dtype(dtype, wrap):
    limits = np.finfo(dtype)
    n = 5
    rows = RowLayout.from_global_size(n)
    T = 2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    Y = np.column_stack([np.arange(1., n+1), np.arange(n, 0., -1)])
    kwargs = dict(tol=200*limits.eps, maxiter=20)
    for power in (limits.minexp - limits.nmant, limits.maxexp - 2):
        op = RowOperator.from_local_matrix(rows, wrap(rows.local(np.ldexp(T, power).astype(dtype))))
        # All entries of A, X and B are exact.
        X = rows.local(np.ldexp(Y, -(power//2)).astype(dtype))
        B = rows.local(np.ldexp(T @ Y, power - power//2).astype(dtype))
        np.testing.assert_array_equal(op @ X, B)
        for method in ("pseudo", "block"):
            Z, info = pcg(op, B, method=method, **kwargs)
            np.testing.assert_array_equal(info, 0)
            np.testing.assert_allclose(Z, X, rtol=1e4*limits.eps)
        z, info = pcg(op, B[:, 0], **kwargs)
        assert info == 0
        sample = pcg_snapshots(op, B[:, 0], base=0, maxiter=n, depths=range(1, n+1))
        np.testing.assert_allclose(sample.estimate(), z, rtol=1e4*limits.eps)


@pytest.mark.parametrize("dtype,condition", [(np.complex64, 1e4), (np.complex128, 1e6),
                                             (np.complex128, 1e9)])
def test_ill_conditioned_complex_systems(dtype, condition):
    # The complex part of p* A p is rounding, far above eps times its real part.
    tol = 1e-3 if dtype == np.complex64 else 1e-6
    for n in (2, 6):
        rows = RowLayout.from_global_size(n)
        for seed in range(10):
            rng = np.random.default_rng(seed)
            Q = np.linalg.qr(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))[0]
            A = (Q*np.geomspace(1., 1./condition, n)) @ Q.conj().T
            A = ((A + A.conj().T)/2).astype(dtype)
            b = (rng.normal(size=n) + 1j*rng.normal(size=n)).astype(dtype)
            op = RowOperator.from_local_matrix(rows, rows.local(A))
            assert serial_pcg(A, b, tol=tol, maxiter=200)[1] == 0
            x, info = pcg(op, rows.local(b), tol=tol, maxiter=200)
            assert info == 0
            assert rows.norm(op @ x - rows.local(b)) <= 1.01*tol*np.linalg.norm(b)
            sample = pcg_snapshots(op, rows.local(b), base=0, maxiter=200, depths=[200], tol=tol)
            assert sample.info[0] == 0
            np.testing.assert_array_equal(sample.x_prev[0] + sample.x_diff[0], x)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_single_precision_residuals_are_checked_in_double(dtype):
    n = 200
    rows = RowLayout.from_global_size(n)
    tol = 2.e-7
    for seed in range(3):
        rng = np.random.default_rng(seed)
        Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
        A = (Q*np.linspace(1., 20., n)) @ Q.T
        A = ((A + A.T)/2).astype(dtype)
        B = rng.normal(size=(n, 2)).astype(dtype)
        op = RowOperator.from_local_matrix(rows, rows.local(A))
        for method in ("pseudo", "block"):
            X, info = pcg(op, rows.local(B), tol=tol, maxiter=3000, method=method)
            np.testing.assert_array_equal(info, 0)
            R = B.astype(complex) - A.astype(complex) @ rows.allgather(X)
            limits = tol*np.linalg.norm(B.astype(complex), axis=0)
            assert np.all(np.linalg.norm(R, axis=0) <= limits)


def faulty(rows, d, first):
    """Products with diag(d), except that the first one is first(x)."""
    calls = []

    def product(x):
        calls.append(x.shape)
        return first(x) if len(calls) == 1 else d.reshape((-1,) + (1,)*(x.ndim-1)) * x
    return RowOperator(rows, product, matmat=product)


@pytest.mark.parametrize("method,steps", [("pseudo", 6), ("block", 3)])
def test_restart_after_a_failed_residual_check(method, steps):
    # The recurrence residual vanishes after the wrong product. Finite
    # termination needs new search directions from there.
    n = 6
    rows = RowLayout.from_global_size(n)
    d = np.arange(1., n+1)[rows.rows]
    b = rows.random(4, 2)
    X, info = pcg(faulty(rows, d, np.copy), b, tol=1e-11, maxiter=steps+1, method=method)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(X, b/d[:, None], rtol=1e-9)


def test_last_iterate_is_checked():
    rows = RowLayout.from_global_size(4)
    e = rows.local(np.array([1., -1., 0., 0.]))
    history = []
    x, info = pcg(faulty(rows, np.ones(rows.nloc), lambda x: x + e), np.ones(rows.nloc),
                  maxiter=1, callback=history.append)
    assert info == 0 and history == [0.]
    np.testing.assert_array_equal(x, 1.)


def test_residual_beyond_the_range_of_the_dtype():
    rows = RowLayout.from_global_size(3)
    B = np.column_stack([np.full(rows.nloc, 1e308), np.ones(rows.nloc)])
    R, power = true_residual(Vectors(rows), RowOperator(rows, np.copy), B, -B)
    np.testing.assert_array_equal(np.ldexp(R, power - 1), B)


@pytest.mark.parametrize("wrap", [np.asarray, csr_matrix])
def test_integer_rows_on_one_rank(wrap):
    # The ranks must not decide on collective scaling from their own dtype.
    n = 6
    rows = RowLayout.from_global_size(n)
    T = 2*np.eye(n, dtype=int) - np.eye(n, k=1, dtype=int) - np.eye(n, k=-1, dtype=int)
    local = rows.local(T).astype(float if rows.rank else int)
    op = RowOperator.from_local_matrix(rows, wrap(local))
    B = rows.random(3, 3)
    X, info = pcg(op, B, tol=1e-10)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(op @ X, B, atol=1e-9)


def test_preconditioner_with_dtype_none():
    # NumPy and the serial solver read None as double precision.
    A = fd3d(6, 6, 6).astype(np.float32)
    rows = RowLayout.from_global_size(A.shape[0])
    op = RowOperator.from_local_matrix(rows, A[rows.rows])
    b = rows.random(1).astype(np.float32)
    x, info = pcg(op, b, M=SimpleNamespace(dtype=None, solve=lambda v: v/6), tol=1e-10)
    assert info == 0 and x.dtype == np.float64
    assert rows.norm(b - op @ x) <= 1.01e-10*rows.norm(b)
