"""Run with one, two or four MPI ranks and a launcher timeout."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu.distributed import RowLayout, RowOperator, pcg
from schurilu.distributed._pcg import _pcg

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


def test_hss_preconditioner_uses_solve():
    from schurilu import kernels

    rows = RowLayout.from_global_size(9)
    K = kernels.matrix(rows.random(23, 2), layout=rows, length_scale=.35, noise=.25)
    # One dense leaf makes H an exact inverse preconditioner via H.solve.
    H = kernels.hss(K, leaf_size=16)
    b = rows.random(24, 2)
    X, info = pcg(K, b, M=H, tol=1.e-10, method="pseudo", maxiter=1)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(K @ X, b, atol=1.e-11)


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
