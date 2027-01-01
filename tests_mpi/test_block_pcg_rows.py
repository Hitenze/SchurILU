"""True block CG and independent confirmations on distributed rows."""

import faulthandler
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu.distributed import RowLayout, RowOperator, _block_pcg, _pcg as _drivers, pcg
from schurilu.distributed._pcg import _pcg
from schurilu.krylov import pcg as serial_pcg


def diagonal(n=15):
    rows = RowLayout.from_global_size(n)
    d = np.linspace(.5, 2., n)[rows.rows]
    op = RowOperator(rows, lambda x: d*x, matmat=lambda X: d[:, None]*X)
    return op, d


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_shared_space_converges_in_four_steps(dtype):
    rng = np.random.default_rng(123)
    n = 12
    rows = RowLayout.from_global_size(n)
    C = rng.normal(size=(n, n))
    B = rng.normal(size=(n, 3))
    if np.dtype(dtype).kind == "c":
        C = C + 1j*rng.normal(size=(n, n))
        B = B + 1j*rng.normal(size=(n, 3))
    A = (C.conj().T @ C + n*np.eye(n)).astype(dtype)
    op = RowOperator.from_local_matrix(rows, rows.local(A))
    b = rows.local(B.astype(dtype))
    tol = 2.e-5 if np.finfo(dtype).eps > 1.e-8 else 1.e-9
    history = []
    X, info = pcg(op, b, tol=tol, maxiter=4, method="block", callback=history.append)
    assert X.dtype == dtype and len(history) == 4
    np.testing.assert_array_equal(info, 0)
    norm = rows.column_norms(b - op @ X)
    assert np.all(norm <= tol*rows.column_norms(b))
    np.testing.assert_allclose(history[-1], norm, atol=tol/3)
    _, pseudo = pcg(op, b, tol=tol, maxiter=4, method="pseudo")
    np.testing.assert_array_equal(pseudo, 4)


@pytest.mark.parametrize("method", ["auto", "block"])
def test_block_galerkin_with_initial_guess(method):
    op, d = diagonal(23)
    rows = op.layout
    B = rows.random(3, 4)
    start = rows.random(2, 4)
    Z = (B - op @ start) / np.sqrt(d[:, None])
    P = SimpleNamespace(accepts_blocks=True, solve=lambda X: X/np.sqrt(d[:, None]))
    X, info = pcg(op, B, x0=start, M=P, tol=0., maxiter=1, method=method)
    np.testing.assert_array_equal(info, 1)
    np.testing.assert_allclose(rows.dot(Z, B - op @ X), 0., atol=1.e-11)


def test_rank_deficiency_nearly_dependent_and_scaled_columns():
    op, d = diagonal(18)
    rows = op.layout
    B = rows.random(7, 3)
    B = np.column_stack([B, B[:, 0], B[:, 1] + 1.e-10*B[:, 2], B[:, 0] - B[:, 1]])
    B = B + 1j*B
    scales = np.array([1.e-250, 1., 1.e250, 1., 2.e-80, 3.])
    b = B * scales
    b.setflags(write=False)
    x, status = pcg(op, b, tol=1.e-11, method="block", maxiter=70)
    np.testing.assert_array_equal(status, 0)
    np.testing.assert_allclose(x / scales, B / d[:, None], rtol=1.e-10, atol=1.e-11)
    np.testing.assert_allclose(b, B * scales)


def test_locking_and_active_column_ids():
    op, d = diagonal(15)
    rows = op.layout
    B = rows.random(11, 5)
    B[:, 0] = 0.
    B[:, 1] = rows.local(np.eye(15)[:, 0])
    x0 = np.zeros_like(B)
    x0[:, -1] = B[:, -1] / d
    states = []

    def observe(step, X, active):
        states.append((step, X.copy(), active))

    X, info = _pcg(op, B, x0=x0, method="block", _observe=observe,
                   tol=[0., 1.e-9, 1.e-10, 1.e-8, 1.e-9], maxiter=30)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_array_equal(states[0][2], np.arange(5))
    np.testing.assert_array_equal(states[1][2], [1, 2, 3])
    np.testing.assert_array_equal(states[2][2], [2, 3])
    for _, Y, _ in states[1:]:
        np.testing.assert_array_equal(Y[:, 1], X[:, 1])
        np.testing.assert_array_equal(Y[:, -1], x0[:, -1])


def test_group_sizes_limit_calls_and_callbacks():
    rows = RowLayout.from_local_size(9 if not MPI.COMM_WORLD.rank else 0)
    d = np.arange(rows.start, rows.stop) + 1.
    products = []
    solves = []
    history = []

    def action(X):
        products.append(X.shape[1])
        return d[:, None]*X

    def precondition(X):
        solves.append(X.shape[1])
        X /= d[:, None]
        return X

    op = RowOperator(rows, lambda x: d*x, matmat=action)
    M = SimpleNamespace(accepts_blocks=True, solve=precondition)
    B = rows.random(123, 7)
    x0 = rows.random(456, 7)
    X, info = pcg(op, B, x0=x0, M=M, method="block", block_size=3, callback=history.append)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(d[:, None]*X, B, atol=1.e-11)
    assert max(products) == 3 and solves == [3, 2, 2]
    assert len(history) == 3
    np.testing.assert_allclose(history[0][:3], 0., atol=1.e-11)
    np.testing.assert_allclose(history[0][3:], rows.column_norms(B[:, 3:] - d[:, None]*x0[:, 3:]))
    np.testing.assert_allclose(history[-1], 0., atol=1.e-11)


def test_curvature_breakdown_and_collective_failures():
    op, d = diagonal(8)
    rows = op.layout
    d[rows.start + np.arange(rows.nloc) == 0] = -1.
    I = rows.local(np.eye(8))
    B = np.column_stack([I[:, 0], I[:, 1], I[:, 2]+I[:, 3]])
    history = []
    X, info = pcg(op, B, method="block", callback=history.append)
    np.testing.assert_array_equal(info, [-1, 0, 0])
    assert len(history) == 2
    np.testing.assert_allclose(rows.column_norms(B - op @ X), history[-1], atol=1.e-13)
    with pytest.raises(ValueError, match="block_size"):
        pcg(op, B, method="block", block_size=0)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            pcg(op, B, method="block", block_size=rows.rank+1)

    def bad(_):
        if rows.rank == rows.size-1:
            raise ValueError("injected")

    with pytest.raises(ValueError, match="injected"):
        pcg(op, B[:, 1:], method="block", callback=bad)
    assert rows.sum(1) == rows.size


@pytest.mark.parametrize("method", ["pseudo", "block"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_unrepresentable_solution_isolated_to_one_rhs(method, dtype):
    rows = RowLayout.from_global_size(2)
    big = 1.e30 if np.finfo(dtype).eps > 1.e-8 else 1.e300
    d = rows.local(np.array([1./big, 1.], dtype=dtype))
    A = RowOperator(rows, lambda x: d*x, matmat=lambda X: d[:, None]*X, dtype=dtype)
    B = rows.local(np.diag([big, 1.]).astype(dtype))
    history = []
    with np.errstate(over="raise", invalid="raise"):
        X, status = pcg(A, B, method=method, callback=history.append, maxiter=3)
    np.testing.assert_array_equal(status, [-1, 0])
    np.testing.assert_array_equal(X[:, 0], 0.)
    np.testing.assert_array_equal(X[:, 1], B[:, 1])
    assert len(history) == 1
    np.testing.assert_allclose(history[-1], rows.column_norms(B - A @ X))


@pytest.mark.parametrize("method", ["block", "pseudo"])
def test_verify_original_block_action_when_one_column_remains(method):
    rows = RowLayout.from_global_size(3)
    eps = np.finfo(np.float32).eps
    # Emulate a few ulps of difference between a GEMV and a GEMM. The
    # completed solution must meet the tolerance for the block action.
    A = RowOperator(rows, lambda x: x, matmat=lambda X: (1.+4*eps)*X, dtype=np.float32)
    B = rows.local(np.eye(3, 2, dtype=np.float32))
    B[:, 0] = 0.
    history = []
    X, status = pcg(A, B, method=method, tol=eps, callback=history.append, maxiter=1)
    np.testing.assert_array_equal(status, [0, 1])
    np.testing.assert_allclose(history[-1], rows.column_norms(B - A @ X))
    X, status = pcg(A, B, method=method, tol=eps, maxiter=2)
    np.testing.assert_array_equal(status, [0, 0])
    assert np.all(rows.column_norms(B - A @ X) <= eps*rows.column_norms(B))


def test_complex_curvature_and_invalid_preconditioners():
    rows = RowLayout.from_global_size(2)
    d = rows.local(np.array([1.+1.j, 1.]))
    A = RowOperator(rows, lambda x: d*x, matmat=lambda X: d[:, None]*X, dtype=complex)
    B = rows.local(np.eye(2))
    X, status = pcg(A, B, method="block")
    np.testing.assert_array_equal(status, [-1, 0])
    np.testing.assert_allclose(X[:, 1], B[:, 1])
    A.is_hermitian = False
    with pytest.raises(ValueError, match="Hermitian"):
        pcg(A, B)
    op, _ = diagonal(2)
    bad = SimpleNamespace(layout=rows, shape=(3, 3), solve=lambda x: x)
    with pytest.raises(ValueError, match="shape"):
        pcg(op, B*0., M=bad)
    bad = SimpleNamespace(layout=rows, is_hermitian=False, solve=lambda x: x)
    with pytest.raises(ValueError, match="Hermitian"):
        pcg(op, B*0., M=bad)
    with pytest.raises(ValueError, match="real"):
        pcg(op, B, atol=np.array([0., 1.j]))


def test_small_local_gram_products_with_underflow_traps():
    rows = RowLayout.from_global_size(4)
    I = np.eye(2, dtype=np.complex128)
    B = rows.local(np.vstack([I, 1.e-200*I]))

    def action(x):
        assert np.geterr()["under"] == "raise"
        return x

    A = RowOperator(rows, action, matmat=action, dtype=B.dtype)
    with np.errstate(under="raise"):
        X, status = pcg(A, B, method="block", maxiter=1)
    np.testing.assert_array_equal(status, 0)
    np.testing.assert_allclose(X, B, rtol=1.e-12, atol=0.)


def test_negative_block_direction_with_positive_individual_curvatures():
    rows = RowLayout.from_global_size(3)
    A = RowOperator.from_local_matrix(rows, rows.local(np.diag([1., -1., 2.])))
    B = rows.local(np.array([[1., 1., 0.], [.5, -.5, 0.], [0., 0., 1.]]))
    G = rows.dot(B, A @ B)
    assert np.all(np.diag(G) > 0.) and np.linalg.eigvalsh(G)[0] < 0.
    history = []
    X, status = pcg(A, B, method="block", maxiter=4, callback=history.append)
    np.testing.assert_array_equal(status, [-2, -2, 0])
    assert len(history) == 2
    np.testing.assert_allclose(history[-1], rows.column_norms(B - A @ X))
    np.testing.assert_allclose(X[:, -1], .5*B[:, -1])


def spd(n, condition, dtype, seed):
    rng = np.random.default_rng(seed)
    Q, B = rng.normal(size=(n, n)), rng.normal(size=(n, 6))
    if np.dtype(dtype).kind == "c":
        Q, B = Q + 1j*rng.normal(size=(n, n)), B + 1j*rng.normal(size=(n, 6))
    Q = np.linalg.qr(Q)[0]
    A = (Q*np.geomspace(1., 1./condition, n)) @ Q.conj().T
    return ((A + A.conj().T)/2).astype(dtype), B.astype(dtype)


@pytest.mark.parametrize("dtype,condition,tol", [
    (np.float64, 1e4, 1e-10), (np.float64, 1e6, 1e-8), (np.float64, 1e9, 1e-7),
    (np.complex128, 1e6, 1e-8), (np.float32, 1e4, 1e-4), (np.complex64, 1e3, 1e-4)])
@pytest.mark.parametrize("preconditioned", [False, True])
def test_iteration_counts_of_the_serial_solver(dtype, condition, tol, preconditioned):
    n = 80
    rows = RowLayout.from_global_size(n)
    A, B = spd(n, condition, dtype, 5)
    local = serial = None
    if preconditioned:
        s = np.geomspace(1., 10., n)[np.random.default_rng(8).permutation(n)]
        A = (A*s*s[:, None]).astype(dtype)

        def serial(v):
            return (v.T/(s*s)).T.astype(dtype)

        def local(v):
            return (v.T/(s*s)[rows.rows]).T.astype(dtype)
    counts, history = [], []
    _, info = serial_pcg(A, B, M=serial, tol=tol, maxiter=900, method="block",
                         callback=counts.append)
    np.testing.assert_array_equal(info, 0)
    op = RowOperator.from_local_matrix(rows, rows.local(A))
    X, info = pcg(op, rows.local(B), M=local, tol=tol, maxiter=900, method="block",
                  callback=history.append)
    np.testing.assert_array_equal(info, 0)
    assert len(history) <= 1.2*len(counts) + 2
    R = B - A.astype(complex) @ rows.allgather(X)
    assert np.all(np.linalg.norm(R, axis=0) <= 1.01*tol*np.linalg.norm(B, axis=0))


def test_block_with_a_preconditioner_that_is_not_quite_hermitian():
    n = 60
    rows = RowLayout.from_global_size(n)
    A, B = spd(n, 1e4, float, 2)
    skew = 1e-6*np.triu(np.random.default_rng(4).normal(size=(n, n)), 1)
    P = np.eye(n) + skew - skew.T
    op = RowOperator.from_local_matrix(rows, rows.local(A))
    M = RowOperator.from_local_matrix(rows, rows.local(P))
    history = []
    X, info = pcg(op, rows.local(B), M=M, tol=1e-9, maxiter=200, method="block",
                  callback=history.append)
    np.testing.assert_array_equal(info, 0)
    assert len(history) <= 60


def test_limit_and_history_with_a_column_that_misses_the_tolerance():
    # Products with a relative error of 1e-5 leave a gap to the true residual.
    n = 40
    rows = RowLayout.from_global_size(n)
    d = np.linspace(1., 2., n)[rows.rows]
    calls = []

    def product(X):
        calls.append(X.shape)
        return d[:, None]*X*(1. + 1e-5*(len(calls) < 3))
    op = RowOperator(rows, lambda x: d*x, matmat=product)
    B = rows.random(6, 3)
    tol = [1e-3, 1e-7, 1e-9]
    history = []
    X, info = pcg(op, B, tol=tol, maxiter=40, method="block", callback=history.append)
    np.testing.assert_array_equal(info, 0)
    assert 5 < len(history) < 25
    assert np.all(rows.column_norms(B - d[:, None]*X) <= np.array(tol)*rows.column_norms(B))
    np.testing.assert_allclose(history[-1], rows.column_norms(B - d[:, None]*X), rtol=1e-3)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_residuals_that_are_only_rounding(dtype):
    # The block space is exhausted long before the limit. It starts again
    # from the true residual, so the last iterate stays accurate.
    n = 12
    rows = RowLayout.from_global_size(n)
    A, B = spd(n, 1e2, dtype, 9)
    for matrix in (A, np.eye(n, dtype=dtype)):
        op = RowOperator.from_local_matrix(rows, rows.local(matrix))
        history = []
        X, info = pcg(op, rows.local(B), tol=0., maxiter=25, method="block",
                      callback=history.append)
        assert np.all((info == 25) | (info == 0)) and (len(history) == 25 or not info.any())
        R = B - matrix.astype(complex) @ rows.allgather(X)
        limits = 1e3*np.finfo(dtype).eps*np.linalg.norm(B, axis=0)
        assert np.all(np.linalg.norm(R, axis=0) <= limits)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("n, k", [(12, 2), (15, 6), (60, 5)])
def test_inconsistent_columns_of_a_singular_system(n, k, dtype):
    # Constant vectors span the null space. The first columns have no solution.
    rows = RowLayout.from_global_size(n)
    A = 2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    A[0, 0] = A[-1, -1] = 1.
    op = RowOperator.from_local_matrix(rows, rows.local(A.astype(dtype)))
    tol = 1e-3 if dtype == np.float32 else 1e-6
    for seed in range(8):
        B = np.random.default_rng(seed).normal(size=(n, k))
        B -= B.mean(axis=0)
        bad = 1 + seed % (k-1)
        B[:, :bad] += 1.
        B = B.astype(dtype)
        X, info = pcg(op, rows.local(B), tol=tol, maxiter=5*n + 50)
        assert info[:bad].all() and not info[bad:].any()
        R = B - A @ rows.allgather(X)
        limits = 1.02*tol*np.linalg.norm(B, axis=0)
        assert np.all(np.linalg.norm(R, axis=0)[bad:] <= limits[bad:])


def test_definite_system_with_a_wide_range_stays_in_one_block():
    n = 100
    rows = RowLayout.from_global_size(n)
    rng = np.random.default_rng(0)
    d = 10.**rng.uniform(-6., 6., n)
    A, B = spd(n, 1e3, float, 3)
    op = RowOperator.from_local_matrix(rows, rows.local(A*d*d[:, None]))
    diagonal = (np.diag(A)*d*d)[rows.rows]
    history = []
    X, info = pcg(op, rows.local(B), M=lambda v: (v.T/diagonal).T, tol=1e-3, maxiter=n,
                  callback=history.append)
    np.testing.assert_array_equal(info, 0)
    assert len(history) <= 60    # separate recurrences take more than n


class FailingNumpy:
    """NumPy whose functions run out of memory at a given count, unless they make no array."""
    no_array = "copyto", "count_nonzero", "result_type"

    def __init__(self, module=np):
        self.module, self.calls, self.limit = module, 0, 0

    def __getattr__(self, name):
        value = getattr(self.module, name)
        if name == "linalg":
            return SimpleNamespace(LinAlgError=value.LinAlgError, norm=self.counted(value.norm))
        if isinstance(value, type) or not callable(value) or name in self.no_array:
            return value
        return self.counted(value)

    def counted(self, func):
        def call(*args, **kwargs):
            if kwargs.get("out") is None:
                self.calls += 1
                if self.calls == self.limit:
                    raise MemoryError("no room")
            return func(*args, **kwargs)
        return call


@pytest.mark.parametrize("singular", [False, True])
def test_failure_of_any_small_array(singular, monkeypatch):
    """The arrays of one number per column count too. The other ranks must not wait."""
    n, k = 15, 3
    rows = RowLayout.from_global_size(n)
    A = 2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    B = np.random.default_rng(1).normal(size=(n, k))
    if singular:    # the first column leaves the block
        A[0, 0] = A[-1, -1] = 1.
        B -= B.mean(axis=0)
        B[:, 0] += 1.
    op, b = RowOperator.from_local_matrix(rows, rows.local(A)), rows.local(B)
    expected = pcg(op, b, maxiter=40)
    arrays = FailingNumpy()
    for module in (_block_pcg, _drivers):
        monkeypatch.setattr(module, "np", arrays)

    def run(limit):
        arrays.calls, arrays.limit = 0, limit if rows.rank == rows.size-1 else 0
        return pcg(op, b, maxiter=40)
    X, info = run(0)
    np.testing.assert_array_equal(info, expected[1])
    np.testing.assert_array_equal(X, expected[0])
    total = rows.comm.allgather(arrays.calls)[-1]
    assert total > 20
    faulthandler.dump_traceback_later(120, exit=True)    # if the ranks wait for each other
    for limit in range(1, total+1):
        with pytest.raises(MemoryError, match="no room"):
            run(limit)
        rows.comm.Barrier()
    faulthandler.cancel_dump_traceback_later()


def test_callback_gets_the_residual_of_a_column_that_is_done():
    """A cannot solve the first column. The second one leaves the block with a smaller residual."""
    A = np.diag([1., 0., 1., 1.]).astype(np.float32)
    B = np.array([[1., 0.], [2., 0.], [0., 1.], [0., 1.]], np.float32)
    rows = RowLayout.from_global_size(4)
    norms = []
    X, info = pcg(RowOperator.from_local_matrix(rows, A[rows.rows]), B[rows.rows], tol=1e-9, maxiter=3,
                     callback=lambda x: norms.append(x))
    assert info[0] and not info[1]
    exact = rows.column_norms(B[rows.rows] - A[rows.rows] @ rows.allgather(X).astype(float))
    np.testing.assert_allclose(norms[-1], exact, atol=1e-9 * np.sqrt(2))
