from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
from schurilu import backend, parallel
from schurilu.utils import fd3d


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_product_uneven_and_empty_rows(dtype):
    rng = np.random.default_rng(28)
    rows, cols = 40711, 1024
    i = np.repeat(np.arange(0, rows, 11), rng.integers(1, 145, (rows + 10) // 11))
    j = rng.integers(cols, size=i.size)
    data: np.ndarray = rng.normal(size=i.size)
    if np.issubdtype(dtype, np.complexfloating):
        data = data + 1j * rng.normal(size=i.size)
    A = sparse.csr_matrix((data.astype(dtype), (i, j)), shape=(rows, cols))
    product = parallel.SpMV(A)
    assert product.shape == A.shape
    assert product.dtype == A.dtype
    x = rng.normal(size=(cols, 6)).astype(dtype)[:, ::2]
    expected = np.zeros((rows, x.shape[1]), dtype=dtype)
    np.add.at(expected, np.repeat(np.arange(rows), np.diff(A.indptr)), A.data[:, None] * x[A.indices])
    A.data.fill(0)
    np.testing.assert_array_equal(product(x), expected)
    for v, y in zip(x.T, expected.T):
        np.testing.assert_array_equal(product @ v, y)
    np.testing.assert_array_equal((product @ torch.from_numpy(x)).numpy(), expected)
    np.testing.assert_array_equal(product(1j * x), 1j * expected)
    assert product(x[:, :1]).shape == (rows, 1)
    assert product(x[:, :0]).shape == (rows, 0)


@pytest.mark.parametrize("shape", [(0, 0), (0, 7), (10, 0), (2, 5), (65539, 4)])
def test_product_empty(shape):
    mat = parallel.SpMV(sparse.csr_matrix(shape, dtype=float))
    for width in [None, 0, 3]:
        trailing = () if width is None else (width,)
        x = np.ones((shape[1], *trailing))
        np.testing.assert_array_equal(mat(x), np.zeros((shape[0], *trailing)))


def test_product_input_checks():
    A = sparse.csr_matrix((np.array([100, 100], dtype=np.int8), [0, 0], [0, 2]), shape=(1, 2))
    op = parallel.SpMV(A)
    np.testing.assert_array_equal(op([1, 2]), [200.])
    assert op.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(A.data, [100, 100])
    with pytest.raises(ValueError, match="shape"):
        op(np.ones(3))
    with pytest.raises(ValueError, match="NaN"):
        op(np.array([1., np.inf]))
    with pytest.raises(ValueError, match="NaN"):
        parallel.SpMV([[1., np.nan]])
    with pytest.raises(ValueError, match="b contains"):
        parallel.SpMV(sparse.csr_matrix((0, 1)))([np.nan])
    with pytest.raises(ValueError, match="autograd"):
        op(torch.ones(2, requires_grad=True))
    with pytest.raises(ValueError, match="shape"):
        si.fgmres(op, np.ones(2))


def test_product_concurrent():
    A = fd3d(37, 32, 31)
    op = parallel.SpMV(A)
    X = np.random.default_rng(2).normal(size=(9, A.shape[0])) + 1j
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(op, X))
    for x, y in zip(X, result):
        np.testing.assert_array_equal(A @ x, y)


@pytest.mark.parametrize("solver", [si.pcg, si.fgmres, si.fgmrez])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_krylov_parallel_system(solver, dtype):
    A = fd3d(30, 25, 26, shift=-1., dtype=dtype)
    x = np.random.default_rng(27).normal(size=A.shape[0]).astype(dtype)
    if solver is si.fgmrez:
        x = x + 1j * x[::-1]
    b = A @ x
    tol = 1e-5 if dtype == np.float32 else 1e-10
    M = parallel.fsai0(A)
    mat = parallel.SpMV(A)
    for operator, preconditioner in [(A, M), (mat, M), (mat, None)]:
        h: list[float] = []
        y, info = solver(operator, b, M=preconditioner, callback=h.append, tol=tol, maxiter=120)
        wide = np.result_type(y.dtype, np.float64)
        assert info == 0 and 0 < len(h) <= 120
        assert np.linalg.norm(b - A.astype(wide) @ y) <= tol * np.linalg.norm(b)


@pytest.mark.parametrize("exponent", [-700, 700])
@pytest.mark.parametrize("solver", [si.fgmres, si.pcg])
def test_parallel_scaled_matrix(exponent, solver):
    b = np.full(11, np.ldexp(1., exponent))
    op = parallel.SpMV(sparse.diags(b, format="csr"))
    y, info = solver(op, b, tol=1e-12, maxiter=2)
    assert info == 0
    np.testing.assert_allclose(y, 1., rtol=1e-12, atol=0.)


def test_product_fp32_convergence():
    delta = 2.**-15
    A = np.array([[1, 1], [1, 1 + delta]], np.float32)
    b = np.array([0., -delta], np.float32)
    x, info = si.pcg(parallel.SpMV(A), b, tol=1e-7, atol=0, maxiter=2)
    assert (info == 0) == (np.linalg.norm(b - A.astype(float) @ x) <= delta * 1e-7)


def test_one_long_row():
    n = 131073
    A = sparse.csr_array((np.ones(n), np.arange(n, dtype=np.int64),
                          np.array([0, 0, n, n, n], dtype=np.int64)), shape=(4, n))
    op = parallel.SpMV(A)
    b = np.arange(n, dtype=np.float64)
    assert op.shape == (4, n)
    np.testing.assert_array_equal(op(b), [0, n * (n - 1) // 2, 0, 0])
    np.testing.assert_array_equal(op.to_linear_operator() @ b, A @ b)


def test_tensor_product():
    a = torch.tensor([[2., -1., 0.], [0., 2., -1.]], dtype=torch.float64)
    b = torch.tensor([2., 1., -2.])
    for matrix in [a, a.to_sparse_csr()]:
        op = parallel.SpMV(matrix)
        torch.testing.assert_close(op(b), a @ b.double(), rtol=0, atol=0)
        np.testing.assert_array_equal(op(b.numpy()), [3., 4.])


@pytest.mark.parametrize("solver,dtype", [
    (si.fgmres, np.float32),
    (si.fgmres, np.float64),
    (si.fgmrez, np.complex128),
])
def test_restarted_solve_is_reproducible(solver, dtype):
    A = fd3d(41, 41, 39, shift=-2., dtype=dtype)
    b = np.random.default_rng(281).normal(size=A.shape[0]).astype(dtype)
    if np.iscomplexobj(b):
        b += 1j * b[::-1]
    tol = 1e-5 if dtype == np.float32 else 1e-10
    M = parallel.ilu0(A)
    op = parallel.SpMV(A)
    previous = torch.get_num_threads()
    try:
        for threads, system in [(1, A), (4, op), (2, A), (4, A)]:
            torch.set_num_threads(threads)
            history: list[float] = []
            x, info = solver(system, b, M=M, tol=tol, maxiter=60, restart=4, callback=history.append)
            assert info == 0 and 4 < len(history) <= 60
            wide = np.result_type(dtype, np.float64)
            assert np.linalg.norm(b - A.astype(wide) @ x) <= tol * np.linalg.norm(b)
            if threads == 1:
                first, trace = x, history
            else:
                np.testing.assert_array_equal(x, first)
                np.testing.assert_array_equal(history, trace)
    finally:
        torch.set_num_threads(previous)


def test_callback_failure_then_retry():
    A = fd3d(31, 28, 27, shift=-1)
    b = np.linspace(0, 1, A.shape[0])
    M = parallel.ilu0(A)

    def stop(_):
        raise RuntimeError("stop iteration")

    with pytest.raises(RuntimeError, match="stop iteration"):
        si.fgmres(A, b, M=M, callback=stop)
    with pytest.raises(ValueError, match="operator returned"):
        si.fgmres(lambda v: np.full_like(v, np.inf), b, M=M)
    for operator in [A, lambda v: A @ v, parallel.SpMV(A)]:
        x, info = si.fgmres(operator, b, M=M, tol=1e-9)
        assert info == 0
        assert np.linalg.norm(A @ x - b) <= 1e-9 * np.linalg.norm(b)


@pytest.mark.parametrize("factor_dtype", [np.float32, np.float64])
def test_system_uses_preconditioner_threads(monkeypatch, factor_dtype):
    A = fd3d(29, 31, 26, shift=-1, dtype=np.float32)
    M = parallel.ilu0(A, dtype=factor_dtype)
    b = np.ones(A.shape[0], np.float32)
    iterate = backend._core.iterate
    calls = []

    def run(*args):
        calls.append(args[-1])
        return iterate(*args)

    monkeypatch.setattr(backend._core, "iterate", run)
    x, info = si.fgmres(A, b, M=M, tol=1e-5)
    assert info == 0
    assert np.linalg.norm(b - A.astype(float) @ x) <= 1e-5 * np.linalg.norm(b)
    assert calls == [parallel._runtime]


@pytest.mark.parametrize("solver", [si.fgmres, si.fgmrez])
def test_unpreconditioned_restart_matches_explicit_identity(solver):
    A = fd3d(41, 41, 39, shift=-2.)
    b = np.random.default_rng(17).standard_normal(A.shape[0])
    if solver is si.fgmrez:
        b = b + 1j * b[::-1]
    op = parallel.SpMV(A)
    h: list[float] = []
    ref: list[float] = []
    x, info = solver(op, b, restart=4, maxiter=80, tol=1e-10, callback=h.append)
    y, status = solver(op, b, M=lambda v: v, restart=4, maxiter=80, tol=1e-10, callback=ref.append)
    assert info == status == 0 and len(h) > 4
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(h, ref)
    assert np.linalg.norm(b - A @ x) <= 1e-10 * np.linalg.norm(b)


def test_single_step_restarts():
    n = 64**3
    diagonal = np.ones(n)
    diagonal[3::4] = 3
    A = parallel.SpMV(sparse.diags(diagonal, format="csr"))
    b = diagonal + 1
    history: list[float] = []
    x, info = si.fgmres(A, b, x0=np.ones(n), restart=1, maxiter=5,
                        tol=1e-12, callback=history.append)
    assert info == 5
    np.testing.assert_allclose(history, np.sqrt(n) * .5 ** np.arange(1, 6), rtol=2e-14)
    np.testing.assert_allclose(b - diagonal * x, (1 - .5 * diagonal) ** 5, rtol=2e-14)


@pytest.mark.parametrize("kind", ["operator", "preconditioner"])
def test_nonfinite_batch_then_reuse(kind):
    n = 65539
    eye = sparse.eye(n, format="csr")
    op = parallel.SpMV(2. * eye) if kind == "operator" else parallel.ilu0(.5 * eye)
    b = np.ones((n, 3), order="F")
    b[-1, -1] = np.nan
    with pytest.raises(ValueError, match="b contains"):
        op(b)
    b[-1, -1] = np.finfo(float).max
    with pytest.raises(ValueError, match=kind + " returned"):
        op(b)
    b[-1, -1] = 1.
    np.testing.assert_array_equal(op(b), 2. * b)


def test_planczos_with_parallel_operators(monkeypatch):
    A = fd3d(12, 12, 12)
    v = np.linspace(1, 2, A.shape[0])
    ref = si.planczos(A, v, M=si.ilu0(A, backend="cpp"), m=12, backend="cpp")
    op = parallel.SpMV(A)
    monkeypatch.setattr(type(op), "_apply", lambda *args: pytest.fail("product left native code"))
    M = parallel.ilu0(A)
    before = torch.get_num_threads()
    try:
        for threads in (1, 2, 4):
            torch.set_num_threads(threads)
            np.testing.assert_array_equal(si.planczos(op, v, M=M, m=12), ref)
            np.testing.assert_array_equal(si.planczos(A, v, M=M, m=12), ref)
    finally:
        torch.set_num_threads(before)
    np.testing.assert_allclose(si.planczos(op, v, m=12, backend="python"),
                               si.planczos(A, v, m=12, backend="python"), rtol=1e-12)
