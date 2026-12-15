"""Native iterative solvers and callback boundaries."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator

import schurilu as si
from schurilu.utils import fd3d

pytestmark = pytest.mark.skipif(not si.backend.compiled_available(), reason="requires C++")


@pytest.mark.parametrize("solver", [si.fgmres, si.fgmrez, si.pcg])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_krylov_with_native_factors(monkeypatch, solver, dtype):
    n = 101
    A = diags([np.full(n, 4.), np.ones(n-1), np.ones(n-1)], [0, -1, 1], format="csr").astype(dtype)
    if np.iscomplexobj(A):
        A += diags([np.full(n-1, .5j), np.full(n-1, -.5j)], [-1, 1], dtype=dtype)
    with si.use_backend("cpp"):
        M = si.ilu0(A)
        monkeypatch.setattr(M, "solve", lambda _: pytest.fail("entered a Python solve"))
        b = np.linspace(-1, 2, n).astype(dtype)
        rtol = 2e-6 if np.finfo(dtype).eps > 1e-10 else 2e-13
        history = []
        x, status = solver(A, b, M=M, tol=rtol, maxiter=1, callback=history.append)
        assert status == 0 and len(history) == 1
        wide = A.astype(np.result_type(x.dtype, np.float64))
        assert np.linalg.norm(b - wide @ x) <= rtol * np.linalg.norm(b)
        np.testing.assert_allclose(si.planczos(A, b, M=M, m=4), 1, atol=rtol)


@pytest.mark.parametrize("solver", [si.fgmres, si.fgmrez, si.pcg])
def test_native_callbacks(solver):
    A = fd3d(5, 5, 1)
    b = np.arange(25) + 1.
    vectors, history = [], []

    def matvec(v):
        vectors.append(v)
        return (A @ v)[:, None]

    def monitor(r):
        history.append(r)
        if len(history) == 1:
            with si.use_backend("python"):
                np.testing.assert_allclose(si.ilu0(np.eye(2)).solve([1., 2.]), [1., 2.])

    with si.use_backend("cpp"):
        x, info = solver(matvec, b, M=LinearOperator(A.shape, lambda x: x / 4),
                         tol=1e-9, callback=monitor)
    assert info == 0
    assert np.linalg.norm(A @ x - b) <= 1e-9 * np.linalg.norm(b)
    np.testing.assert_allclose(vectors[-1], x)
    np.testing.assert_array_equal(vectors[0], np.zeros_like(x))
    np.testing.assert_allclose(history[-1], np.linalg.norm(A @ x - b), atol=1e-13)


def test_flexible_native_preconditioning():
    A = fd3d(7, 7, 1)
    b = np.linspace(0, 1, A.shape[0])
    states = []
    with si.use_backend("cpp"):
        factors = [si.ilu0(A), si.ilut(A, lfil=10)]

        def inverse(x):
            states.append(x)
            return factors[len(states) % 2](x)

        r = []
        x, info = si.fgmres(A, b, M=inverse, tol=1e-10, restart=3, callback=r.append)
        assert info == 0 and len(r) == len(states) > 3
        assert np.linalg.norm(b - A @ x) <= 1e-10 * np.linalg.norm(b)


def test_callback_errors_propagate():
    def fail(_):
        raise RuntimeError("stopped by caller")

    with si.use_backend("cpp"):
        for arg in ("M", "callback"):
            with pytest.raises(RuntimeError, match="stopped by caller"):
                si.fgmres(np.eye(4), np.ones(4), **{arg: fail})
        with pytest.raises(ValueError, match="shape"):
            si.pcg(lambda v: v[:-1], np.ones(4))
        with pytest.raises(ValueError, match="permutation"):
            si.backend._core.apply(("permute", None, np.zeros(4, np.int64), ("identity",)), np.ones(4))
        with pytest.raises(ValueError, match="column"):
            A = csr_matrix(np.eye(4))
            A.indices[0] = 4
            si.fgmres(A, np.ones(4))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_native_schur_actions(monkeypatch, dtype):
    A = fd3d(9, 9, 1).astype(dtype)
    p = np.random.default_rng(42).permutation(A.shape[0])
    b = np.ones(len(p), dtype=dtype)
    with si.use_backend("cpp"):
        f = si.ilut(A[p][:, p], nB=64)
        two = f.with_schur_solver(si.iluc(f.S), p=p)
        monkeypatch.setattr(si.ILUResult, "solve", lambda *_: pytest.fail("Python ILU solve"))
        gem = si.GeMSLR(A, p=p, lev_ptr=[0, 40, 64, 81], rank_k=5)
        for M in (two, gem):
            monkeypatch.setattr(M, "solve", lambda _: pytest.fail("Python block solve"))
            x, info = si.fgmres(A, b, M=M, tol=1e-8)
            assert info == 0
            assert np.linalg.norm(A @ x - b) < 1e-8 * np.linalg.norm(b)


def test_full_rank_respects_arnoldi_budget():
    A = fd3d(4, 4, 1)
    for name in ["python", "cpp"]:
        with si.use_backend(name):
            M = si.GeMSLR(A, p=np.arange(16), lev_ptr=[0, 8, 16],
                          rank_k=8, arnoldi_maxiter=2)
            assert M.levels[0]["Z"].shape[1] <= 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_arnoldi_sparse_and_callable(dtype):
    d = np.linspace(.05, 1., 80).astype(dtype)
    if np.iscomplexobj(d):
        d += .2j
    A = diags(d, format="csr")
    with si.use_backend("cpp"):
        for op in (A, A.dot):
            V, H, rank, steps = si.arnoldi(op, len(d), neig=3, dtype=dtype, tol=2e-7,
                                            maxiter=370, maxits=16)
            assert rank == 3 and 13 < steps <= 370
            assert V.dtype == H.dtype == dtype
            assert np.linalg.norm(A @ V - V @ H) < (1e-4 if d.real.dtype == np.float32 else 1e-6)


@pytest.mark.parametrize("options", [
    {"variant": "itsol", "bsize": 5},
    {"variant": "armsc", "last": "ilut"},
    {"variant": "armsc", "last": "superlu"},
])
def test_krylov_with_arms(monkeypatch, options):
    with si.use_backend("cpp"):
        A = fd3d(10, 10, 1)
        M = si.arms(A, nlev=3, **options)
        b = np.linspace(0., 1., 100)
        expected = M.solve(b)
        monkeypatch.setattr(M, "solve", lambda _: pytest.fail("Python ARMS solve"))
        if options["variant"] == "armsc":
            monkeypatch.setattr(M.last, "solve", lambda _: pytest.fail("Python last solve"))
        x, info = si.fgmres(A, b, M=M, maxiter=100, tol=1e-10)
        assert info == 0
        assert np.linalg.norm(A @ x - b) < 1e-10 * np.linalg.norm(b)
        assert np.isfinite(expected).all()


def test_invalid_factor_row_pointer():
    M = si.ilu0(np.eye(3), backend="cpp")
    M.L.indptr[0] = -1
    with pytest.raises(ValueError, match="indptr"):
        M.solve(np.ones(3))
    with pytest.raises(ValueError, match="indptr"):
        si.fgmres(np.eye(3), np.ones(3), M=M, backend="cpp")


def test_solve_mixed_index_widths_and_strided_data():
    M = si.ilu0(fd3d(4, 4, 1).astype(np.float32), backend="cpp")
    b = np.arange(32, dtype=np.complex128)[::2] + 1j
    expected = M.solve(b)
    M.L.indices = M.L.indices.astype(np.int64)
    M.U.indptr = M.U.indptr.astype(np.int64)
    M.L.data = np.repeat(M.L.data, 2)[::2]
    M.D = M.D[:, None]
    actual = M.solve(b[:, None])
    assert actual.dtype == np.complex128
    np.testing.assert_array_equal(actual, expected)

    M.L.indices[0] += 2**32
    with pytest.raises(ValueError, match="column index"):
        M.solve(b)


@pytest.mark.parametrize("index", [np.int32, np.int64])
def test_solve_rechecks_active_csr_entries(index):
    n = 36
    b = np.ones(n)
    M = si.ilu0(fd3d(n, 1, 1), backend="cpp")
    for block in (M.L, M.U):
        block.indptr = block.indptr.astype(index)
        block.indices = block.indices.astype(index)
    expected = M.solve(b)
    M.L.indices = np.append(M.L.indices, index(-1))
    M.L.data = np.append(M.L.data, 0.)
    np.testing.assert_array_equal(M.solve(b), expected)

    for pos, bad in [(0, -1), (15, n), (-1, np.iinfo(index).max)]:
        old = M.U.indices[pos]
        M.U.indices[pos] = bad
        with pytest.raises(ValueError, match="column index"):
            M.solve(b)
        M.U.indices[pos] = old

    M.L.indptr[16] = M.L.indptr[15] - 1
    with pytest.raises(ValueError, match="indptr"):
        M.solve(b)
