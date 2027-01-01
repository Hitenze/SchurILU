import sys
import warnings
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, aslinearoperator, splu

import schurilu as si
from schurilu._arith import _dot, _length
from schurilu.krylov import _common
from schurilu.utils import fd3d, rlap2d
from tests.conftest import REPRODUCIBLE_BLAS

BACKENDS = ["python", pytest.param("cpp", marks=pytest.mark.skipif(
    not si.backend.compiled_available(), reason="compiled kernels not built"))]
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
pcg, fgmres, fgmrez = (partial(f, method="pseudo") for f in (si.pcg, si.fgmres, si.fgmrez))
SOLVERS = [pcg, fgmres, fgmrez]


@pytest.fixture(autouse=True)
def reproducible_products(monkeypatch):
    """Give the Python pcg products whose rounding is the same in every call."""
    if not REPRODUCIBLE_BLAS:
        monkeypatch.setattr(np, "vdot", _dot)
        monkeypatch.setattr(sys.modules["schurilu.krylov.pcg"], "norm", _length)
        monkeypatch.setattr(_common, "norm", _length)


def _spd(dtype, n=(6, 5, 2)):
    A = fd3d(*n).tocsr().astype(dtype)
    if A.dtype.kind == "c":
        m = A.shape[0]
        A = (A + sparse.diags([0.1j, -0.1j], [1, -1], shape=(m, m), dtype=dtype)).tocsr()
    return A.astype(dtype)


def _general(dtype, n=60):
    rng = np.random.default_rng(5)
    A = sparse.random(n, n, density=0.08, format="csr", random_state=rng)
    A = A + sparse.diags(np.linspace(1, 3, n))
    if np.dtype(dtype).kind == "c":
        A = A + 0.5j * sparse.random(n, n, density=0.05, format="csr", random_state=rng)
    return A.tocsr().astype(dtype)


def _rhs(A, k, dtype=None, kind="random"):
    n = A.shape[0]
    dtype = np.dtype(dtype or A.dtype)
    rng = np.random.default_rng(k)
    B = rng.standard_normal((n, k))
    if dtype.kind == "c":
        B = B + 1j * rng.standard_normal((n, k))
    if kind == "duplicate":
        B[:, 1:] = B[:, :1]
    elif kind == "zero":
        B[:, ::2] = 0
    elif kind == "all_zero":
        B[:] = 0
    elif kind == "low_rank":
        B = B[:, :2] @ rng.standard_normal((2, k))
    elif kind == "scales":
        B = B * np.logspace(-6, 6, k)
    elif kind == "mixed":
        B[:, ::2] = 0
        B[0, ::2] = 1
        B[:, 1::3] = np.asarray(A @ np.ones((n, len(range(1, k, 3)))))
    return B.astype(dtype)


def _check(solver, A, B, **options):
    """Compare a block solve with one solve per column, for both widths of the C++ groups."""
    results = []
    compiled = si.backend._use_compiled(np.float64, options.get("backend"))
    for width in (8, 1) if compiled else (8,):
        with patch.object(_common, "_group_width", lambda *args: width):
            results.append(_check_columns(solver, A, B, **options))
    return results[0]


def _check_columns(solver, A, B, x0=None, tol=1e-6, atol=None, **options):
    k = B.shape[1]
    tols, atols = np.broadcast_to(tol, k), np.broadcast_to(0. if atol is None else atol, k)
    X, info = solver(A, B, x0=x0, tol=tol, atol=atol, **options)
    norms = []
    Y, info_again = solver(A, B, x0=x0, tol=tol, atol=atol, callback=norms.append, **options)
    assert X.shape == B.shape and info.shape == (k,) and info.dtype.kind == "i"
    np.testing.assert_array_equal(X, Y)
    np.testing.assert_array_equal(info, info_again)
    norms = np.reshape(norms, (-1, k))
    longest = 0
    for j in range(k):
        history = []
        x, status = solver(A, B[:, j], x0=None if x0 is None else x0[:, j], tol=tols[j],
                           atol=atols[j], callback=history.append, **options)
        assert X.dtype == x.dtype
        np.testing.assert_array_equal(X[:, j], x)
        np.testing.assert_array_equal(np.signbit(X[:, j].real), np.signbit(x.real))
        assert info[j] == status
        steps = len(history)
        np.testing.assert_array_equal(norms[:steps, j], history)
        assert np.all(norms[steps:, j] == norms[-1:, j])
        longest = max(longest, steps)
    assert len(norms) == longest
    return X, info


FACTORS = {
    "none": lambda A: None,
    "ilu0": si.ilu0,
    "iluk": lambda A: si.iluk(A, 1),
    "ilut": si.ilut,
    "iluc": si.iluc,
    "ilutp": si.ilutp,
    "fsai0": si.fsai0,
    "arms": lambda A: si.arms(A, 2, bsize=5),
    "armsc": lambda A: si.arms(A, 2, variant="armsc", tol_ind=0.6, last="ilut"),
    "armsc_superlu": lambda A: si.arms(A.astype(float), 1, variant="armsc", tol_ind=0.6)
    if A.dtype.kind == "f" else si.ilu0(A),
    "superlu": si.superlu,
    "gemslr": lambda A: si.GeMSLR(A, nlev=2, k=2, rank_k=3, partition="spectral"),
    "two_level": lambda A: (lambda f: f.with_schur_solver(si.ilu0(f.S)))(si.ilut(A, nB=40)),
    "two_level_lu": lambda A: (lambda f: f.with_schur_solver(splu(f.S.tocsc())))(si.ilut(A, nB=40)),
    "dense": lambda A: np.diag(1 / A.diagonal()),
    "sparse": lambda A: sparse.diags(1 / A.diagonal()).tocsr().astype(A.dtype),
}


USES_BLAS = {"superlu", "armsc_superlu", "two_level_lu", "dense"}


@pytest.mark.parametrize("name", FACTORS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_preconditioners_accept_blocks(name, backend):
    if name in USES_BLAS and not REPRODUCIBLE_BLAS:
        pytest.skip("the same solve can round differently")
    for dtype in DTYPES:
        A = _spd(dtype)
        with si.use_backend(backend):
            M = FACTORS[name](A)
            if hasattr(M, "solve"):
                for k in (0, 2, 9):
                    B = _rhs(A, k)
                    X = M.solve(B)
                    assert X.shape == B.shape
                    for x, b in zip(X.T, B.T):
                        y = M.solve(b)
                        assert x.dtype == y.dtype
                        if name == "superlu" or (name == "arms" and backend == "python"):
                            # SuperLU and NumPy may round differently on two-dimensional input.
                            np.testing.assert_allclose(x, y, rtol=20 * np.finfo(x.dtype).eps,
                                                       atol=20 * np.finfo(x.dtype).eps)
                        else:
                            np.testing.assert_array_equal(x, y)
                with pytest.raises(ValueError, match="shape"):
                    M.solve(np.ones((A.shape[0] + 1, 2)))
            for solver in SOLVERS:
                _check(solver, A, _rhs(A, 4, kind="mixed"), M=M, maxiter=25)


def test_mixed_precision_preconditioner_solve():
    A = _spd(np.float32)
    B = _rhs(A, 3, np.complex128)
    for backend in ("python", "auto"):
        M = si.ilut(A, backend=backend)
        X = M.solve(B)
        assert X.dtype == np.complex128
        np.testing.assert_array_equal(X, np.column_stack([M.solve(b) for b in B.T]))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["random", "duplicate", "zero", "all_zero", "low_rank", "scales",
                                  "mixed"])
def test_right_hand_sides(kind, dtype, backend):
    A = _spd(dtype)
    M = si.ilu0(A, backend=backend)
    for k in (2, 5, 11):
        B = _rhs(A, k, kind=kind)
        for solver in SOLVERS:
            X, info = _check(solver, A, B, M=M, backend=backend)
            assert not info.any()
            limit = 1e-6 * np.linalg.norm(B.astype(complex), axis=0)
            assert np.all(np.linalg.norm(B - A.astype(complex) @ X, axis=0) <= 1.01 * limit)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_restarts_limits_and_start_vectors(dtype, backend):
    A = _general(dtype)
    B = _rhs(A, 10, kind="mixed")
    x0 = _rhs(A, 10)
    for restart in (1, 3, 7, 80):
        for maxiter in (0, 1, 4, 30):
            _check(fgmres, A, B, x0=x0, restart=restart, maxiter=maxiter, backend=backend)
    for maxiter in (0, 1, 9):
        _check(pcg, _spd(dtype), B, x0=x0, maxiter=maxiter, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_early_restarts(backend):
    # Near roundoff the estimate converges before the residual, so the cycles of the
    # columns start at different iterations.
    A = fd3d(12, 12).astype(np.float32)
    for scale in (1, 1.5, 3):
        _check(fgmres, A, _rhs(A, 9, kind="mixed"), tol=scale * np.finfo(np.float32).eps,
               maxiter=60, restart=30, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_breakdown_reports_the_column(backend):
    A = sparse.diags([1., 1., 1., -1.]).tocsr()
    B = np.eye(4) + np.diag([1., 1.], 2)
    _, info = _check(pcg, A, B, backend=backend)
    np.testing.assert_array_equal(info, [0, 0, 0, -1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_tolerance_per_column(backend):
    A = _spd(np.float64)
    B = _rhs(A, 6)
    for solver in SOLVERS:
        X, info = _check(solver, A, B, tol=np.logspace(-2, -9, 6), atol=[0, 1, 0, 0, 0, 1e-3],
                         backend=backend)
        assert not info.any()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_extreme_scales(scale, backend):
    A = _spd(np.float64)
    B = _rhs(A, 5)
    for solver in SOLVERS:
        _check(solver, A * scale, B * min(scale, 1.) * 1e-3, backend=backend)
    B *= [1, 0, 1e-306, 1e-3, 1e-310]
    for solver in SOLVERS:
        _check(solver, A, B, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_operators_that_take_one_vector(backend):
    A = _spd(np.float64)
    n = A.shape[0]
    d = A.diagonal()

    def matvec(x):
        assert x.shape == (n,)
        return A @ x

    def jacobi(x):
        assert x.shape == (n,)
        return x / d

    class Inverse:
        solve = staticmethod(jacobi)

    B = _rhs(A, 5)
    for solver in SOLVERS:
        expected = _check(solver, A, B, M=jacobi, backend=backend)[0]
        for op in (matvec, aslinearoperator(A), LinearOperator((n, n), matvec=matvec, dtype=float)):
            for M in (jacobi, Inverse(), LinearOperator((n, n), matvec=jacobi, dtype=float)):
                X, info = _check(solver, op, B, M=M, backend=backend)
                assert not info.any()
                np.testing.assert_allclose(X, expected, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_step_with_exact_factors(backend):
    A = _general(np.float64)
    M = si.ilut(A, droptol=0, lfil=A.shape[0], backend=backend)
    steps = []
    X, info = fgmres(A, _rhs(A, 9), M=M, tol=1e-10, callback=steps.append, backend=backend)
    assert len(steps) == 1 and not info.any()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", SOLVERS)
def test_shapes(solver, backend):
    A = _spd(np.float64)
    n = A.shape[0]
    b = np.ones(n)
    x, info = solver(A, b, backend=backend)
    y, status = solver(A, b[:, None], x0=np.zeros((n, 1)), backend=backend)
    assert y.shape == (n,) and isinstance(status, int)
    np.testing.assert_array_equal(x, y)
    X, infos = solver(A, np.empty((n, 0)), backend=backend)
    assert X.shape == (n, 0) and infos.shape == (0,)
    X, infos = solver(A, np.ones((n, 3), order="F"), backend=backend)
    np.testing.assert_array_equal(X, np.column_stack([x] * 3))
    X, infos = solver(np.array([[2.]]), np.array([[1., 2, 3]]), backend=backend)
    np.testing.assert_allclose(X, [[.5, 1, 1.5]])
    X, _ = solver(A, np.ones((n, 2), dtype=int), backend=backend)
    assert X.shape == (n, 2)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", SOLVERS)
def test_empty_system(solver, backend):
    A = sparse.csr_matrix((0, 0))
    try:
        solver(A, np.empty(0), backend=backend)
    except Exception:
        pytest.skip("this SciPy has no norm of an empty vector")
    X, infos = solver(A, np.empty((0, 3)), backend=backend)
    assert X.shape == (0, 3) and not infos.any()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", SOLVERS)
def test_invalid_blocks(solver, backend):
    A = _spd(np.float64)
    n = A.shape[0]
    B = np.ones((n, 3))
    for options, message in (
            ({"tol": [1e-6, 1e-6]}, "tol must be a number"),
            ({"tol": [1e-6, -1, 1e-6]}, "tol must be finite"),
            ({"atol": [1., np.nan, 1.]}, "atol must be finite"),
            ({"tol": "small"}, "tol must be a number"),
            ({"x0": np.ones(n)}, "x0 must have shape"), ({"x0": np.ones((n, 2))}, "x0 must have shape"),
            ({"x0": np.full((n, 3), np.nan)}, "x0 contains NaN"), ({"maxiter": -1}, "maxiter")):
        with pytest.raises(ValueError, match=message):
            solver(A, B, backend=backend, **options)
    B[2, 1] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        solver(A, B, backend=backend)
    with pytest.raises(ValueError, match="b must be a vector"):
        solver(A, np.ones((n, 3, 1)), backend=backend)
    with pytest.raises(ValueError, match="preconditioner returned NaN or Inf"):
        solver(A, np.ones((n, 3)), M=lambda x: x * np.nan, backend=backend)


@pytest.mark.skipif(not si.backend.compiled_available(), reason="compiled kernels not built")
@pytest.mark.parametrize("solver", SOLVERS)
def test_backends_agree(solver):
    A = rlap2d(12, 12, 0.2, 0.5) if solver is not pcg else fd3d(12, 12)
    B = _rhs(A, 10, np.float64, kind="mixed")
    results = []
    for name in ("python", "cpp"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            M = si.ilut(A, backend=name)
        norms = []
        X, info = solver(A, B, M=M, tol=1e-8, callback=norms.append, backend=name)
        results.append((X, info, np.array(norms)))
    (X, info, norms), (Y, status, history) = results
    np.testing.assert_array_equal(info, status)
    np.testing.assert_allclose(X, Y, rtol=1e-6, atol=1e-8)
    assert norms.shape == history.shape


def test_group_width():
    A = _spd(np.float64)
    n = A.shape[0]
    a, call = _common.native(A, n, A.dtype, inverse=False), ("callback", None)
    heavy = ("permute", None, None, ("csr", (np.zeros(1, int), np.zeros(1, int), np.ones(20 * n))))
    assert _common._group_width(a, ("identity",), n, 0) == 8
    assert _common._group_width(a, ("identity",), n, 30) == 1
    assert _common._group_width(a, heavy, n, 30) == 8
    assert _common._group_width(a, call, n, 0) == 1
    assert _common._group_width(heavy, call, n, 0) == 8


@pytest.mark.parametrize("backend", BACKENDS)
def test_callback_exceptions_stop_the_solve(backend):
    def stop(norms):
        assert norms.shape == (4,)
        raise RuntimeError("enough")

    A = _spd(np.float64)
    with pytest.raises(RuntimeError, match="enough"):
        pcg(A, _rhs(A, 4), callback=stop, backend=backend)
