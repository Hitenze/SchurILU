"""Results of the block solvers, checked with the system as given."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import schurilu as si
from schurilu.utils import fd3d

BACKENDS = ["python"] + (["cpp"] if si.backend.compiled_available() else [])
SOLVERS = [si.pcg, si.fgmres, si.fgmrez]


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture(params=["block", "pseudo"])
def method(request):
    return request.param


def residuals(A, B, X):
    """Absolute, with A dense in double precision."""
    wide = np.result_type(X.dtype, np.float64)
    return np.linalg.norm(B.astype(wide) - A @ X.astype(wide), axis=0)


def assembled(n=150):
    """Values, rows, columns and the dense sum of a path's elements and a diagonal."""
    c = np.random.default_rng(0).random(n - 1) + 0.1
    i = np.arange(n - 1)
    rows, cols = np.r_[i, i, i + 1, i + 1, :n], np.r_[i, i + 1, i, i + 1, :n]
    return np.r_[c, -c, -c, c, np.full(n, 0.3)], rows, cols


# Duplicate entries --------------------------------------------------------------------

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
@pytest.mark.parametrize("form", ["coo", "csr", "csc"])
def test_duplicates_are_summed_in_double_precision(solver, form, dtype, backend, method):
    values, rows, cols = assembled()
    values = values.astype(dtype)
    n = rows.max() + 1
    dense = np.zeros((n, n), np.result_type(dtype, np.float64))
    np.add.at(dense, (rows, cols), values)
    A = sp.coo_matrix((values, (rows, cols)), shape=(n, n))
    if form != "coo":
        order = np.argsort(rows if form == "csr" else cols, kind="stable")
        ptr = np.r_[0, np.cumsum(np.bincount(rows if form == "csr" else cols))]
        A = getattr(sp, form + "_matrix")(
            (values[order], (cols if form == "csr" else rows)[order], ptr), shape=(n, n))
        assert A.nnz == len(values)
    B = np.random.default_rng(1).standard_normal((n, 3))
    X, info = solver(A, B, tol=1e-10, backend=backend, method=method)
    assert not info.any()
    assert (residuals(dense, B, X) <= 1.01e-10 * np.linalg.norm(B, axis=0)).all()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("dtype, value", [(np.int8, 100), (np.int32, 1500000000)])
def test_integer_duplicates_do_not_wrap(solver, dtype, value, backend, method):
    A = sp.coo_matrix((np.full(3, value, dtype), ([0, 0, 0], [0, 0, 0])), shape=(1, 1))
    X, info = solver(A, np.array([[3., 6.]]) * value, backend=backend, method=method)
    assert not info.any()
    np.testing.assert_allclose(X, [[1, 2]], rtol=1e-14)


# Operators ----------------------------------------------------------------------------

@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.parametrize("solver", SOLVERS)
def test_operator_in_double_precision(solver, blocks, backend, method):
    """info = 0 counts on the residual that the operator gives, not on its rounding."""
    dtypes = set()

    def apply(x):
        dtypes.add(x.dtype)
        return 3 * x.astype(np.result_type(x, np.float64))

    apply.accepts_blocks = blocks
    B = np.eye(2, dtype=np.float32)
    X, info = solver(apply, B, tol=1e-12, maxiter=1, backend=backend, method=method)
    met = residuals(3 * np.eye(2), B, X) <= 1e-12
    np.testing.assert_array_equal(info == 0, met)
    if solver is not si.fgmrez:
        assert dtypes == {np.dtype(np.float32)} and X.dtype == np.float32 and not met.any()


def test_operator_that_diverges_in_the_final_check(backend):
    # Both the action and the check of a huge iterate may fail with ValueError.
    A = np.diag([1., 1., -1.]).astype(np.float32)
    X, info = si.pcg(lambda x: A @ x, np.ones((3, 2), np.float32), backend=backend)
    assert (info < 0).all() and np.isfinite(X).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("start", [False, True])
@pytest.mark.parametrize("solver", [si.pcg, si.fgmres])
def test_operators_may_overwrite_their_input(solver, start, dtype, backend):
    d = np.array([2, 3, 4], dtype)

    def apply(x):
        x *= d
        return x

    def inverse(x):
        x /= d + 1
        return x

    B = np.array([[1, 2], [3, 1], [1, 4]], dtype)
    tol = 1e-5 if dtype == np.float32 else 1e-10
    for b in (B, B[:, 0]):
        for M in (None, inverse):
            for method in ("block", "pseudo"):
                exact = (b.T / d).T
                x, info = solver(apply, b, x0=exact if start else None, M=M, tol=tol, maxiter=50,
                                 backend=backend, method=method)
                assert not np.any(info)
                np.testing.assert_allclose(x, exact, rtol=10 * tol)


@pytest.mark.parametrize("M", [None, np.eye(2)])
@pytest.mark.parametrize("start", [False, True])
@pytest.mark.parametrize("solver", SOLVERS)
def test_missing_matrix(solver, start, M, backend, method):
    B = np.eye(2)
    for b in (B, B[:, 0]):
        with pytest.raises(TypeError, match="expected a matrix"):
            solver(None, b, x0=b if start else None, M=M, backend=backend, method=method)


# Scaling and starts -------------------------------------------------------------------

@pytest.mark.parametrize("e", [100, 300, 500, 600, 850, 872, 873, 900])
def test_entries_far_apart(e, backend):
    # At e=873 both A and X0 round-trip, but their scaled product rounds to zero.
    A = np.diag([2.**e, 2.**-200])
    X0 = np.array([[0., 0.], [2.**200, 2.**200]])
    for matrix in (A, sp.csr_matrix(A), sp.coo_matrix(A)):
        norms = []
        X, info = si.pcg(matrix, np.zeros((2, 2)), x0=X0, atol=1e-3, callback=norms.append,
                         backend=backend)
        assert not info.any() and (residuals(A, np.zeros((2, 2)), X) <= 1e-3).all()
        assert norms and norms[-1].shape == (2,)


@pytest.mark.parametrize("dtype, exponent", [(np.float32, 120), (np.float64, 1000)])
def test_scaled_product_of_a_start_underflows(backend, dtype, exponent):
    # Only the start is scaled. Half the smallest subnormal rounds to zero.
    A = np.diag([np.nextafter(dtype(0), dtype(1)), dtype(1)])
    X0 = np.array([[2.**exponent, 0.], [0., 0.]], dtype=dtype)
    B = np.zeros_like(X0)
    for matrix in (A, sp.csr_matrix(A), sp.coo_matrix(A)):
        X, info = si.pcg(matrix, B, x0=X0, maxiter=0, backend=backend)
        np.testing.assert_array_equal(X, X0)
        np.testing.assert_array_equal(info, [1, 0])
        X, info = si.pcg(matrix, B, x0=X0, maxiter=1, backend=backend)
        np.testing.assert_array_equal(X, B)
        np.testing.assert_array_equal(info, [0, 0])


@pytest.mark.parametrize("dtype, large, small", [(np.float32, 114, -149),
                                                (np.complex128, 1010, -1074)])
def test_pcg_step_with_subnormal_curvature(backend, dtype, large, small):
    # The large diagonal limits the common scaling. The quotient in CG can
    # overflow although the step cancelling the second component is finite.
    A = np.diag(np.array([2.**large, 2.**small], dtype=dtype))
    X0 = np.array([[0., 0.], [2.**large, 1.]], dtype=dtype)
    B = np.zeros_like(X0)
    for method in ("block", "pseudo"):
        X, info = si.pcg(A, B, x0=X0, maxiter=1, method=method, backend=backend)
        np.testing.assert_array_equal(X, B)
        np.testing.assert_array_equal(info, [0, 0])
    x, info = si.pcg(A, B[:, 0], x0=X0[:, 0], maxiter=1, backend=backend)
    np.testing.assert_array_equal(x, B[:, 0])
    assert info == 0


def test_start_is_returned_unchanged(backend):
    X0 = np.array([[2.**600] * 2, [2.**-600] * 2])
    X, info = si.pcg(np.eye(2), np.zeros((2, 2)), x0=X0, maxiter=0, atol=2.**601, backend=backend)
    assert not info.any()
    np.testing.assert_array_equal(X, X0)
    X, info = si.pcg(np.eye(2), np.zeros((2, 2)), x0=X0, maxiter=0, backend=backend)
    assert (info == 1).all()
    np.testing.assert_array_equal(X, X0)


@pytest.mark.parametrize("dtype, exponents", [(np.float32, (-60, -110, -115, -120)),
                                              (np.float64, (-900, -1000))])
@pytest.mark.parametrize("maxiter", [0, 1, 50])
def test_exact_start_of_a_tiny_operator(dtype, exponents, maxiter, backend):
    X0 = np.eye(2, dtype=dtype)
    for e in exponents:
        def apply(x):
            return x * np.ldexp(dtype(1), e)

        X, info = si.pcg(apply, apply(X0), x0=X0, maxiter=maxiter, backend=backend)
        assert info.tolist() == [0, 0]
        np.testing.assert_array_equal(X, X0)
        # Next to a column that still has to be solved.
        start = X0.copy()
        start[1, 1] = 1.5
        X, info = si.pcg(apply, apply(X0), x0=start, maxiter=maxiter, backend=backend)
        assert info[0] == 0 and (info[1] != 0 or maxiter)
        np.testing.assert_array_equal(X[:, 0], X0[:, 0])


# Arguments ----------------------------------------------------------------------------

@pytest.mark.parametrize("solver", [si.pcg, si.fgmres])
def test_callback_that_is_false(solver, backend, method):
    class Norms(list):
        __call__ = list.append

    A, B = fd3d(4, 4), np.random.default_rng(0).random((16, 3))
    norms = Norms()
    solver(A, B, callback=norms, backend=backend, method=method)
    assert len(norms) > 3


def test_pcg_calls_the_callback_once_per_iteration(backend):
    # Without rounding the block space is exhausted after two steps.
    A, B = np.diag([1., 2., 3., 4.]), np.random.default_rng(0).random((4, 2))
    for maxiter in range(1, 8):
        products, norms = [], []

        def apply(x):
            products.append(1)
            return A @ x

        apply.accepts_blocks = True
        X, info = si.pcg(apply, B, tol=0., maxiter=maxiter, callback=norms.append, backend=backend)
        assert len(norms) <= maxiter
        np.testing.assert_allclose(norms[-1], residuals(A, B, X), atol=1e-14)
    # A lone column that breaks down in step 2 reports both steps.
    norms = []
    x, info = si.pcg(np.diag([1., 2., -1.]), np.array([[1., 0.], [1., 0.], [.5, 0.]]),
                     callback=norms.append, backend=backend)
    assert info[0] < 0 and len(norms) == -info[0]


@pytest.mark.parametrize("solver", [si.pcg, si.fgmres])
@pytest.mark.parametrize("kind", [np.uint8, np.uint64, np.int32])
def test_block_size_of_any_integer_type(solver, kind, backend):
    A, B = fd3d(4, 4), np.random.default_rng(0).random((16, 5))
    X, info = solver(A, B, block_size=kind(2), backend=backend)
    Y, _ = solver(A, B, block_size=2, backend=backend)
    assert not info.any()
    np.testing.assert_array_equal(X, Y)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("dtype", [np.longdouble, np.clongdouble])
def test_start_in_extended_precision_as_a_list(solver, dtype):
    if solver is si.pcg and dtype == np.clongdouble:
        pytest.skip("complex start in a real solve")
    A, B = fd3d(3, 3), np.random.default_rng(0).random((9, 2))
    X0 = np.zeros((9, 2), dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # SciPy's norm of extended precision
        X, info = solver(A, B, x0=X0)
        Y, _ = solver(A, B, x0=[list(row) for row in X0])
    assert not info.any()
    np.testing.assert_array_equal(X, Y)


# Singular and nearly singular systems -------------------------------------------------

@pytest.mark.parametrize("dtype, exponent, tol", [(np.float32, -20, 1e-5), (np.float64, -49, 1e-9)])
@pytest.mark.parametrize("n", [2, 3])
def test_fgmres_keeps_a_large_accurate_correction(backend, dtype, exponent, tol, n):
    # The first solution starts with [1/d, -1/d]. Its size alone is a poor
    # estimate of the rounding error. For n=3 the small pivot precedes the last step.
    d = 2.**exponent
    A = np.array([[d, 0, 0], [1, 1, 0], [0, 4*d, 1]], dtype=dtype)[:n, :n].copy()
    B = np.eye(n, dtype=dtype)[:, :2]
    norms = []
    X, info = si.fgmres(A, B, tol=tol, maxiter=20, callback=norms.append, backend=backend)
    assert not info.any() and (residuals(A, B, X) <= tol).all()
    assert len(norms) <= n


def test_fgmres_keeps_a_large_solution_next_to_an_inconsistent_column(backend):
    A = np.array([[2.**-50, 0., 0.], [0., 0., 0.], [0., 1., 1.]])
    B = np.eye(3)[:, :2]
    X, info = si.fgmres(A, B, tol=1e-9, maxiter=20, backend=backend)
    assert info[0] == 0 and info[1] == 20
    assert residuals(A, B, X)[0] <= 1e-9


@pytest.mark.parametrize("seed, nullity, deflation", [(27725, 3, "step"), (28020, 2, "rank")])
def test_fgmres_near_null_directions_after_normalization(backend, seed, nullity, deflation):
    # A z can be tiny before normalization even when the triangular least-squares
    # system has no small pivot. Only the last column is inconsistent.
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.standard_normal((45, 45)))[0]
    U = Q[:, :-nullity]
    A = (U * np.geomspace(1., 40., U.shape[1])) @ U.T
    B = U @ rng.standard_normal((U.shape[1], 4))
    B[:, -1:] += 3 * Q[:, -nullity:] @ rng.standard_normal((nullity, 1))
    X, info = si.fgmres(A, B, tol=1e-9, maxiter=300, restart=10, deflation=deflation,
                        backend=backend)
    np.testing.assert_array_equal(info, [0, 0, 0, 300])
    assert (residuals(A, B, X)[:3] <= 1.01e-9 * np.linalg.norm(B[:, :3], axis=0)).all()


def neumann(m):
    return sp.diags([-1., np.r_[1., np.full(m - 2, 2.), 1.], -1.], [-1, 0, 1], shape=(m, m))


@pytest.mark.parametrize("deflation", ["step", "restart", "rank"])
@pytest.mark.parametrize("bad", [1, 2])
def test_inconsistent_columns_do_not_stop_fgmres(bad, deflation, backend):
    """The others converge as they do alone, with a null space of two dimensions."""
    A = sp.block_diag([neumann(20), neumann(25)]).tocsr()
    n = A.shape[0]
    null = np.zeros((n, 2))
    null[:20, 0], null[20:, 1] = 20 ** -.5, 25 ** -.5
    good = slice(0, 4 - bad)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        B = rng.standard_normal((n, 4))
        B -= null @ (null.T @ B)
        B[:, 4 - bad:] += 3 * null @ rng.standard_normal((2, bad))
        X, info = si.fgmres(A, B, tol=1e-9, restart=10, maxiter=1500, deflation=deflation,
                            backend=backend)
        assert not info[good].any() and info[4 - bad:].all()
        assert (residuals(A.toarray(), B, X)[good]
                <= 1.01e-9 * np.linalg.norm(B, axis=0)[good]).all()
