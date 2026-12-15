import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_matrix

import schurilu as si


@pytest.fixture(params=["python"] + (["cpp"] if si.backend.compiled_available() else []))
def implementation(request):
    with si.use_backend(request.param):
        yield request.param


def repeated(data, fmt):
    n = len(data)
    if fmt == "coo":
        return coo_matrix((data, ([0] * n, [0] * n)), shape=(1, 1))
    return csr_matrix((data, [0] * n, [0, n]), shape=(1, 1))


@pytest.mark.parametrize("values", [[.1, .2], [2.**25, 1., -2.**25, 1.]])
@pytest.mark.parametrize("fmt", ["csr", "coo"])
def test_operator_uses_working_precision(implementation, values, fmt):
    A = repeated(np.array(values, np.float32), fmt)
    b = A @ np.ones(1)
    for solver in (si.pcg, si.fgmres, si.fgmrez):
        x, info = solver(A, b, tol=1e-12, maxiter=1)
        assert info == 0
        np.testing.assert_allclose(A @ x, b, rtol=1e-12, atol=0)
    np.testing.assert_allclose(si.planczos(A, np.ones(1), m=1), b, rtol=1e-14)
    _, H, m, _ = si.arnoldi(A, 1, neig=1, dtype=np.float64)
    assert m == 1
    np.testing.assert_allclose(H[0, 0], b[0], rtol=1e-14)
    assert A.nnz == len(values)


@pytest.mark.parametrize("factor", [
    si.ilu0, si.iluk, si.ilut, si.ilutp, si.iluc, si.fsai0, si.GeMSLR, si.arms, si.superlu,
])
@pytest.mark.parametrize("fmt", ["coo", "csr"])
@pytest.mark.parametrize("values", [np.array([100, 100], np.int8), np.ones(2, bool)])
def test_duplicate_entries_promoted_before_sum(implementation, factor, fmt, values):
    A = repeated(values.copy(), fmt)
    b = A @ np.ones(1)
    x = factor(A).solve(b)
    np.testing.assert_allclose(x, [1.], rtol=1e-14)
    np.testing.assert_array_equal(A.data, values)


def test_duplicate_graph_edges(implementation):
    A = csr_matrix((np.full(4, 64, np.int8), [1] * 4, [0, 4, 4]), shape=(2, 2))
    assert len(si.connected_components(A)) == 1
    np.testing.assert_array_equal(si.unweighted_laplacian(A)[0].toarray(), [[1, -1], [-1, 1]])
    assert si.ddpq(A)[2] == 1
    assert A.nnz == 4


@pytest.mark.parametrize("A", [
    np.array([[1.5, .5], [0., 1.]]) * 1e308,
    np.diag(np.array([3e38 + 3e38j, 1], np.complex64)),
])
def test_ddpq_finite_row_weights(implementation, A):
    with np.errstate(over="raise", invalid="raise"):
        assert si.ddpq(A)[2] == 2


@pytest.mark.parametrize("exponent", [-170, 170])
def test_superlu_mixed_precision_rhs(exponent):
    scale = 2.**(100 if exponent > 0 else -100)
    A = np.array([[scale]], np.float32)
    M = si.superlu(A, droptol=0)
    b = np.array([[2.**exponent, scale, 0.]])
    for rhs in (b[:, 0], b, b * (1. + 1j)):
        with np.errstate(over="raise", invalid="raise"):
            x = M.solve(rhs)
        assert x.shape == rhs.shape
        assert x.dtype == (np.complex64 if np.iscomplexobj(rhs) else np.float32)
        np.testing.assert_array_equal(x, rhs / scale)


def test_edited_triangular_storage(implementation):
    M = si.ilu0([[2., 1.], [0., 2.]])
    M.U = M.U.tocsc()
    np.testing.assert_array_equal(M.solve([0., 2.]), [-.5, 1.])
    M.U = M.U.tocsr() * 1j
    np.testing.assert_array_equal(M.solve([0., 2.]), [-.5j, 1.])
    np.testing.assert_array_equal(M.to_linear_operator() @ np.array([0., 2.]), [-.5j, 1.])


def test_gemslr_operator_precision(implementation):
    for dtype in (np.float32, np.complex64):
        A = np.array([[1., .5], [.5, 1.]], dtype)
        for k in (0, 1):
            M = si.GeMSLR(A, p=[0, 1], lev_ptr=[0, 1, 2], rank_k=k)
            op = M.to_linear_operator()
            y = op @ np.array([0., 1.], dtype)
            assert y.dtype == op.dtype == M.dtype
            if k:
                np.testing.assert_allclose(A @ y, [0., 1.], atol=1e-14, rtol=0)


@pytest.mark.parametrize("factor", [si.ilu0, si.iluk, si.ilut, si.ilutp, si.iluc, si.arms])
@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_explicit_factor_precision(implementation, factor, fmt):
    values = np.array([2.**25, 1., -2.**25, 1.], np.float32)
    A = repeated(values.copy(), fmt)
    M = factor(A, dtype=np.float64)
    assert M.dtype == np.float64
    np.testing.assert_array_equal(M.solve([2.]), [1.])
    np.testing.assert_array_equal(A.data, values)


@pytest.mark.parametrize("solver", [si.pcg, si.fgmres, si.fgmrez])
@pytest.mark.parametrize("dtype, scale", [(np.float32, 1e38), (np.float64, 1e308)])
@pytest.mark.parametrize("sparse", [False, True])
def test_large_matrix_products(implementation, solver, dtype, scale, sparse):
    A = np.array([[1.5, 1.], [1., 1.5]], dtype=dtype) * dtype(scale)
    b = np.full(2, .875, dtype=dtype)
    history = []
    tol = 8 * np.finfo(dtype).eps
    x, info = solver(csr_matrix(A) if sparse else A, b, tol=tol, atol=0.,
                     maxiter=1, callback=history.append)
    assert info == 0 and len(history) == 1
    reference = A.astype(np.float64) @ x
    np.testing.assert_allclose(reference, b, rtol=tol, atol=0.)
    assert history[0] <= tol * np.linalg.norm(b)


@pytest.mark.parametrize("solver", [si.pcg, si.fgmres, si.fgmrez])
def test_large_matrix_initial_residual(implementation, solver):
    A = np.diag([1e308, 1.])
    x0 = [0., np.nextafter(0., 1.)]
    _, info = solver(A, np.zeros(2), x0=x0, maxiter=0, atol=0.)
    assert info > 0
