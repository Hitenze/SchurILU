"""Tests for ILUTP (ILUT with column pivoting).

Fast unit and corner-case tests.  Comparisons with ITSOL 2 and Octave live on
the separate verification branch (``verification/tests/test_ilutp_reference.py``).
"""

import warnings

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from schurilu import backend, fgmres
from schurilu.preconditioners.ilutp import ILUTPResult, ilutp

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def python_kernel():
    with backend.use_backend("python"):
        yield


def test_ilutp_backend_policy():
    A = sp.eye(3, format="csr")
    with backend.use_backend("auto"):
        np.testing.assert_array_equal(ilutp(A).solve(np.ones(3)), np.ones(3))
    if backend.compiled_available():
        with backend.use_backend("cpp"), pytest.raises(NotImplementedError, match="ILUTP"):
            ilutp(A)


def lap2d(m):
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    I = sp.eye(m)
    return (sp.kron(T, I) + sp.kron(I, T)).tocsr()


def convdiff(m, peclet=50.0):
    h = 1.0 / (m + 1)
    T = sp.diags([-1 - peclet * h / 2, 2.0, -1 + peclet * h / 2], [-1, 0, 1], shape=(m, m))
    I = sp.eye(m)
    return (sp.kron(T, I) + sp.kron(I, T)).tocsr()


def saddle(m):
    K = lap2d(m)
    n = K.shape[0]
    B = sp.diags([1.0, -1.0], [0, 1], shape=(n // 2, n))
    return sp.bmat([[K, B.T], [B, None]]).tocsr()


def random_sparse(n, density, seed, shift=0.0, dtype=float):
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density=density, random_state=rng, format="csr",
                  data_rvs=lambda k: rng.standard_normal(k))
    if np.dtype(dtype).kind == "c":
        B = sp.random(n, n, density=density, random_state=rng, format="csr",
                      data_rvs=lambda k: rng.standard_normal(k))
        A = A + 1j * B
    return (A + shift * sp.eye(n)).tocsr()


def product(res):
    L, U = res.to_complete()
    return (L @ U).toarray()


def assert_valid(res, n):
    assert isinstance(res, ILUTPResult)
    assert res.L.shape == (n, n) and res.U.shape == (n, n)
    assert np.array_equal(np.sort(res.perm), np.arange(n))
    assert np.array_equal(res.iperm[res.perm], np.arange(n))
    Lc = res.L.tocoo()
    Uc = res.U.tocoo()
    assert np.all(Lc.row > Lc.col)
    assert np.all(Uc.row < Uc.col)
    assert res.D.shape == (n,)
    assert np.all(np.isfinite(res.D))
    assert res.L.has_sorted_indices and res.U.has_sorted_indices


def dense_lu_colpiv(M):
    """Column-pivoting LU of M via LAPACK partial pivoting on M.T."""
    P, L, U = sla.lu(M.T)
    perm = np.argmax(P, axis=0)
    d = np.diag(U)
    return perm, (U.T / d), (L * d).T


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("n", [1, 2, 7, 25])
def test_complete_factorization_is_partial_pivoting_lu(seed, n):
    rng = np.random.default_rng(1000 * n + seed)
    M = rng.standard_normal((n, n))
    M[rng.random((n, n)) < 0.4] = 0.0
    M += np.eye(n) * 1e-3
    if abs(np.linalg.det(M)) < 1e-12:
        pytest.skip("singular sample")
    res = ilutp(sp.csr_matrix(M), droptol=0.0, lfil=n, permtol=1.0)
    perm, Ld, Ud = dense_lu_colpiv(M)
    np.testing.assert_array_equal(res.perm, perm)
    L, U = res.to_complete()
    np.testing.assert_allclose(L.toarray(), Ld, atol=1e-12)
    np.testing.assert_allclose(U.toarray(), Ud, atol=1e-12 * abs(M).max())


def test_complex_complete_factorization():
    M = random_sparse(30, 0.3, 3, shift=0.1, dtype=complex).toarray()
    res = ilutp(sp.csr_matrix(M), droptol=0.0, lfil=30, permtol=1.0)
    assert res.dtype == np.complex128
    # LAPACK picks complex pivots by |re|+|im|; ILUTP uses the modulus, so
    # check the partial-pivoting property directly: each pivot has the
    # largest modulus in its row of U.
    U = res.to_complete()[1].toarray()
    for i in range(30):
        assert abs(U[i, i]) >= np.abs(U[i, i:]).max() * (1 - 1e-12)
    np.testing.assert_allclose(product(res), M[:, res.perm], atol=1e-12)
    b = np.arange(30) + 1j
    np.testing.assert_allclose(M @ res.solve(b), b, atol=1e-10)


def test_solve_is_exact_for_complete_factorization():
    A = saddle(5)
    n = A.shape[0]
    res = ilutp(A, droptol=0.0, lfil=n, permtol=0.5)
    b = np.linspace(1, 2, n)
    np.testing.assert_allclose(A @ res.solve(b), b, atol=1e-10)
    np.testing.assert_allclose(A @ res(b.reshape(-1, 1)), b, atol=1e-10)
    op = res.to_linear_operator()
    np.testing.assert_allclose(op.matvec(b), res.solve(b))


# ---------------------------------------------------------------------------
# rules of the algorithm
# ---------------------------------------------------------------------------

def test_pivot_rule_threshold():
    # row 0: diag 1, off-diagonal 3. Swap iff 3 * permtol > 1.
    A = sp.csr_matrix(np.array([[1.0, 3.0], [2.0, 5.0]]))
    assert ilutp(A, droptol=0, permtol=0.3).npivots == 0
    assert ilutp(A, droptol=0, permtol=0.34).npivots == 1
    assert ilutp(A, droptol=0, permtol=0.34).perm.tolist() == [1, 0]
    assert ilutp(A, droptol=0, permtol=0.0).npivots == 0


def test_pivot_never_on_equal_modulus():
    A = sp.csr_matrix(np.array([[2.0, -2.0], [1.0, 3.0]]))
    assert ilutp(A, droptol=0, permtol=1.0).npivots == 0
    assert ilutp(A, droptol=0, permtol=5.0).npivots == 0


def test_pivot_ties_choose_smaller_column():
    A = sp.csr_matrix(np.array([[0.0, 4.0, -4.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]))
    res = ilutp(A, droptol=0, permtol=1.0)
    assert res.perm[0] == 1


def test_mband_limits_pivot_candidates():
    A = sp.csr_matrix(np.array([[1e-3, 0.0, 5.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]))
    assert ilutp(A, droptol=0, permtol=1.0, mband=0).npivots == 0
    assert ilutp(A, droptol=0, permtol=1.0, mband=1).npivots == 0   # only the diagonal itself
    assert ilutp(A, droptol=0, permtol=1.0, mband=2).npivots == 0   # column 2 is outside
    assert ilutp(A, droptol=0, permtol=1.0, mband=3).npivots == 1
    assert ilutp(A, droptol=0, permtol=1.0).npivots == 1


def test_permtol_zero_equals_no_pivot_runs():
    A = convdiff(8)
    r0 = ilutp(A, droptol=1e-2, lfil=5, permtol=0.0)
    r1 = ilutp(A, droptol=1e-2, lfil=5, permtol=1.0, mband=0)
    assert r0.npivots == 0
    np.testing.assert_array_equal(r0.perm, np.arange(A.shape[0]))
    for X, Y in ((r0.L, r1.L), (r0.U, r1.U)):
        np.testing.assert_array_equal(X.indices, Y.indices)
        np.testing.assert_array_equal(X.data, Y.data)


def test_lfil_caps_each_row():
    A = random_sparse(80, 0.2, 5, shift=3.0)
    for lL, lU in [(0, 0), (1, 3), (4, 2), (7, 7)]:
        res = ilutp(A, droptol=0.0, lfil=(lL, lU), permtol=0.5)
        assert np.diff(res.L.indptr).max(initial=0) <= lL
        assert np.diff(res.U.indptr).max(initial=0) <= lU
        assert_valid(res, 80)


def test_lfil_zero_gives_diagonal_factor():
    A = convdiff(6)
    res = ilutp(A, droptol=0.0, lfil=0, permtol=1.0)
    assert res.L.nnz == 0 and res.U.nnz == 0 and res.npivots == 0
    np.testing.assert_allclose(1.0 / res.D, A.diagonal())


def test_larger_droptol_gives_fewer_entries():
    A = convdiff(12)
    nnz = [ilutp(A, droptol=t, lfil=50, permtol=0.1).nnz for t in (0.0, 1e-4, 1e-2, 1e-1, 1.0)]
    assert all(a >= b for a, b in zip(nnz, nnz[1:]))
    assert nnz[0] > nnz[-1]


def test_drop_rules_l_absolute_u_relative_to_row_mean():
    # row 1 = [-a, 4, 1]; pivot of row 0 is 1 so l_10 = -a.
    for a, kept in ((0.05, True), (0.01, False)):
        A = sp.csr_matrix(np.array([[1.0, 1.0, 0.0], [-a, 4.0, 1.0], [0.0, 1.0, 4.0]]))
        res = ilutp(A, droptol=(0.02, 0.0), permtol=0.0)
        assert (res.L[1].nnz == 1) == kept
    # row 0 = [10, 0.4, 0.1, ...]: mean modulus 3.5, tol_U = 0.1 keeps |u| > 0.35
    A = sp.csr_matrix(np.array([[10.0, 0.4, 0.1], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    res = ilutp(A, droptol=(0.0, 0.1), permtol=0.0)
    assert res.U[0].indices.tolist() == [1]


def test_lfil_keeps_largest_with_ties_to_smaller_column():
    A = sp.csr_matrix(np.array([[10.0, 1.0, -3.0, 3.0, 2.0],
                                [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1.0]]))
    res = ilutp(A, droptol=0.0, lfil=2, permtol=0.0)
    assert res.U[0].indices.tolist() == [2, 3]
    res = ilutp(A, droptol=0.0, lfil=1, permtol=0.0)
    assert res.U[0].indices.tolist() == [2]


def test_factor_of_permuted_matrix_residual_small():
    A = convdiff(15, peclet=500.0)
    res = ilutp(A, droptol=1e-4, lfil=40, permtol=0.5)
    L, U = res.to_complete()
    err = sp.linalg.norm(A[:, res.perm] - L @ U) / sp.linalg.norm(A)
    assert err < 1e-3


def test_deterministic():
    A = random_sparse(100, 0.05, 11, shift=0.2)
    r1 = ilutp(A, droptol=1e-3, lfil=8, permtol=0.5)
    r2 = ilutp(A.copy(), droptol=1e-3, lfil=8, permtol=0.5)
    np.testing.assert_array_equal(r1.perm, r2.perm)
    np.testing.assert_array_equal(r1.L.data, r2.L.data)
    np.testing.assert_array_equal(r1.U.data, r2.U.data)


def test_input_not_modified_and_accepts_formats():
    A = convdiff(5).tocoo()
    A_copy = A.copy()
    r1 = ilutp(A, droptol=1e-3)
    r2 = ilutp(A.toarray(), droptol=1e-3)
    r3 = ilutp(A.tocsc(), droptol=1e-3)
    assert (A != A_copy).nnz == 0
    for r in (r2, r3):
        np.testing.assert_array_equal(r.U.data, r1.U.data)


# ---------------------------------------------------------------------------
# corner cases
# ---------------------------------------------------------------------------

def test_empty_matrix():
    res = ilutp(sp.csr_matrix((0, 0)))
    assert res.n == 0 and res.nnz == 0 and res.perm.size == 0
    assert res.solve(np.zeros(0)).shape == (0,)
    L, U = res.to_complete()
    assert L.shape == (0, 0) and U.shape == (0, 0)


def test_one_by_one():
    res = ilutp(sp.csr_matrix([[4.0]]))
    np.testing.assert_allclose(res.D, [0.25])
    np.testing.assert_allclose(res.solve([2.0]), [0.5])


@pytest.mark.parametrize("A", [sp.csr_matrix((1, 1)), sp.csr_matrix(([0.0], ([0], [0])), shape=(1, 1))],
                         ids=["no_entry", "explicit_zero"])
def test_one_by_one_zero(A):
    res = ilutp(A)
    assert res.nzero_pivots == 1
    assert np.all(np.isfinite(res.D))
    assert np.all(np.isfinite(res.solve([1.0])))


def test_zero_diagonal_needs_pivoting():
    A = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    res = ilutp(A, droptol=0.0, permtol=0.1)
    assert res.npivots == 1 and res.nzero_pivots == 0
    np.testing.assert_allclose(A @ res.solve([1.0, 2.0]), [1.0, 2.0])
    # without pivoting the zero pivot is replaced instead
    res0 = ilutp(A, droptol=0.0, permtol=0.0)
    assert res0.nzero_pivots >= 1 and res0.npivots == 0


def test_antidiagonal_is_solved_exactly():
    n = 9
    A = sp.csr_matrix(np.fliplr(np.diag(np.arange(1.0, n + 1))))
    res = ilutp(A, droptol=1e-2, lfil=3, permtol=0.1)
    assert res.nzero_pivots == 0
    b = np.arange(n, dtype=float)
    np.testing.assert_allclose(A @ res.solve(b), b, atol=1e-13)


def test_missing_and_explicit_zero_diagonal():
    A = lap2d(4).tolil()
    A[3, 3] = 0.0
    A = A.tocsr()
    A.eliminate_zeros()
    res_missing = ilutp(A, droptol=0.0, lfil=16, permtol=0.1)
    A2 = A.tolil()
    A2[3, 3] = 0.0
    A2 = A2.tocsr()
    assert_valid(res_missing, 16)
    np.testing.assert_allclose(product(res_missing), A.toarray()[:, res_missing.perm], atol=1e-12)


def test_explicit_zeros_count_in_row_mean():
    # ITSOL divides the row sum by the number of stored entries
    rows = [0, 0, 0, 0, 1, 2, 3]
    cols = [0, 1, 2, 3, 1, 2, 3]
    vals = [4.0, 0.3, 0.0, 0.0, 1.0, 1.0, 1.0]
    A = sp.csr_matrix((vals, (rows, cols)), shape=(4, 4))
    assert A.nnz == 7
    # row 0: mean = 4.3/4 = 1.075, tol_U=0.25 -> threshold 0.26875 keeps 0.3
    res = ilutp(A, droptol=(0.0, 0.25), permtol=0.0)
    assert res.U[0].indices.tolist() == [1]
    A.eliminate_zeros()  # mean = 4.3/2 -> threshold 0.5375 drops 0.3
    res = ilutp(A, droptol=(0.0, 0.25), permtol=0.0)
    assert res.U[0].nnz == 0


def test_empty_row_and_column():
    A = lap2d(5).tolil()
    A[7, :] = 0.0
    A[:, 12] = 0.0
    A = A.tocsr()
    A.eliminate_zeros()
    for permtol in (0.0, 0.5, 1.0):
        res = ilutp(A, droptol=1e-3, lfil=10, permtol=permtol)
        assert_valid(res, 25)
        assert res.nzero_pivots >= 1
        assert np.all(np.isfinite(res.solve(np.ones(25))))


def test_structurally_singular():
    # two identical rows -> exact LU hits a zero pivot that must be replaced
    M = np.array([[1.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 1.0, 3.0]])
    res = ilutp(sp.csr_matrix(M), droptol=0.0, permtol=1.0)
    assert res.nzero_pivots == 1
    assert np.all(np.isfinite(res.D))


def test_lower_and_upper_triangular():
    T = sp.tril(random_sparse(40, 0.1, 2, shift=2.0)).tocsr()
    res = ilutp(T, droptol=0.0, lfil=40, permtol=0.1)
    np.testing.assert_allclose(product(res), T.toarray()[:, res.perm], atol=1e-12)
    res = ilutp(T.T.tocsr(), droptol=0.0, lfil=40, permtol=0.1)
    np.testing.assert_allclose(product(res), T.T.toarray()[:, res.perm], atol=1e-12)


def test_very_small_droptol_and_lfil():
    A = convdiff(10)
    tiny = ilutp(A, droptol=1e-300, lfil=1, permtol=0.5)
    assert_valid(tiny, 100)
    assert np.diff(tiny.U.indptr).max() <= 1 and np.diff(tiny.L.indptr).max() <= 1
    huge = ilutp(A, droptol=1e300, lfil=100, permtol=0.5)
    assert huge.L.nnz == 0 and huge.U.nnz == 0


def test_identity_and_diagonal():
    D = sp.diags(np.array([3.0, -2.0, 1e-8, 5.0])).tocsr()
    res = ilutp(D)
    np.testing.assert_allclose(res.D, 1.0 / D.diagonal())
    assert res.npivots == 0


def test_float32_and_integer_input():
    A = convdiff(6)
    r32 = ilutp(A.astype(np.float32), droptol=1e-3)
    assert r32.dtype == np.float32 and r32.D.dtype == np.float32
    Ai = sp.csr_matrix(np.array([[2, 1], [1, 3]]))
    assert ilutp(Ai).dtype == np.float64
    rc = ilutp(A, dtype=np.complex128)
    assert rc.dtype == np.complex128


def test_breakdown_warns():
    # tiny pivots, no pivoting, no dropping: growth overflows
    n = 60
    A = sp.diags([np.full(n, 1e-200), np.full(n - 1, 1e200), np.full(n - 1, 1e200)], [0, 1, -1]).tocsr()
    with pytest.warns(RuntimeWarning, match="Inf or NaN"):
        ilutp(A, droptol=0.0, lfil=n, permtol=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ilutp(A, droptol=0.0, lfil=n, permtol=1.0)  # pivoting avoids it


# ---------------------------------------------------------------------------
# parameter checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw, exc", [
    (dict(droptol=-1e-3), ValueError),
    (dict(droptol=np.nan), ValueError),
    (dict(droptol=np.inf), ValueError),
    (dict(droptol="1e-3"), TypeError),
    (dict(droptol=1e-3j), TypeError),
    (dict(droptol=(1e-3,)), ValueError),
    (dict(droptol=(1e-3, 1e-3, 1e-3)), ValueError),
    (dict(lfil=-1), ValueError),
    (dict(lfil=2.5), TypeError),
    (dict(lfil=True), TypeError),
    (dict(lfil=(3, -1)), ValueError),
    (dict(permtol=-0.1), ValueError),
    (dict(permtol=np.nan), ValueError),
    (dict(permtol=None), TypeError),
    (dict(mband=-1), ValueError),
    (dict(mband=1.5), TypeError),
    (dict(dtype=object), TypeError),
])
def test_bad_parameters(kw, exc):
    with pytest.raises(exc):
        ilutp(lap2d(3), **kw)


def test_numpy_scalar_parameters_accepted():
    res = ilutp(lap2d(3), droptol=np.float32(1e-3), lfil=np.int64(4), permtol=np.float64(0.5), mband=np.int32(3))
    assert_valid(res, 9)


def test_bad_matrices():
    with pytest.raises(ValueError):
        ilutp(sp.csr_matrix((3, 4)))
    A = lap2d(3).tolil()
    A[0, 0] = np.nan
    with pytest.raises(ValueError):
        ilutp(A.tocsr())
    A[0, 0] = np.inf
    with pytest.raises(ValueError):
        ilutp(A.tocsr())
    with pytest.raises(ValueError):
        ilutp(lap2d(3) * 1j, dtype=np.float64)


def test_solve_rejects_wrong_shape():
    res = ilutp(lap2d(3))
    for b in (np.ones(8), np.ones(10), np.ones((9, 2)), np.ones((3, 3))):
        with pytest.raises(ValueError):
            res.solve(b)


# ---------------------------------------------------------------------------
# as a preconditioner
# ---------------------------------------------------------------------------

def _run_fgmres(A, M, b):
    """Run FGMRES and return (x, info, number of iterations)."""
    count = [0]

    def cb(_res):
        count[0] += 1

    x, info = fgmres(A, b, M=M, tol=1e-8, maxiter=300, restart=50, callback=cb)
    return x, info, count[0]


def saddle_constraints_first(m):
    K = lap2d(m)
    n = K.shape[0]
    B = sp.diags([1.0, -1.0], [0, 1], shape=(n // 2, n))
    return sp.bmat([[None, B], [B.T, K]]).tocsr()


def test_gmres_on_zero_diagonal_saddle_point():
    A = saddle_constraints_first(10)
    n = A.shape[0]
    b = A @ np.ones(n)
    res = ilutp(A, droptol=1e-3, lfil=20, permtol=0.5)
    assert res.npivots > 0 and res.nzero_pivots == 0
    x, info, its = _run_fgmres(A, res, b)
    assert info == 0
    assert np.linalg.norm(b - A @ x) <= 1e-6 * np.linalg.norm(b)
    # without a preconditioner FGMRES(50) does not converge in 300 steps
    _, info0, _ = _run_fgmres(A, None, b)
    assert info0 != 0
    assert its <= 60


def test_gmres_convdiff():
    A = convdiff(20, peclet=200.0)
    b = A @ np.ones(A.shape[0])
    res = ilutp(A, droptol=1e-2, lfil=10, permtol=0.1)
    x, info, its = _run_fgmres(A, res, b)
    assert info == 0
    assert np.linalg.norm(b - A @ x) <= 1e-6 * np.linalg.norm(b)
    _, _, its0 = _run_fgmres(A, None, b)
    assert its <= 15 < its0


def test_cpp_environment_without_extension_still_requests_cpp(monkeypatch):
    monkeypatch.setattr(backend, "_core", None)
    monkeypatch.setenv("SCHURILU_BACKEND", "cpp")
    monkeypatch.setattr(backend, "_mode", backend._initial())
    with pytest.raises(NotImplementedError, match="ILUTP"):
        ilutp(sp.eye(3))
    with backend.use_backend("auto"):
        np.testing.assert_allclose(ilutp(sp.eye(3)).solve(np.ones(3)), np.ones(3))
