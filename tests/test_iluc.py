"""Tests for the Crout ILU (ILUC)."""

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import csr_matrix, diags, eye, kron, random as sprandom

from schurilu import ILUResult, backend, fgmres, iluc
from tests.conftest import fd3d, tridiag

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


def _crout(A, tol, drop="matlab"):
    """Dense Crout ILU with Octave's or ITSOL 2's drop rules."""
    A = np.array(A)
    n = A.shape[0]
    rn = np.linalg.norm(A, axis=1)
    cn = np.linalg.norm(A, axis=0)
    L = np.eye(n, dtype=A.dtype)
    U = np.zeros_like(A)
    for k in range(n):
        z = A[k, k:] - L[k, :k] @ U[:k, k:]
        w = A[k + 1:, k] - L[k + 1:, :k] @ U[:k, k]
        upper = np.hypot(z[1:].real, z[1:].imag)
        lower = np.hypot(w.real, w.imag)
        if drop == "itsol":
            t = 0.9 * (abs(z[0]) * tol)
            z[1:][upper <= t] = 0
            w[lower <= t] = 0
        else:
            z[1:][upper < tol * rn[k]] = 0
            w[lower < tol * cn[k]] = 0
        U[k, k:] = z
        L[k + 1:, k] = w / z[0]
    return L, U


def _full(r):
    n = r.n
    return r.L.toarray() + np.eye(n), r.U.toarray() + np.diag(1 / r.D)


def _rand(n, seed, complex_=False):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=0.1, random_state=rng).toarray()
    if complex_:
        A = A + 1j * sparse.random(n, n, density=0.1, random_state=rng).toarray()
    A += np.diag(3 + rng.random(n))
    return A * 10 ** rng.uniform(-1, 1, (n, 1)) * 10 ** rng.uniform(-1, 1, (1, n))


@pytest.fixture(params=BACKENDS)
def be(request):
    with backend.use_backend(request.param):
        yield request.param


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("tol", [1e-3, 1e-2, 1e-1])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("drop", ["matlab", "itsol"])
def test_matches_dense_reference(be, seed, tol, complex_, drop):
    A = _rand(30, seed, complex_)
    L, U = _full(iluc(sparse.csr_matrix(A), droptol=tol, lfil=None, drop=drop))
    Lr, Ur = _crout(A, tol, drop)
    np.testing.assert_array_equal(L != 0, Lr != 0)
    np.testing.assert_array_equal(U != 0, Ur != 0)
    np.testing.assert_allclose(L, Lr, atol=1e-12)
    np.testing.assert_allclose(U, Ur, atol=1e-12 * np.hypot(Ur.real, Ur.imag).max())


@pytest.mark.parametrize("drop", ["matlab", "itsol"])
def test_no_dropping_gives_lu(be, drop):
    A = fd3d(6, 5, 2)
    L, U = _full(iluc(A, droptol=0.0, lfil=None, drop=drop))
    np.testing.assert_allclose(L @ U, A.toarray(), atol=1e-12)


def test_itsol_rule_is_relative_to_pivot(be):
    A = sparse.csr_matrix(np.array([[10.0, 0.95, 0.85], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    r = iluc(A, droptol=0.1, lfil=None, drop="itsol")
    assert list(r.U.indices) == [1]  # 0.85 <= 0.9 * 0.1 * 10 < 0.95


@pytest.mark.parametrize("lfil", [0, 1, 3])
def test_lfil_limits_rows_of_u_and_columns_of_l(be, lfil):
    A = fd3d(8, 8, 1)
    r = iluc(A, droptol=0.0, lfil=lfil, drop="matlab")
    assert np.diff(r.U.indptr).max(initial=0) <= lfil
    assert np.diff(r.L.tocsc().indptr).max(initial=0) <= lfil


def test_lfil_zero_is_diagonal(be):
    A = fd3d(5, 5, 1)
    r = iluc(A, droptol=0.0, lfil=0, drop="matlab")
    assert r.L.nnz == 0 and r.U.nnz == 0
    np.testing.assert_allclose(1 / r.D, A.diagonal())


def test_float32(be):
    A = fd3d(6, 6, 1).astype(np.float32)
    r = iluc(A, droptol=1e-2, lfil=None, drop="matlab")
    assert r.L.dtype == np.float32 and r.D.dtype == np.float32
    x = r.solve(np.ones(A.shape[0], dtype=np.float32))
    assert x.dtype == np.float32 and np.isfinite(x).all()


def test_zero_pivot_is_replaced(be):
    A = sparse.csr_matrix(np.array([[0.0, 1.0], [1.0, 1.0]]))
    r = iluc(A, droptol=0.0, lfil=None, drop="matlab")
    assert np.isfinite(r.D).all()


def test_preconditioner_reduces_iterations(be):
    A = fd3d(20, 20, 1)
    b = np.ones(A.shape[0])
    counts = []
    for M in (None, iluc(A, droptol=1e-2, lfil=None, drop="matlab")):
        res = []
        _, info = fgmres(A, b, M=M, tol=1e-8, maxiter=400, restart=400, callback=res.append)
        assert info == 0
        counts.append(len(res))
    assert counts[1] < counts[0] / 2


def test_errors():
    with pytest.raises(ValueError):
        iluc(sparse.csr_matrix(np.ones((2, 3))))
    with pytest.raises(ValueError):
        iluc(sparse.eye(3), droptol=-1)
    with pytest.raises(ValueError):
        iluc(sparse.eye(3), lfil=-1)
    with pytest.raises(ValueError):
        iluc(sparse.eye(3), drop="saad")


def dense_lu_nopivot(A):
    """Exact LU without pivoting: unit lower L, upper U."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    L, U = np.eye(n), A.copy()
    for k in range(n):
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    return L, U


def residual(A, r):
    Lc, Uc = r.to_complete()
    A = csr_matrix(A)
    return np.linalg.norm((A - Lc @ Uc).toarray()) / np.linalg.norm(A.toarray())


def convdiff(m, bx=40.0, by=-25.0):
    h = 1.0 / (m + 1)
    T = lambda b: diags([-1 - b * h / 2, 2, -1 + b * h / 2], [-1, 0, 1], shape=(m, m))
    I = eye(m)
    return (kron(I, T(bx)) + kron(T(by), I)).tocsr()


# =============================================================================
# Exactness and basic properties
# =============================================================================


class TestILUCExact:
    def test_hand_example(self):
        A = np.array([[4.0, -1, 0], [1, 5, 2], [2, 0, 6]])
        r = iluc(A, droptol=0.0, lfil=10)
        Lc, Uc = r.to_complete()
        L, U = dense_lu_nopivot(A)
        np.testing.assert_allclose(Lc.toarray(), L, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(Uc.toarray(), U, rtol=1e-14, atol=1e-15)

    @pytest.mark.parametrize("make", [
        lambda: fd3d(8, 8, 1),
        lambda: fd3d(4, 4, 4),
        lambda: convdiff(7),
        lambda: tridiag(4, -1, -2, 30),
    ])
    def test_no_dropping_is_exact_lu(self, make):
        A = make()
        r = iluc(A, droptol=0.0, lfil=A.shape[0])
        Lc, Uc = r.to_complete()
        L, U = dense_lu_nopivot(A.toarray())
        np.testing.assert_allclose(Lc.toarray(), L, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(Uc.toarray(), U, rtol=1e-12, atol=1e-12)

    def test_random_dense_exact(self):
        rng = np.random.default_rng(0)
        A = rng.standard_normal((25, 25)) + 10 * np.eye(25)
        r = iluc(A, droptol=0.0, lfil=100)
        x = r.solve(np.ones(25))
        np.testing.assert_allclose(A @ x, np.ones(25), rtol=1e-12, atol=1e-12)

    def test_structure(self):
        r = iluc(fd3d(6, 6, 1), droptol=1e-2, lfil=4)
        assert isinstance(r, ILUResult)
        assert r.L.shape == r.U.shape == (36, 36)
        assert r.D.shape == (36,)
        assert (r.L.tocoo().row > r.L.tocoo().col).all()
        assert (r.U.tocoo().row < r.U.tocoo().col).all()

    @pytest.mark.parametrize("lfil", [0, 1, 3])
    def test_lfil_bound(self, lfil):
        A = fd3d(5, 5, 5)
        r = iluc(A, droptol=0.0, lfil=lfil)
        assert np.diff(r.U.indptr).max(initial=0) <= lfil
        assert np.diff(r.L.tocsc().indptr).max(initial=0) <= lfil

    def test_lfil_zero_is_diagonal(self):
        A = fd3d(5, 5, 1)
        r = iluc(A, droptol=0.0, lfil=0)
        assert r.L.nnz == 0 and r.U.nnz == 0
        np.testing.assert_allclose(r.D, 1.0 / A.diagonal())

    def test_larger_droptol_gives_fewer_entries(self):
        A = convdiff(12)
        nnz = [iluc(A, droptol=t, lfil=1000).nnz for t in (0.0, 1e-3, 1e-1)]
        assert nnz[0] >= nnz[1] >= nnz[2]

    @pytest.mark.parametrize("drop", [0, 1, 2, 3, 4])
    def test_all_drop_rules_precondition(self, drop):
        A = convdiff(15)
        b = A @ np.ones(A.shape[0])
        r = iluc(A, droptol=1e-2, lfil=10, drop=drop)
        hist = []
        x, info = fgmres(A, b, M=r, tol=1e-8, maxiter=200, restart=50, callback=hist.append)
        assert info == 0
        assert len(hist) < 20
        assert residual(A, r) < 0.1

    def test_ties_keep_smaller_index(self):
        # all off-diagonal entries have the same size: the smallest indices are kept
        A = np.ones((6, 6)) + 6 * np.eye(6)
        r = iluc(A, droptol=0.0, lfil=2)
        assert r.U.indices[r.U.indptr[0]:r.U.indptr[1]].tolist() == [1, 2]
        Lc = r.L.tocsc()
        assert Lc.indices[Lc.indptr[0]:Lc.indptr[1]].tolist() == [1, 2]

    def test_symmetrize_pattern(self):
        A = diags([2.0 * np.ones(10), -np.ones(9)], [0, 1]).tocsr()   # upper bidiagonal
        r0 = iluc(A, droptol=0.0, lfil=10)
        r1 = iluc(A, droptol=0.0, lfil=10, symmetrize_pattern=True)
        x0, x1 = r0.solve(np.ones(10)), r1.solve(np.ones(10))
        np.testing.assert_allclose(x0, x1)
        np.testing.assert_allclose(A @ x0, np.ones(10))

    def test_explicit_zeros_kept_in_input(self):
        A = fd3d(4, 4, 1).tolil()
        A[0, 15] = 1.0
        A = csr_matrix(A)
        A[0, 15] = 0.0  # retained in CSR, unlike assigning zero in LIL
        assert 0.0 in A.data
        r = iluc(A, droptol=0.0, lfil=100)
        np.testing.assert_allclose(A @ r.solve(np.ones(16)), np.ones(16), rtol=1e-12)


# =============================================================================
# Zero pivots and edge cases
# =============================================================================


class TestILUCEdgeCases:
    def test_empty(self):
        r = iluc(csr_matrix((0, 0)))
        assert r.n == 0 and r.D.shape == (0,)

    def test_one_by_one(self):
        r = iluc(np.array([[3.0]]))
        np.testing.assert_allclose(r.D, [1 / 3])
        np.testing.assert_allclose(r.solve([6.0]), [2.0])

    def test_zero_pivot_replaced(self):
        # a_00 = 0: pivot becomes (1e-4 + droptol) * mean |off-diagonal|
        A = np.array([[0.0, 2.0, 0.0], [4.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
        tol = 1e-2
        r = iluc(A, droptol=tol, lfil=10)
        assert np.isfinite(r.D).all()
        np.testing.assert_allclose(1.0 / r.D[0], (1e-4 + tol) * (2.0 + 4.0) / 2)

    def test_zero_pivot_isolated(self):
        # zero diagonal and no off-diagonal entries: pivot 1 (the C code gives NaN)
        A = csr_matrix(np.diag([0.0, 2.0]))
        r = iluc(A, droptol=1e-2, lfil=10)
        np.testing.assert_allclose(r.D, [1.0, 0.5])

    def test_missing_diagonal_entry(self):
        rng = np.random.default_rng(1)
        A = sprandom(40, 40, density=0.1, random_state=rng).tolil()
        for i in range(40):
            A[i, (i + 1) % 40] = 1.0
        A.setdiag(0.0)
        A = csr_matrix(A)
        A.eliminate_zeros()
        r = iluc(A, droptol=1e-3, lfil=20)
        assert np.isfinite(r.D).all()
        assert np.isfinite(r.L.data).all() and np.isfinite(r.U.data).all()

    def test_fully_dense_row(self):
        A = fd3d(6, 6, 1).tolil()
        A[3, :] = 1.0
        A[3, 3] = 50.0
        A = csr_matrix(A)
        r = iluc(A, droptol=0.0, lfil=100)
        np.testing.assert_allclose(A @ r.solve(np.ones(36)), np.ones(36), rtol=1e-10)

    def test_complex(self):
        A = (fd3d(5, 5, 1) + 1j * diags(np.linspace(0.1, 1, 25))).tocsr()
        r = iluc(A, droptol=0.0, lfil=100)
        assert np.iscomplexobj(r.D)
        b = np.arange(25) + 1j
        np.testing.assert_allclose(A @ r.solve(b), b, rtol=1e-10)

    def test_complex_estimators_run(self):
        A = (convdiff(6) + 0.5j * eye(36)).tocsr()
        for drop in range(5):
            r = iluc(A, droptol=1e-2, lfil=5, drop=drop)
            assert np.isfinite(r.D).all()

    def test_dtype(self):
        A = fd3d(5, 5, 1)
        assert iluc(A, dtype=np.float32).L.dtype == np.float32
        assert iluc(A.astype(np.int64)).L.dtype == np.float64
        assert iluc(A, dtype=np.complex128).D.dtype == np.complex128

    def test_deterministic(self):
        A = convdiff(10)
        a, b = iluc(A, lfil=4, drop=4), iluc(A, lfil=4, drop=4)
        assert (a.L != b.L).nnz == 0 and (a.U != b.U).nnz == 0
        np.testing.assert_array_equal(a.D, b.D)


# =============================================================================
# Parameter validation
# =============================================================================


class TestILUCValidation:
    @pytest.mark.parametrize("lfil", [-1, -10])
    def test_negative_lfil(self, lfil):
        with pytest.raises(ValueError):
            iluc(fd3d(3, 3, 1), lfil=lfil)

    @pytest.mark.parametrize("lfil", [2.5, "3", True, np.bool_(False)])
    def test_bad_lfil_type(self, lfil):
        with pytest.raises(TypeError):
            iluc(fd3d(3, 3, 1), lfil=lfil)

    @pytest.mark.parametrize("tol", [np.nan, np.inf, -1e-3])
    def test_bad_droptol(self, tol):
        with pytest.raises(ValueError):
            iluc(fd3d(3, 3, 1), droptol=tol)

    @pytest.mark.parametrize("tol", ["0.1", None, False])
    def test_bad_droptol_type(self, tol):
        with pytest.raises(TypeError):
            iluc(fd3d(3, 3, 1), droptol=tol)

    @pytest.mark.parametrize("drop", [-1, 5, 1.0, 1.5, "std", True, np.bool_(False)])
    def test_bad_drop(self, drop):
        with pytest.raises(ValueError):
            iluc(fd3d(3, 3, 1), drop=drop)

    def test_numpy_integer_params(self):
        r = iluc(fd3d(3, 3, 1), lfil=np.int64(3), droptol=np.float32(1e-2), drop=np.int32(1))
        assert r.n == 9

    def test_non_square(self):
        with pytest.raises(ValueError):
            iluc(csr_matrix(np.ones((3, 4))))

    def test_nan_in_matrix(self):
        A = fd3d(3, 3, 1).tolil()
        A[1, 2] = np.nan
        with pytest.raises(ValueError):
            iluc(csr_matrix(A))

    def test_complex_matrix_real_dtype(self):
        with pytest.raises(ValueError):
            iluc(fd3d(3, 3, 1) * 1j, dtype=np.float64)

    def test_wrong_rhs_length(self):
        r = iluc(fd3d(4, 4, 1))
        with pytest.raises(ValueError):
            r.solve(np.ones(15))


def test_default_fill_limit_and_unlimited(be):
    A = np.eye(102)
    A[0, 1:] = 1.0
    np.testing.assert_array_equal(iluc(A).U.indices, np.arange(1, 101))
    np.testing.assert_array_equal(iluc(A, lfil=None).U.indices, np.arange(1, 102))


@pytest.mark.parametrize("drop", [0, 1, 2, 3, 4, "itsol", "matlab"])
def test_fill_ties_prefer_smaller_index(be, drop):
    # Row 1 starts with column 3. Elimination adds an equally large entry
    # in column 2, so discovery order and index order give different answers.
    A = np.eye(4)
    A[1, 0] = A[0, 2] = A[1, 3] = 1.0
    upper = iluc(A, droptol=0.0, lfil=1, drop=drop).U
    lower = iluc(A.T, droptol=0.0, lfil=1, drop=drop).L
    np.testing.assert_array_equal(upper.getrow(1).indices, [2])
    np.testing.assert_array_equal(lower.getcol(1).nonzero()[0], [2])


def test_default_rule_alias_and_symmetric_pattern_count(be):
    A = np.array([[0.0, 2.0], [0.0, 1.0]])
    result = iluc(A)
    assert result.n_pivot_replaced == 1
    assert result.first_pivot_replaced == 0
    assert result.D[0] == 1 / ((1e-4 + 1e-2) * 2)
    for drop in (0, "itsol"):
        np.testing.assert_array_equal(iluc(A, drop=drop).D, result.D)
    # The explicit zero added to column 0 counts towards the pivot mean.
    sym = iluc(A, symmetrize_pattern=True)
    assert sym.D[0] == 2 * result.D[0]


def test_legacy_positional_dtype_and_pattern_flag(be):
    assert iluc(np.eye(2), 0.0, None, "matlab", np.float32).D.dtype == np.float32
    with pytest.raises(TypeError, match="symmetrize_pattern"):
        iluc(np.eye(2), symmetrize_pattern="false")


@pytest.mark.skipif("cpp" not in BACKENDS, reason="compiled kernels not built")
@pytest.mark.parametrize("drop", [0, 1, 2, 3, 4, "itsol", "matlab"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_iluc_bitwise_equivalence(drop, dtype):
    A = _rand(21, 13, complex_=np.issubdtype(dtype, np.complexfloating)).astype(dtype)
    A[0, 0] = 0
    b = np.arange(1, len(A) + 1, dtype=dtype)
    both = []
    for name in ("python", "cpp"):
        with backend.use_backend(name):
            r = iluc(A, droptol=0.03, lfil=3, drop=drop, symmetrize_pattern=True)
            assert r.dtype == r.D.dtype == dtype
            both.append((r.L.indptr, r.L.indices, r.L.data, r.D,
                         r.U.indptr, r.U.indices, r.U.data, r.solve(b)))
    for a, b in zip(*both):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()
