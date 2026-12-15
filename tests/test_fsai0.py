"""Lower-triangular FSAI(0) factors, solves and optional matrix repair."""

import warnings

import numpy as np
import pytest
from scipy import sparse

from schurilu import backend, fsai0
from schurilu.utils import fd3d


class TestFSAI0Structure:
    def test_pattern_is_lower_triangle_of_A_and_diag_last(self):
        # Classic FSAI: G is lower triangular with the pattern of tril(A).
        A = fd3d(4, 4, 1)
        pre = fsai0(A)
        L = pre.L

        assert sparse.isspmatrix_csr(L)
        assert L.shape == A.shape
        assert L.has_sorted_indices

        n = A.shape[0]
        for i in range(n):
            a_cols = A.indices[A.indptr[i]:A.indptr[i + 1]]
            a_lower = sorted(c for c in a_cols if c < i)

            l_cols = L.indices[L.indptr[i]:L.indptr[i + 1]]
            # Diagonal should be last entry, off-diagonals ascending
            assert l_cols[-1] == i
            assert list(l_cols[:-1]) == a_lower

    def test_dtype_respected(self):
        A = fd3d(3, 3, 1, dtype=np.float32)
        pre = fsai0(A)
        assert pre.L.dtype == np.float32


class TestFSAI0Properties:
    def test_exact_for_diagonal_matrix(self):
        rng = np.random.default_rng(0)
        d = 1.0 + rng.random(8)
        A = sparse.diags(d, format="csr")
        pre = fsai0(A)

        L = pre.L
        M = (L.T @ L).toarray()
        I_approx = A @ M
        np.testing.assert_allclose(I_approx.toarray() if sparse.issparse(I_approx) else I_approx, np.eye(A.shape[0]), rtol=0, atol=1e-12)

    def test_M_is_spd(self):
        A = fd3d(4, 4, 1)
        pre = fsai0(A)
        L = pre.L
        M = (L.T @ L).toarray()
        eigs = np.linalg.eigvalsh(M)
        assert np.all(eigs > 0)

    def test_apply_matches_linear_operator(self):
        A = fd3d(4, 4, 1)
        pre = fsai0(A)
        M = pre.to_linear_operator()
        rng = np.random.default_rng(123)
        b = rng.standard_normal(A.shape[0])
        y1 = pre.solve(b)
        y2 = M @ b
        np.testing.assert_allclose(y1, y2, rtol=0, atol=1e-14)

    def test_tiny_diagonal_is_guarded(self):
        # Diagonal matrix with extremely small positive entries
        n = 6
        d = np.full(n, 1e-300)
        A = sparse.diags(d, format="csr")
        pre = fsai0(A)
        # No inf or nan in L
        assert np.isfinite(pre.L.data).all()
        # M = L^T L should be SPD
        M = (pre.L.T @ pre.L).toarray()
        w = np.linalg.eigvalsh(M)
        assert np.all(w > 0)


def test_integer_spd_with_real_and_complex_rhs():
    pre = fsai0(sparse.csr_matrix([[2]]))
    np.testing.assert_allclose(pre.solve([1]), [.5], rtol=1e-15)
    np.testing.assert_allclose(pre.solve([1+2j]), [.5+1j], rtol=1e-15)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128, np.float32, np.complex64])
def test_fsai_scalar_pivot_at_local_scale(dtype):
    b = np.array([1e-8], dtype=dtype)
    pre = fsai0(sparse.csr_matrix(b.reshape(1, 1)))
    np.testing.assert_allclose(pre.solve(b), [1.], rtol=2*np.finfo(dtype).eps)


def test_fsai_hermitian_phase_change():
    A = sparse.csr_matrix([[2., 1.], [1., 3.]])
    b = np.array([1., 2.])
    phases = np.array([1j, 1.])
    rotated = sparse.diags(phases) @ A @ sparse.diags(phases.conj())
    expected = phases * fsai0(A).solve(b)
    np.testing.assert_allclose(fsai0(rotated).solve(phases * b), expected, rtol=1e-14)


def test_boolean_spd():
    pre = fsai0(sparse.csr_matrix(np.eye(2, dtype=bool)))
    np.testing.assert_array_equal(pre.solve([1, 2]), [1, 2])


@pytest.mark.parametrize("A", [fd3d(5, 4, 1), fd3d(3, 3, 3)])
def test_G_A_GH_has_unit_diagonal(A):
    G = fsai0(A).L
    np.testing.assert_allclose((G @ A @ G.conj().T).diagonal(), 1.0, rtol=1e-13)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_dense_pattern_gives_inverse_cholesky_factor(dtype):
    # With a full lower pattern FSAI is exact: G = L^{-1} for A = L L^H, so
    # G A G^H = I and M = G^H G = A^{-1}.
    rng = np.random.default_rng(3)
    n = 12
    X = rng.standard_normal((n, n))
    if np.dtype(dtype).kind == "c":
        X = X + 1j * rng.standard_normal((n, n))
    Ad = X @ X.conj().T + n * np.eye(n)
    G = fsai0(sparse.csr_matrix(Ad.astype(dtype))).L.toarray()
    Lc = np.linalg.cholesky(Ad)
    np.testing.assert_allclose(G, np.linalg.inv(Lc), rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(G @ Ad @ G.conj().T, np.eye(n), atol=1e-11)


def test_fsai_reduces_pcg_iterations_on_laplacian():
    from schurilu.krylov import pcg
    A = fd3d(32, 32, 1)
    b = np.ones(A.shape[0])
    counts = []
    for M in (None, fsai0(A).to_linear_operator()):
        n_it = [0]
        _, info = pcg(A, b, M=M, tol=1e-8, maxiter=2000,
                      callback=lambda r: n_it.__setitem__(0, n_it[0] + 1))
        assert info == 0
        counts.append(n_it[0])
    assert counts[1] < counts[0]


@pytest.mark.parametrize("repair", [False, True])
def test_fsai_rejects_rectangular_and_nonfinite(repair):
    with pytest.raises(ValueError, match="square"):
        fsai0(sparse.csr_matrix((3, 4)), repair=repair)
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="NaN or Inf"):
            fsai0(sparse.csr_matrix([[invalid]]), repair=repair)


def test_fsai_requires_explicit_repair():
    A = sparse.csr_matrix([[3, 2j], [0, 2]])
    with pytest.raises(np.linalg.LinAlgError, match="Hermitian"):
        fsai0(A)
    with pytest.raises(TypeError, match="repair"):
        fsai0(A, repair="False")
    with pytest.warns(RuntimeWarning, match="Hermitian"):
        G = fsai0(A, repair=True).L
    expected = fsai0((A + A.conj().T) / 2).L
    np.testing.assert_array_equal(G.toarray(), expected.toarray())


@pytest.mark.parametrize("n", [3, 80])
def test_fsai_rejects_indefinite_even_if_local_blocks_are_positive(n):
    # Every local 2-by-2 block has eigenvalues 0.2 and 1.8.
    A = sparse.diags([0.8, 1.0, 0.8], [-1, 0, 1], shape=(n, n), format="csr")
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(A)
    with pytest.warns(RuntimeWarning, match="shift"):
        pre = fsai0(A, repair=True)
    assert np.isfinite(pre.solve(np.ones(n))).all()


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64, np.complex128])
def test_fsai_shift_survives_ill_conditioned_indefinite_block(dtype):
    # Adding only an epsilon above -lambda_min to the leading 3-by-3
    # block can leave Cholesky with a nonpositive final pivot.
    A = sparse.csr_matrix([[65 - 1e-10, 6, 0, 1],
                           [6, 36, -48, 1],
                           [0, -48, 65, 1],
                           [1, 1, 1, 1]], dtype=dtype)
    original = A.toarray()
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(A)
    with pytest.warns(RuntimeWarning, match="shift") as caught:
        first = fsai0(A, repair=True)
    assert len(caught) == 1
    assert np.isfinite(first.solve(np.ones(4, dtype=dtype))).all()
    assert np.all(first.L.diagonal().real > 0)
    with pytest.warns(RuntimeWarning, match="shift"):
        second = fsai0(A, repair=True)
    np.testing.assert_array_equal(first.L.data, second.L.data)
    np.testing.assert_array_equal(A.toarray(), original)


def test_fsai_failed_shift_reports_row(monkeypatch):
    from schurilu.preconditioners import fsai

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("Internal potrf")

    monkeypatch.setattr(fsai, "cholesky", fail)
    with backend.use_backend("python"), pytest.warns(RuntimeWarning, match="shift"):
        with pytest.raises(np.linalg.LinAlgError, match="shift.*row 1") as exc:
            fsai0(fd3d(2), repair=True)
    assert "potrf" not in str(exc.value)


def test_fsai_rejects_scaled_singular_matrix():
    # Cholesky alone may round the singular last pivot to a positive value.
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(np.full((2, 2), 2.0))


def test_fsai_hermitian_check_uses_local_scale():
    with pytest.raises(np.linalg.LinAlgError, match="Hermitian"):
        fsai0(sparse.diags([1e30, 1 + 1j]))


def test_fsai0_nonsquare_rejected():
    with pytest.raises(ValueError, match="square"):
        fsai0(sparse.random(5, 7, density=0.5, random_state=0, format="csr"))


def test_fsai0_warns_on_nonsymmetric():
    A = (fd3d(8, 1, 1) + sparse.diags([0.3], [1], shape=(8, 8))).tocsr()
    with pytest.warns(RuntimeWarning, match="symmetric|Hermitian"):
        fsai0(A, repair=True)


def test_fsai0_warns_on_indefinite():
    A = sparse.diags([1.0, -2.0, 3.0, 1.0, 2.0]).tocsr() + sparse.diags([0.1, 0.1, 0.1, 0.1], 1) \
        + sparse.diags([0.1, 0.1, 0.1, 0.1], -1)
    with pytest.warns(RuntimeWarning, match="positive definite"):
        fsai0(A.tocsr(), repair=True)


def test_fsai0_spd_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fsai0(fd3d(10, 10, 1))


@pytest.mark.skipif(not backend.compiled_available(), reason="requires C++")
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_fsai_backends(dtype):
    rng = np.random.default_rng(2)
    A = fd3d(6, 5, 1).astype(dtype)
    v = rng.normal(size=A.shape[0]) + 1j * rng.normal(size=A.shape[0])
    if np.iscomplexobj(A):
        D = sparse.diags(np.exp(1j * v.real).astype(dtype))
        A = (D @ A @ D.conj().T + sparse.eye(len(v), dtype=dtype)).tocsr()
    with backend.use_backend("python"):
        P = fsai0(A)
    with backend.use_backend("cpp"):
        C = fsai0(A)
    np.testing.assert_array_equal(P.L.indptr, C.L.indptr)
    np.testing.assert_array_equal(P.L.indices, C.L.indices)
    tol = np.finfo(dtype).eps * 32
    np.testing.assert_allclose(P.L.data, C.L.data, rtol=tol, atol=tol)
    np.testing.assert_allclose(P(v), C(v), rtol=tol, atol=tol)


@pytest.mark.skipif(not backend.compiled_available(), reason="requires C++")
def test_nonpositive_local_pivot():
    from schurilu.preconditioners.fsai import _factor

    with backend.use_backend("cpp"), pytest.raises(np.linalg.LinAlgError, match="row 1"):
        _factor(sparse.csr_matrix([[1., 2.], [2., 1.]]))


def test_prescribed_pattern_after_cancellation():
    A = sparse.csr_matrix([[4., 2., 1.], [2., 2., 1.], [1., 1., 3.]])
    L = fsai0(A).L
    np.testing.assert_array_equal(L.indptr, [0, 1, 3, 6])
    np.testing.assert_array_equal(L.indices, [0, 0, 1, 0, 1, 2])
    np.testing.assert_allclose(L[2, 0], 0., atol=1e-15)
