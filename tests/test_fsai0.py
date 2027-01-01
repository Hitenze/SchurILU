import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import linalg, sparse

from schurilu import backend, fsai0
from schurilu.utils import fd3d
from tests.conftest import assert_same


class TestFSAI0Structure:
    def test_pattern_is_lower_triangle_of_A_and_diag_last(self):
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
        n = 6
        d = np.full(n, 1e-300)
        A = sparse.diags(d, format="csr")
        pre = fsai0(A)
        assert np.isfinite(pre.L.data).all()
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
    rng = np.random.default_rng(3)
    n = 12
    X = rng.standard_normal((n, n))
    if np.dtype(dtype).kind == "c":
        X = X + 1j * rng.standard_normal((n, n))
    Ad = X @ X.conj().T + n * np.eye(n)
    G = fsai0(sparse.csr_matrix(Ad.astype(dtype))).L.toarray()
    Lc = np.linalg.cholesky(Ad)
    np.testing.assert_allclose(G, linalg.inv(Lc), rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(G @ Ad @ G.conj().T, np.eye(n), atol=1e-11)


def test_fsai_reduces_pcg_iterations_on_laplacian():
    from schurilu.krylov import pcg
    A = fd3d(32, 32, 1)
    b = np.ones(A.shape[0])
    counts = []
    for M in (None, fsai0(A).to_linear_operator()):
        history = []
        _, info = pcg(A, b, M=M, tol=1e-8, maxiter=2000, callback=history.append)
        assert info == 0
        counts.append(len(history))
    assert counts[1] < counts[0]


@pytest.mark.parametrize("repair", [False, True])
def test_fsai_rejects_rectangular_and_nonfinite(repair):
    with pytest.raises(ValueError, match="square"):
        fsai0(sparse.csr_matrix((3, 4)), repair=repair)
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="array must not contain infs or NaNs"):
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
    assert_same(G.toarray(), expected.toarray())


@pytest.mark.parametrize("n", [3, 80])
def test_fsai_rejects_indefinite_even_if_local_blocks_are_positive(n):
    A = sparse.diags([0.8, 1.0, 0.8], [-1, 0, 1], shape=(n, n), format="csr")
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(A)
    with pytest.warns(RuntimeWarning, match="shift"):
        pre = fsai0(A, repair=True)
    assert np.isfinite(pre.solve(np.ones(n))).all()


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.float64, np.complex128])
def test_fsai_shift_survives_ill_conditioned_indefinite_block(dtype):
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
    assert_same(first.L.data, second.L.data)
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


def test_banded_biharmonic_operator():
    n = 2000
    A = sparse.diags([1., -4., 6., -4., 1.], [-2, -1, 0, 1, 2], shape=(n, n), format="csr")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        G = fsai0(A).L
    np.testing.assert_allclose((G @ A @ G.T).diagonal(), np.ones(n), rtol=2e-14)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(A - 1.e-5 * sparse.eye(n))


def _shifted_power(power, factor):
    """L^power - factor * lambda_min I for the 2-D Laplacian L; indefinite only if factor > 1."""
    m = 40
    L = fd3d(m, m, 1)
    smallest = (8 * np.sin(np.pi / 2 / (m + 1))**2)**power
    A = L
    for _ in range(power - 1):
        A = A @ L
    return (A - factor * smallest * sparse.eye(m * m)).tocsr()


# Condition numbers grow from 5e5 to 2e13.
@pytest.mark.parametrize("name", ["python", "cpp"])
@pytest.mark.parametrize("power, factor", [(2, 0), (2, .99), (3, 0), (4, 0), (4, .99)])
def test_fsai_accepts_ill_conditioned_spd(name, power, factor):
    if name == "cpp" and not backend.compiled_available():
        pytest.skip("requires C++")
    A = _shifted_power(power, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        G = fsai0(A, backend=name).L
    np.testing.assert_allclose((G @ A @ G.T).diagonal(), 1, rtol=1e-9)


@pytest.mark.parametrize("power", [2, 3, 4])
def test_fsai_rejects_barely_indefinite(power):
    with pytest.raises(np.linalg.LinAlgError, match="needs a symmetric positive definite"):
        fsai0(_shifted_power(power, 1.01))


@pytest.mark.parametrize("factor", [.99, 1.01])
def test_fsai_check_on_hermitian_matrix(factor):
    A = _shifted_power(3, factor)
    D = sparse.diags(np.exp(1j * np.arange(A.shape[0])))
    A = (D @ A @ D.conj().T).tocsr()
    if factor < 1:
        assert fsai0(A).L.dtype == np.complex128
    else:
        with pytest.raises(np.linalg.LinAlgError, match="needs a Hermitian positive definite"):
            fsai0(A)


def test_fsai_check_without_factorization(monkeypatch):
    from schurilu.preconditioners import fsai

    monkeypatch.setattr(fsai, "_MAX_ENVELOPE", 0)
    for power in (2, 3):
        fsai0(_shifted_power(power, 0))
        with pytest.raises(np.linalg.LinAlgError, match="needs a symmetric positive definite"):
            fsai0(_shifted_power(power, 1.01))
    monkeypatch.setattr(fsai, "_curvature_test", lambda B, maxiter, G=None: None)
    with pytest.raises(np.linalg.LinAlgError, match="could not verify"):
        fsai0(_shifted_power(3, 0))
    with pytest.warns(RuntimeWarning, match="unverified"):
        fsai0(_shifted_power(3, 0), repair=True)


@pytest.mark.parametrize("sparse_factor", [True, False])
@pytest.mark.parametrize("power", [3, 4])
def test_fsai_check_goes_on_when_cg_is_undecided(monkeypatch, sparse_factor, power):
    from schurilu.preconditioners import fsai

    curvature_test = fsai._curvature_test
    monkeypatch.setattr(fsai, "_curvature_test", lambda B, maxiter, G=None:
                        None if G is None else curvature_test(B, maxiter, G))
    monkeypatch.setattr(fsai, "_envelope", lambda *args: 2 * fsai._MAX_ENVELOPE)
    if not sparse_factor:
        monkeypatch.setattr(fsai, "_fits_after_elimination", lambda B, limit: False)
    D = sparse.diags(np.exp(1j * np.arange(1600)))
    for factor in (0, .99):
        A = _shifted_power(power, factor)
        fsai0(A)
        fsai0(D @ A @ D.conj())
    A = _shifted_power(power, 1.01)
    for B in (A, D @ A @ D.conj()):
        with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
            fsai0(B)


def test_fsai_predicts_the_size_of_the_factor():
    from schurilu.preconditioners.fsai import _fits_after_elimination

    A = fd3d(9, 8, 7)
    size = np.count_nonzero(np.linalg.cholesky(A.toarray()))
    assert _fits_after_elimination(A, size)
    assert not _fits_after_elimination(A, size - 1)


def test_fsai_random_start_depends_on_matrix():
    # The start with seed 0 has no component along the eigenvector for -0.1.
    A = sparse.identity(80, format="lil")
    A[0, 1] = A[1, 0] = 0.7887840206348058
    A[0, 17] = A[17, 0] = -0.7666940516211082
    with pytest.raises(np.linalg.LinAlgError, match="needs a symmetric positive definite"):
        fsai0(A.tocsr())


def test_fsai_rejects_singular_neumann_laplacian():
    A = -fd3d(30, 30, 1)
    A.setdiag(0)
    A = (sparse.diags(np.asarray(A.sum(axis=1)).ravel()) - A).tocsr()
    D = sparse.diags(np.where(np.arange(900) % 2, 1., 3.))
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(D @ A @ D)


def _laplacian(rows, cols, weights, n):
    """Diagonal and off-diagonal magnitudes of a graph Laplacian. The diagonal holds rounded sums."""
    W = sparse.coo_matrix((weights, (rows, cols)), shape=(n, n))
    W = (W + W.T).tocsr()
    diag = np.array([np.cumsum(W.data[a:b])[-1] for a, b in zip(W.indptr, W.indptr[1:])])
    return diag, W


def _fsai_accepts(diag, W):
    try:
        fsai0(sparse.csr_matrix(sparse.diags(diag) - W))
    except np.linalg.LinAlgError as exc:
        assert "positive definite" in str(exc)
        return False
    return True


@pytest.mark.parametrize("leaves, weight", [(20, .7), (64, .13), (90, .7), (150, 1 / 3)])
def test_fsai_rejects_a_laplacian_with_a_rounded_diagonal(leaves, weight):
    weights = np.full(leaves, weight)
    diag, W = _laplacian(np.zeros(leaves, int), np.arange(1, leaves + 1), weights, leaves + 1)
    for center in (diag[0], weights.sum(), np.nextafter(diag[0], np.inf)):
        diag[0] = center
        assert not _fsai_accepts(diag, W)


def test_fsai_dominance_is_exact():
    from schurilu.preconditioners.fsai import _dominance

    off = sparse.csr_matrix(np.array([[0, 1, 2.**-60, 2.**-60], [.1, 0, .2, .3], [0, 0, 0, 0], [2.**990, 0, 0, 1e-300]]))
    gap = _dominance(np.array([1, .6, 3, 2.**990]), off)
    tenths = Fraction(.6) - Fraction(.1) - Fraction(.2) - Fraction(.3)
    np.testing.assert_array_equal(gap, [-2.**-59, float(tenths), 3, -1e-300])


@pytest.mark.parametrize("spread", [1, 3])
def test_fsai_accepts_a_grounded_laplacian_with_a_rounded_diagonal(monkeypatch, spread):
    """Rows that miss dominance by rounding need no further check if a strict row makes up for it."""
    from schurilu.preconditioners import fsai

    n = 4000
    rng = np.random.default_rng(0)
    rows = np.r_[np.arange(n - 1), np.arange(n - 60)]
    cols = np.r_[np.arange(1, n), np.arange(60, n)]
    diag, W = _laplacian(rows, cols, 10.**rng.uniform(-spread, spread, len(rows)), n)
    gap = fsai._dominance(diag, W)
    assert (gap < 0).any()
    assert not _fsai_accepts(diag, W)
    held = diag.copy()
    held[7] *= 2
    with monkeypatch.context() as patch:
        patch.setattr(fsai, "_curvature_test", None)
        assert _fsai_accepts(held, W)
    # The strict row holds one component only.
    assert not _fsai_accepts(np.r_[held, diag], sparse.block_diag([W, W], format="csr"))


def test_fsai_shortfall_far_from_the_strict_row():
    """Weak links to the strict row do not make up for rows that miss dominance by rounding."""
    n = 300
    weights = np.full(n - 1, .1)
    weights[0] = 1e-16
    diag, W = _laplacian(np.arange(n - 1), np.arange(1, n), weights, n)
    diag[5:] = np.nextafter(diag[5:], 0)
    diag[0] = 1
    A = sparse.csr_matrix(sparse.diags(diag) - W)
    assert np.ones(n - 1) @ (A[1:, 1:] @ np.ones(n - 1)) < 0
    assert not _fsai_accepts(diag, W)


def _is_dominant(diag, off, exact=True):
    from schurilu.preconditioners import fsai

    off = off.astype(np.float64)
    return fsai._is_dominant(diag, off, np.asarray(off.sum(axis=1)).ravel(), exact=exact)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128])
def test_fsai_dominance_in_other_types(monkeypatch, dtype):
    """A large grid held along one side needs no further check. A grid held nowhere is singular."""
    from schurilu.preconditioners import fsai

    monkeypatch.setattr(fsai, "_curvature_test", None)
    monkeypatch.setattr(fsai, "eigvalsh", None)
    m = 200
    rng = np.random.default_rng(0)
    nodes = np.arange(m * m).reshape(m, m)
    rows = np.r_[nodes[:-1].ravel(), nodes[:, :-1].ravel()]
    cols = np.r_[nodes[1:].ravel(), nodes[:, 1:].ravel()]
    weights = -10.**rng.uniform(-1, 1, len(rows))
    if np.dtype(dtype).kind == "c":
        weights = weights * np.exp(2j * np.pi * rng.random(len(rows)))
    W = sparse.coo_matrix((weights.astype(dtype), (rows, cols)), shape=(m * m, m * m)).tocsr()
    W = W + W.conj().T
    diag = np.asarray(abs(W).sum(axis=1), dtype=np.zeros(1, dtype).real.dtype).ravel()
    off = abs(W.astype(np.result_type(dtype, np.float64)))
    exact = np.dtype(dtype).kind != "c"
    assert not _is_dominant(diag, off, exact)
    diag[nodes[0]] += 1
    assert (fsai._dominance(diag, off) < 0).any()
    fsai0(sparse.csr_matrix(W + sparse.diags(diag), dtype=dtype))


def test_fsai_dominance_needs_a_strict_row_in_each_component():
    path = sparse.diags([np.ones(99), np.ones(99)], [-1, 1], format="csr")
    diag = np.asarray(path.sum(axis=1)).ravel()
    held = diag.copy()
    held[40] += 1
    assert _is_dominant(held, path)
    assert not _is_dominant(diag, path)
    assert not _is_dominant(np.r_[held, diag], sparse.block_diag([path, path], format="csr"))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_fsai_counts_the_rounding_of_complex_magnitudes(dtype):
    """Each row of this star is dominant in terms of rounded magnitudes, but the star is indefinite."""
    real = np.zeros(1, dtype).real.dtype
    leaves, weak = 16, 1e-3 * np.finfo(dtype).eps
    units = np.exp(2j * np.pi * np.random.default_rng(0).random(4000)).astype(dtype)
    squares = [Fraction(float(z.real))**2 + Fraction(float(z.imag))**2 for z in units]
    rounded = np.hypot(units.real, units.imag)
    a = max(range(len(units)), key=lambda i: squares[i] - Fraction(float(rounded[i]))**2)
    n = leaves + 2
    A = np.zeros((n, n), dtype)
    A[0, 1:-1] = units[a]
    A[-2, -1] = weak
    A += A.conj().T
    A[np.arange(n), np.arange(n)] = np.r_[leaves * rounded[a], np.full(leaves, rounded[a]), 1]
    A[-2, -2] = np.nextafter(rounded[a], real.type(2))
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(sparse.csr_matrix(A))


def test_fsai_single_precision_grid_held_at_one_point(monkeypatch):
    """Rounded sums settle a large single precision matrix, but not one that is held nowhere."""
    from schurilu.preconditioners import fsai

    curvature_test = fsai._curvature_test
    calls = []
    monkeypatch.setattr(fsai, "_curvature_test", lambda *args: calls.append(1) or curvature_test(*args))
    m = 60
    nodes = np.arange(m * m).reshape(m, m)
    rows = np.r_[nodes[:-1].ravel(), nodes[:, :-1].ravel()]
    cols = np.r_[nodes[1:].ravel(), nodes[:, 1:].ravel()]

    def grid(weak):
        weights = np.repeat([1, weak], m * (m - 1)).astype(np.float32)
        W = sparse.coo_matrix((weights, (rows, cols)), shape=(m * m, m * m)).tocsr()
        W = W + W.T
        return np.asarray(W.sum(axis=1)).ravel(), W

    assert not _fsai_accepts(*grid(1))
    assert calls.pop() and not calls
    diag, W = grid(1e-6)
    diag[m * m // 2] += 1
    assert not _is_dominant(diag, W)
    assert _fsai_accepts(diag, W) and not calls
    # Double precision still goes through the slow test.
    _fsai_accepts(diag.astype(np.float64), W.astype(np.float64))
    assert calls


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_fsai_ordinary_matrices_need_no_exact_sums(monkeypatch, dtype):
    from schurilu.preconditioners import fsai
    from schurilu.utils import fd3d

    for name in ("_dominance", "_is_tree_definite", "_curvature_test", "eigvalsh"):
        monkeypatch.setattr(fsai, name, None)
    for A in (fd3d(20, 20, 20), fd3d(5000), fd3d(30, 30, shift=-1.), sparse.eye(100, format="csr")):
        fsai0(A.astype(dtype))


def test_fsai_two_rows_held_by_one_rounding():
    """A sum of one entry has no rounding, and neither has the size of a real entry."""
    eps = np.finfo(np.float64).eps
    for A in ([[1, -1], [-1, 1 + eps]], [[1 + 3 * eps, -1], [-1, 1 + 3 * eps]]):
        fsai0(np.array(A))
        fsai0(np.array(A, dtype=np.complex128))


def test_fsai_edge_in_one_direction():
    eps = np.finfo(np.float64).eps
    A = np.array([[1, -4 * eps, 0, 0], [0, 1, -1, 0], [0, -1, 2 - eps, -1], [0, 0, -1, 1]])
    assert np.array([0, 1, 1, 1]) @ A @ np.array([0, 1, 1, 1]) < 0
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(A)
    # Every row is strictly dominant here.
    A = np.array([[1 + 5 * eps, -1, 0, 0], [-1, 1 + 5 * eps, 0, 0],
                  [-60 * eps, 0, 1 + 68 * eps, -1], [0, 0, -1, 1 + 5 * eps]])
    assert np.linalg.eigvalsh((A + A.T) / 2)[0] < 1e-15
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(A)


def test_fsai_small_matrices_need_no_iteration(monkeypatch):
    """The gaps of this ring are below the rounding of its sums, but it is far from singular."""
    from schurilu.preconditioners import fsai

    monkeypatch.setattr(fsai, "_curvature_test", None)
    i = np.arange(65)
    weights = 2.**np.random.default_rng(0).integers(-30, 1, 65)
    W = sparse.csr_matrix((weights, (i, (i + 1) % 65)), shape=(65, 65))
    W = W + W.T
    diag = np.nextafter(np.asarray(W.sum(axis=1)).ravel(), np.inf)
    fsai0(sparse.csr_matrix(W + sparse.diags(diag)))
    assert not _fsai_accepts(diag - 1e-9, W)


@pytest.mark.parametrize("n", [65, 255])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_fsai_singular_star_in_single_precision(n, dtype):
    """The center holds the exact sum of the leaves, which single precision rounds."""
    w = np.full(n - 1, 2.**-24)
    w[1:3] = 1, 2.**-23
    A = np.diag(np.r_[w.sum(), w])
    A[0, 1:] = A[1:, 0] = -w
    S = A.astype(dtype)
    assert np.array_equal(S, A) and not (A @ np.ones(n)).any()
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(S)
    S[0, 0] = 1.001
    fsai0(S)


@pytest.mark.parametrize("exponent", [-900, -620, -540, 0, 520, 900])
def test_fsai_dominance_in_any_units(exponent):
    """The product of two entries can leave the range of the numbers."""
    unit, eps = 2.**exponent, np.finfo(np.float64).eps
    off = sparse.csr_matrix(unit * np.array([[0, 1], [1, 0]]))
    assert not _is_dominant(unit * np.array([1 + 3 * eps, 1 - 3 * eps]), off)
    assert _is_dominant(unit * np.array([1 + 3 * eps, 1 - eps]), off)


def test_fsai_rejects_an_indefinite_matrix_of_tiny_entries():
    A = np.array([[3.171738428707714e-189, -3.1717384287077113e-189],
                  [-3.1717384287077113e-189, 3.1717384287077085e-189]])
    assert Fraction(A[0, 0]) * Fraction(A[1, 1]) < Fraction(A[0, 1])**2
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        fsai0(A)
