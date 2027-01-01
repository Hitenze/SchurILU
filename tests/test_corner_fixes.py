"""Regression tests for the four corner cases found by the 2026-12 matrix sweep.

A. GeMSLR: a low-rank direction with eigenvalue 1 (singular Schur complement) made
   G = inv(I - H) near-singular and the solve blew up; the two backends also differed
   because the Python Arnoldi and correction summed in another order.
B. FGMRES: after a breakdown the backends computed different coefficients, and the
   Python inner products, norms and rotations rounded differently from the compiled ones.
C. iluc and ilutp replaced pivots without warning; finite factors whose solves overflow
   gave no warning at factor time.
D. milu0 and iluk(0) scanned a long pivot row for every row that referenced it.
"""
import warnings

import numpy as np
import pytest
from scipy import sparse

import schurilu
from schurilu import backend
from tests.conftest import REPRODUCIBLE_BLAS

pytestmark = pytest.mark.skipif(
    not backend.compiled_available(), reason="compiled kernels not built"
)


def _lap2d(m):
    T = sparse.diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1])
    eye = sparse.eye(m)
    return (sparse.kron(eye, T) + sparse.kron(T, eye)).tocsr()


def _empty_row(m=20, row=50):
    A = _lap2d(m).tolil()
    A[row, :] = 0
    return A.tocsr()


def _random(n, density, seed, complex_=False, shift=3.0):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=density, format="csr", random_state=rng)
    A.data = rng.standard_normal(A.nnz)
    if complex_:
        B = A.copy()
        B.data = rng.standard_normal(A.nnz)
        A = A + 1j * B
    return (A + shift * sparse.eye(n)).tocsr()


def _arrow(n, seed=0, dense=0):
    """Random sparse matrix plus a full row and column `dense` (a long pivot row)."""
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=3.0 / n, format="lil", random_state=rng)
    A[dense, :] = rng.standard_normal(n)
    A[:, dense] = rng.standard_normal((n, 1))
    A = A.tocsr() + 4 * sparse.eye(n)
    A.data = np.where(A.data == 0, 1.0, A.data)
    return A.tocsr()


def _both(func, *args, **kw):
    out, messages = {}, {}
    for name in ("python", "cpp"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out[name] = func(*args, backend=name, **kw)
        messages[name] = sorted(str(w.message) for w in caught)
    assert messages["python"] == messages["cpp"]
    return out["python"], out["cpp"], messages["cpp"]


def _bitwise(x, y):
    assert x.dtype == y.dtype
    np.testing.assert_array_equal(x, y)


def _scipy_matvec_fuses():
    """True where SciPy's compiled sparse product uses fused multiply-add (e.g. macOS arm64)."""
    a = 1 + 2.0 ** -27
    y = sparse.csr_matrix(np.array([[1.0, a]])) @ np.array([-1.0, a])
    return y[0] != a * a - 1


# The compiled kernels never fuse; where SciPy's sparse product does, the pure-Python backend
# rounds differently in A @ x, so only near-equality can be asserted there.
EXACT = not _scipy_matvec_fuses()


# GeMSLR and arnoldi also call LAPACK, once per backend.
EXACT_LAPACK = EXACT and REPRODUCIBLE_BLAS


def _same(x, y, exact=EXACT):
    if exact:
        _bitwise(x, y)
        return
    assert x.dtype == y.dtype
    scale = max(float(np.max(np.abs(x), initial=0)), 1e-300)
    np.testing.assert_allclose(y, x, rtol=1e-9, atol=1e-12 * scale)


# A. GeMSLR ---------------------------------------------------------------------------

def test_gemslr_drops_unit_eigenvalue_and_stays_bounded():
    A = _empty_row()
    b = np.ones(A.shape[0])
    yp, yc, messages = _both(lambda A, backend: schurilu.GeMSLR(A, backend=backend).solve(b), A)
    assert any("dropped 1 low-rank direction" in m for m in messages)
    assert np.isfinite(yc).all() and np.abs(yc).max() < 1e3
    _same(yp, yc, EXACT_LAPACK)


@pytest.mark.parametrize("kw", [
    dict(),
    dict(ilu_type="iluk", nlev=3, k=4, level_k=1),
    dict(theta=0.3, rank_k=8),
    dict(nlev=2, k=2, rank_k=1000),
])
@pytest.mark.parametrize("matrix", ["lap", "random", "complex"])
def test_gemslr_backends_are_bitwise(kw, matrix):
    A = {"lap": lambda: _lap2d(14),
         "random": lambda: _random(160, 0.03, 1),
         "complex": lambda: _random(120, 0.04, 2, complex_=True)}[matrix]()
    rng = np.random.default_rng(3)
    b = rng.standard_normal(A.shape[0]).astype(A.dtype)
    yp, yc, _ = _both(lambda A, backend: schurilu.GeMSLR(A, backend=backend, **kw).solve(b), A)
    _same(yp, yc, EXACT_LAPACK)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("neig, keep, maxits", [(5, 5, 3), (4, 2, 6), (12, 12, 1)])
def test_arnoldi_backends_are_bitwise(complex_, neig, keep, maxits):
    A = _random(90, 0.05, 4, complex_=complex_, shift=0.0)
    dtype = A.dtype

    def run(backend):
        return schurilu.arnoldi(A, A.shape[0], neig=neig, neig_keep=keep, maxits=maxits,
                                dtype=dtype, backend=backend)

    Vp, Hp, rp, sp_ = run("python")
    Vc, Hc, rc, sc = run("cpp")
    assert rp == rc
    if EXACT_LAPACK:
        assert sp_ == sc
        _bitwise(Vp, Vc)
        _bitwise(Hp, Hc)
    else:
        # Schur vectors of eigenvalues with equal modulus are not unique, so compare Ritz values.
        # Round before sorting, so that conjugate pairs keep their order.
        ritz = [np.linalg.eigvals(H) for H in (Hp, Hc)]
        ritz = [z[np.lexsort((z.imag, z.real.round(6)))] for z in ritz]
        np.testing.assert_allclose(ritz[1], ritz[0], rtol=1e-8, atol=1e-12)


# B. FGMRES ---------------------------------------------------------------------------

def test_fgmres_breakdown_repro_matches():
    A = sparse.csr_matrix(np.array([
        [0, 255, 0, 7, 0, 0, 0], [0, 0, 0, 0, 5, 0, 8], [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 7, 0], [0, 0, 5, 0, 0, 0, 0],
        [0, 0, 9, 1, 1, 0, 0]], float))
    b = A @ np.ones(7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        M = schurilu.ilu0(A, backend="cpp")
    xp, ip = schurilu.fgmres(A, b, M=M, tol=1e-8, maxiter=200, restart=50, backend="python")
    xc, ic = schurilu.fgmres(A, b, M=M, tol=1e-8, maxiter=200, restart=50, backend="cpp")
    # The system is singular, so whether it converges depends on rounding: on a platform
    # whose arithmetic matches the compiled kernels both backends must do exactly the same.
    assert np.isfinite(xp).all() and np.isfinite(xc).all()
    if EXACT:
        assert ip == ic
        _bitwise(xp, xc)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("n, restart", [(7, 3), (50, 7), (203, 20)])
@pytest.mark.parametrize("precondition", [False, True])
def test_fgmres_backends_are_bitwise(complex_, n, restart, precondition):
    A = _random(n, 0.05, n, complex_=complex_)
    rng = np.random.default_rng(n)
    b = rng.standard_normal(n) + (1j * rng.standard_normal(n) if complex_ else 0)
    M = schurilu.ilut(A, droptol=0.1, lfil=3, backend="cpp") if precondition else None
    history = {}
    result = {}
    for name in ("python", "cpp"):
        history[name] = []
        result[name] = schurilu.fgmres(A, b, M=M, tol=1e-12, maxiter=60, restart=restart,
                                       callback=history[name].append, backend=name)
    assert result["python"][1] == result["cpp"][1]
    if EXACT:
        assert history["python"] == history["cpp"]
    else:
        scale = max(max(history["python"]), float(np.linalg.norm(b)))
        np.testing.assert_allclose(history["cpp"], history["python"], rtol=1e-6,
                                   atol=1e-10 * scale)
    _same(result["python"][0], result["cpp"][0])


def test_fgmrez_backends_are_bitwise():
    A = _random(60, 0.06, 9)
    b = np.ones(60) + 0.5j
    xp, ip = schurilu.fgmrez(A, b, tol=1e-12, maxiter=40, restart=9, backend="python")
    xc, ic = schurilu.fgmrez(A, b, tol=1e-12, maxiter=40, restart=9, backend="cpp")
    assert ip == ic
    _same(xp, xc)


# C. Warnings -------------------------------------------------------------------------

_PERM3 = sparse.csr_matrix(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]]))


@pytest.mark.parametrize("func, kw", [
    (schurilu.iluc, dict(droptol=1e-2, lfil=20)),
    (schurilu.ilutp, dict(droptol=1e-2, lfil=20, permtol=0.0)),
])
def test_iluc_ilutp_warn_on_replaced_pivots(func, kw):
    _, _, messages = _both(func, _PERM3, **kw)
    assert any("zero or tiny pivot" in m for m in messages)


def _growth(n=40, factor=1e10):
    return (sparse.eye(n) - factor * sparse.eye(n, k=-1)).tocsr()


@pytest.mark.parametrize("func, kw", [
    (schurilu.ilu0, {}), (schurilu.iluk, dict(lfil=1)), (schurilu.ilut, dict(droptol=0.0)),
    (schurilu.iluc, dict(droptol=0.0)), (schurilu.ilutp, dict(droptol=0.0, permtol=0.0)),
])
def test_finite_factors_with_overflowing_solve_warn(func, kw):
    result, _, messages = _both(func, _growth(), **kw)
    assert np.isfinite(result.L.data).all() and np.isfinite(result.U.data).all()
    assert any("triangular solves overflow" in m for m in messages)


@pytest.mark.parametrize("func", [schurilu.ilu0, schurilu.iluk, schurilu.ilut,
                                  schurilu.iluc, schurilu.ilutp])
def test_no_growth_warning_on_regular_matrix(func):
    for name in ("python", "cpp"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            func(_lap2d(12), backend=name)
            func(_growth(factor=1e3), backend=name)


# D. Long pivot rows ------------------------------------------------------------------

@pytest.mark.parametrize("dense", [0, 37])
@pytest.mark.parametrize("func, kw", [
    (schurilu.ilu0, dict(modified=True)),
    (schurilu.ilu0, dict(modified=True, nB=150)),
    (schurilu.iluk, dict(lfil=0, modified=True)),
    (schurilu.iluk, dict(lfil=1, modified=True)),
    (schurilu.iluk, dict(lfil=0)),
    (schurilu.iluk, dict(lfil=2)),
    (schurilu.iluk, dict(lfil=1, nB=120)),
])
def test_long_pivot_rows_are_bitwise(dense, func, kw):
    rp, rc, _ = _both(func, _arrow(200, dense=dense), **kw)
    for name in ("L", "U", "S"):
        X, Y = getattr(rp, name), getattr(rc, name)
        if X is None:
            assert Y is None
            continue
        np.testing.assert_array_equal(X.indptr, Y.indptr)
        np.testing.assert_array_equal(X.indices, Y.indices)
        _bitwise(X.data, Y.data)
    _bitwise(rp.D, rc.D)


def _milu_reference(A):
    """Dense row-wise MILU(0): dropped fill is added to the diagonal."""
    n = A.shape[0]
    pattern = A.toarray() != 0
    np.fill_diagonal(pattern, True)
    W = A.toarray().astype(float)
    for i in range(n):
        for k in range(i):
            if not pattern[i, k]:
                continue
            W[i, k] /= W[k, k]
            for j in range(k + 1, n):
                if W[k, j] == 0:
                    continue
                if pattern[i, j]:
                    W[i, j] -= W[i, k] * W[k, j]
                else:
                    W[i, i] -= W[i, k] * W[k, j]
    return W


def test_milu_long_rows_match_dense_reference():
    A = _arrow(120, dense=0)
    W = _milu_reference(A)
    for name in ("python", "cpp"):
        M = schurilu.ilu0(A, modified=True, backend=name)
        np.testing.assert_allclose(M.U.toarray(), np.triu(W, 1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(1 / M.D, np.diag(W), rtol=1e-12)


@pytest.mark.parametrize("dtype, exponent", [(np.float64, 1021), (np.float64, 900),
                                             (np.float32, 125), (np.complex128, 1021)])
@pytest.mark.parametrize("func, kw", [(schurilu.ilu0, {}), (schurilu.iluk, dict(lfil=0))])
def test_milu_long_row_whose_sum_overflows(func, kw, dtype, exponent):
    """The second pivot is s - s/16 * (1 + 8) = 7/16 s."""
    s = np.ldexp(np.finfo(dtype).dtype.type(1), exponent)
    A = np.eye(10, dtype=dtype) * s
    A[0] = s
    A[1, 0] = s / 16
    # 17 > 8 * 2 triggers the long-row path. The two kept entries sum to
    # 8*s, although the full upper row sums to 4*s.
    B = np.eye(18, dtype=dtype) * s
    B[0, 1:4] = [4*s, -4*s, 4*s]
    B[0, 4::2], B[0, 5::2] = s, -s
    B[1, 0], B[1, 3] = s / 16, s / 4
    with np.errstate(over="raise", invalid="raise"):
        rp, rc, _ = _both(func, A, modified=True, **kw)
        qp, qc, _ = _both(func, B, modified=True, **kw)
    for result in (rp, rc):
        np.testing.assert_allclose(result.D[1] * s, 16 / 7, rtol=1e-6)
    for result in (qp, qc):  # 1 - 4/16 + 4/16
        np.testing.assert_allclose(result.D[1] * s, 1, rtol=1e-6)
    _bitwise(rp.D, rc.D)
    _bitwise(qp.D, qc.D)


@pytest.mark.parametrize("dtype, exponent", [(np.float32, 125), (np.float64, 1021),
                                             (np.complex64, 125), (np.complex128, 1021)])
@pytest.mark.parametrize("func, kw", [(schurilu.ilu0, {}), (schurilu.iluk, dict(lfil=0))])
def test_milu_dropped_sum_overflows_before_cancellation(func, kw, dtype, exponent):
    s = np.ldexp(np.finfo(dtype).dtype.type(1), exponent)
    A = np.eye(10, dtype=dtype) * s
    A[0, :6] = A[1, 0] = 2 * s
    A[0, 6:] = -2 * s
    # Four dropped +2*s entries cancel four -2*s entries. The kept update
    # leaves -s on the diagonal. With B, only the final diagonal fits.
    B = np.eye(10, dtype=dtype) * s
    B[0] = B[1, 0] = s
    B[1, 1] = 2 * s
    for matrix, pivot in ((A, -1), (B, -7)):
        with np.errstate(over="raise", invalid="raise"):
            rp, rc, _ = _both(func, matrix, modified=True, **kw)
        _bitwise(rp.D, rc.D)
        np.testing.assert_allclose(rp.D[1] * s, 1 / pivot, rtol=4 * np.finfo(dtype).eps)


@pytest.mark.parametrize("func, kw", [(schurilu.ilu0, {}), (schurilu.iluk, dict(lfil=0))])
def test_milu_cancellation_between_short_rows(func, kw):
    s = 2.**1021
    A = np.eye(5, dtype=np.complex128) * s
    A[0, 1] = A[2, 0] = s
    A[2, 1] = 2 * s
    A[0, 3:] = 4 * s * (1 + 1j)
    A[1, 3:] = -A[0, 3:]
    # Both multipliers are one. Column 1 is kept even after it is eliminated.
    with np.errstate(over="raise", invalid="raise"):
        rp, rc, _ = _both(func, A, modified=True, nB=2, **kw)
    _bitwise(rp.S.data, rc.S.data)
    assert rp.S[0, 0] == s
