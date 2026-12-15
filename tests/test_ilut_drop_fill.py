"""Row thresholds, fill dropping and row-sum preservation in ILUT."""

import warnings

import numpy as np
import pytest
from scipy import sparse

from schurilu import backend, factor_nnz, ilut
from schurilu.utils import fd3d, rlap2d

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


def _random(n, seed, complex_=False):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=0.15, random_state=rng, format="csr")
    if complex_:
        A = A + 1j * sparse.random(n, n, density=0.1, random_state=rng, format="csr")
    return (A + sparse.diags(rng.uniform(1, 3, n))).tocsr()


def _factors(A, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ilut(A, **kw)
    return [r.L.toarray(), r.D, r.U.toarray()] + ([r.S.toarray()] if r.S is not None else [])


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("A", [fd3d(6, 6), rlap2d(6, 6, 1e-2, np.pi / 6), _random(40, 1), _random(30, 2, True)],
                         ids=["lap", "rlap", "rand", "complex"])
@pytest.mark.parametrize("nB", [None, 20])
@pytest.mark.parametrize("drop_fill", [False, True])
def test_drop_fill_exact_at_droptol_zero(backend_name, A, nB, drop_fill):
    n = A.shape[0]
    with backend.use_backend(backend_name):
        r = ilut(A, droptol=0.0, lfil=n, nB=nB, drop_fill=drop_fill)
        x = r.solve(np.ones(n))
    if nB is None:
        assert np.linalg.norm(A @ x - 1) < 1e-10 * np.sqrt(n)
    else:
        L, U, Ad = r.L.toarray(), r.U.toarray(), A.toarray()
        Ub = U[:nB].copy()
        Ub[:, :nB] += np.diag(1 / r.D[:nB])
        top = (np.eye(nB) + L[:nB, :nB]) @ Ub
        bottom = L[nB:, :nB] @ Ub
        bottom[:, nB:] += r.S.toarray()
        np.testing.assert_allclose(top, Ad[:nB], atol=1e-12)
        np.testing.assert_allclose(bottom, Ad[nB:], atol=1e-12)


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_drop_fill_reduces_fill(backend_name):
    A = fd3d(30, 30)
    with backend.use_backend(backend_name):
        a = ilut(A, droptol=1e-2, lfil=40, drop_fill=False)
        b = ilut(A, droptol=1e-2, lfil=40, drop_fill=True)
    assert b.nnz < a.nnz


@pytest.mark.skipif(len(BACKENDS) < 2, reason="needs the compiled backend")
@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("drop_fill", [False, True])
@pytest.mark.parametrize("row_scale", ["mean", "l2"])
def test_drop_fill_backends_agree(seed, drop_fill, row_scale):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 50))
    A = _random(n, seed, complex_=bool(seed % 4 == 3))
    kw = dict(droptol=[0.05, 0.1, 0.02][: 1 + seed % 3], lfil=int(rng.integers(2, 10)),
              nB=int(rng.integers(0, n + 1)), modified=bool(seed % 2), drop_fill=drop_fill)
    kw["row_scale"] = row_scale
    kw["drop_row"] = seed % 3 != 0
    out = {}
    for b in BACKENDS:
        with backend.use_backend(b):
            out[b] = _factors(A, **kw)
    for p, c in zip(out["python"], out["cpp"]):
        np.testing.assert_array_equal(p, c)


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_default_drops_small_fill(backend_name):
    A = _random(40, 5)
    with backend.use_backend(backend_name):
        a = _factors(A, droptol=0.05, lfil=5, nB=25)
        b = _factors(A, droptol=0.05, lfil=5, nB=25, drop_fill=True)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("nB", [2, 3])
@pytest.mark.parametrize("modified", [False, True])
def test_small_lower_fill_can_update_a_later_diagonal(backend_name, nB, modified):
    # Row 2 creates -1/32 at column 1. If allowed to participate, it
    # changes the diagonal by +1/64 before the multiplier is discarded.
    A = np.array([[1., 1/8, 0.], [0., 2., 1.], [1/4, 0., 4.]])
    with backend.use_backend(backend_name):
        early = ilut(A, droptol=0.1, nB=nB, modified=modified)
        late = ilut(A, droptol=0.1, nB=nB, modified=modified, drop_fill=False)

    for M, expected in [(early, 4.), (late, 4. + 1/64)]:
        if modified:
            # Early and late dropping must both preserve the row sum.
            expected = 4. - 1/32
        if nB == 3:
            assert M.D[2] == 1 / expected
        else:
            assert M.S[0, 0] == expected


@pytest.mark.parametrize("drop_fill", [False, True])
@pytest.mark.parametrize("modified", [False, True])
@pytest.mark.parametrize("dtype, entry", [(np.complex64, 1 + 17j), (np.complex128, 1 + 5j)])
def test_complex_replacements_use_b_tolerance(dtype, entry, modified, drop_fill):
    # These moduli can round differently with vectorized complex abs.
    A = np.array([[(-3 + 4j) * 2.**-75, entry, 0], [0, 0, entry], [0, 0, 1]], dtype=dtype)
    mag = np.hypot(A[0, 1].real, A[0, 1].imag)
    size = (1e-4 + 0.01) * mag
    eps = np.finfo(dtype).eps
    pivots = []
    for name in BACKENDS:
        with backend.use_backend(name), pytest.warns(RuntimeWarning, match="zero or tiny pivot") as w:
            M = ilut(A, nB=2, droptol=[0.01, 0.125, 0.25], modified=modified, drop_fill=drop_fill)
        assert len(w) == 1
        assert (M.n_pivot_replaced, M.first_pivot_replaced) == (2, 0)
        np.testing.assert_allclose(1 / M.D[0], (-0.6 + 0.8j) * (size / 2), rtol=5 * eps)
        np.testing.assert_allclose(1 / M.D[1], size, rtol=5 * eps)
        pivots.append(M.D.tobytes())
    assert len(set(pivots)) == 1


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("nB", [0, 2])
def test_complex_threshold_includes_equality(backend_name, nB):
    # A one-bit increase in the mean can incorrectly drop column 1.
    A = np.array([[1 + 5j, 1], [0, 2]])
    tol = 2 / (np.hypot(1., 5.) + 1)
    with backend.use_backend(backend_name):
        M = ilut(A, droptol=tol, nB=nB)
    assert (M.U if nB else M.S)[0, 1] == 1


def test_ilut_small_fill_dropped_during_elimination():
    # Eliminating column 0 creates a 1e-6 entry at (2, 1). The row
    # threshold is 1e-3 * (1 + 1e-3) / 2, so ILUT discards that entry.
    A = sparse.csr_matrix(np.array([
        [1.0, 1e-3, 0.0],
        [0.0, 1.0, 0.0],
        [-1e-3, 0.0, 1.0],
    ]))
    res = ilut(A, droptol=1e-3, lfil=3)
    assert res.U.nnz + res.L.nnz <= A.nnz - 3


def test_ilut_drop_keeps_exact_factor_at_zero_droptol():
    A = fd3d(15, 15, 1) + sparse.random(225, 225, density=0.01, random_state=3)
    A = A.tocsr()
    res = ilut(A, droptol=0.0, lfil=225)
    x = res.solve(np.ones(225))
    np.testing.assert_allclose(A @ x, np.ones(225), atol=1e-10)


def test_milu_rowsum_kept_with_elimination_drop():
    A = fd3d(20, 20, 1)
    res = ilut(A, droptol=5e-2, lfil=5, modified=True)
    ones = np.ones(A.shape[0])
    x = res.solve(A @ ones)
    # MILU preserves A * ones exactly up to rounding: dropped fill goes on
    # the diagonal, including fill dropped during elimination.
    np.testing.assert_allclose(x, ones, rtol=1e-10)


def _ilut_threshold_matrix(x, dtype, explicit_zero=False):
    # Row 1 holds 10 on the diagonal and x at column 2 (plus, optionally, a
    # stored zero at column 0). With droptol 0.1 the threshold is
    # 0.1 * (10 + |x|) / nnz_1, far below the 2-norm threshold of about 1.
    rows, cols, vals = [0, 1, 1, 2], [0, 1, 2, 2], [1.0, 10.0, x, 1.0]
    if explicit_zero:
        rows, cols, vals = rows + [1], cols + [0], vals + [0.0]
    A = sparse.csr_matrix((np.array(vals, dtype=dtype), (rows, cols)), shape=(3, 3))
    A.sort_indices()
    return A


@pytest.mark.parametrize("backend_name", ["python", "cpp"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128])
@pytest.mark.parametrize("x,explicit_zero,kept", [
    (0.6, False, True),    # 0.6 >= 0.1 * 10.6 / 2 = 0.53 (2-norm rule dropped it)
    (0.5, False, False),   # 0.5 <  0.1 * 10.5 / 2 = 0.525
    (0.5, True, True),     # a stored zero counts: 0.5 >= 0.1 * 10.5 / 3 = 0.35
])
def test_ilut_row_size_is_mean_abs(backend_name, dtype, x, explicit_zero, kept):
    if backend_name == "cpp" and not backend.compiled_available():
        pytest.skip("compiled kernels not built")
    A = _ilut_threshold_matrix(x, dtype, explicit_zero)
    with backend.use_backend(backend_name):
        res = ilut(A, droptol=0.1, lfil=10)
    U = res.U.tocsr()
    assert (U[1, 2] != 0) == kept


@pytest.mark.parametrize("backend_name", ["python", "cpp"])
@pytest.mark.parametrize("nB", [4, 2])
def test_ilut_empty_row_is_safe(backend_name, nB):
    if backend_name == "cpp" and not backend.compiled_available():
        pytest.skip("compiled kernels not built")
    A = sparse.csr_matrix(np.array([[4., 1, 0, 0], [1, 4, 0, 1], [0, 0, 0, 0], [0, 1, 0, 4]]))
    A.eliminate_zeros()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with backend.use_backend(backend_name):
            res = ilut(A, droptol=1e-2, lfil=4, nB=nB)
    for M in (res.L, res.U, res.E, res.F, res.S):
        if M is not None:
            assert np.isfinite(M.data).all()
    assert np.isfinite(res.D).all()


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("tau,default_nnz,l2_nnz", [(0.01, 43722, 35727), (0.001, 82595, 81399)])
def test_poisson_row_thresholds(backend_name, tau, default_nnz, l2_nnz):
    A = fd3d(64, 64)
    default = ilut(A, tau, 10, backend=backend_name)
    legacy = ilut(A, tau, 10, row_scale="l2", drop_fill=False, backend=backend_name)
    assert factor_nnz(default) == default_nnz
    assert factor_nnz(legacy) == l2_nnz


@pytest.mark.parametrize("value", ["inf", "l1", None, 2, np.array(["mean"])])
def test_ilut_invalid_row_scale(value):
    with pytest.raises(ValueError, match="row_scale"):
        ilut(np.eye(2), row_scale=value)


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("nB", [2, 3])
def test_ilut_threshold_only_on_new_fill(backend_name, nB):
    A = np.array([[1., 1/8, 0.], [0., 2., 1.], [1/4, 0., 8.]])
    M = ilut(A, droptol=0.1, nB=nB, backend=backend_name, drop_row=False)
    assert M.L[2, 0] == 1/4  # Original entry below the completed row threshold.
    assert M.L[2, 1] == 0    # New fill of size 1/32 was dropped.
    full = ilut(A, 0.1, 3, backend=backend_name, drop_fill=False, drop_row=False)
    np.testing.assert_allclose(A @ full.solve(np.ones(3)), np.ones(3), atol=1e-14)
    capped = ilut(A, 0.1, 0, backend=backend_name, drop_row=False)
    assert capped.L.nnz == capped.U.nnz == 0


@pytest.mark.parametrize("key", ["drop_fill", "drop_row"])
def test_ilut_drop_flags(key):
    with pytest.raises(TypeError, match=key):
        ilut(np.eye(2), **{key: "False"})
