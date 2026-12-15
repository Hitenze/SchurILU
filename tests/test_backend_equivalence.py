"""
The compiled kernels must reproduce the pure-Python reference factorizations.

Each case factors the same matrix with both backends and compares the sparsity
patterns exactly and the values to within a few rounding errors (they are
bit-identical on IEEE hardware for real types; for complex types, division and
NumPy's abs may differ from the C++ kernels in the last bit).
"""

import numpy as np
import pytest
from scipy import sparse

import schurilu
from schurilu import backend, ilu0, iluk, ilut, iluc
from schurilu.utils import fd3d

pytestmark = pytest.mark.skipif(
    not backend.compiled_available(), reason="compiled kernels not built"
)

RTOL = {np.float32: 2e-5, np.float64: 1e-12, np.complex64: 2e-5, np.complex128: 1e-12}


def _random(n, density, seed, dtype=np.float64, shift=2.0, drop_diag=0):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=density, format="csr", random_state=rng)
    A.data = rng.standard_normal(A.nnz)
    if np.issubdtype(dtype, np.complexfloating):
        B = A.copy()
        B.data = rng.standard_normal(A.nnz)
        A = A + 1j * B
    A = A + shift * sparse.eye(n, format="csr")
    A = A.tolil()
    for i in rng.choice(n, size=drop_diag, replace=False):
        A[i, i] = 0
    A = A.tocsr()
    A.eliminate_zeros()
    return A.astype(dtype)


def _convdiff(m, beta=0.4):
    """Nonsymmetric 2D convection-diffusion stencil."""
    T = sparse.diags([-1 - beta, 2.0, -1 + beta], [-1, 0, 1], shape=(m, m))
    I = sparse.eye(m)
    return (sparse.kron(I, T) + sparse.kron(T, I)).tocsr()


MATRICES = {
    "tridiag": lambda: sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(30, 30), format="csr"),
    "lap2d": lambda: fd3d(9, 8, 1),
    "lap3d": lambda: fd3d(5, 4, 4),
    "conv2d": lambda: _convdiff(8),
    "rand": lambda: _random(60, 0.08, 1),
    "rand_nodiag": lambda: _random(50, 0.1, 2, shift=0.0, drop_diag=5),
    "rand_complex": lambda: _random(40, 0.1, 3, dtype=np.complex128),
    "rand_f32": lambda: _random(40, 0.1, 4, dtype=np.float32),
    "rand_c64": lambda: _random(40, 0.1, 5, dtype=np.complex64),
}


def _both(func, A, **kw):
    with backend.use_backend("python"):
        ref = func(A, **kw)
    with backend.use_backend("cpp"):
        out = func(A, **kw)
    return ref, out


def _same_matrix(X, Y, rtol):
    if X is None or Y is None:
        assert X is None and Y is None
        return
    assert X.shape == Y.shape
    assert X.dtype == Y.dtype
    np.testing.assert_array_equal(X.indptr, Y.indptr)
    np.testing.assert_array_equal(X.indices, Y.indices)
    scale = max(np.max(np.abs(X.data), initial=0), 1e-300)
    np.testing.assert_allclose(Y.data, X.data, rtol=rtol, atol=rtol * scale)


def _same_result(ref, out):
    rtol = RTOL[ref.dtype.type]
    assert (ref.n, ref.nB, ref.dtype) == (out.n, out.nB, out.dtype)
    for name in ("L", "U", "E", "F", "S"):
        _same_matrix(getattr(ref, name), getattr(out, name), rtol)
    assert ref.D.dtype == out.D.dtype
    scale = max(np.max(np.abs(ref.D), initial=0), 1e-300)
    np.testing.assert_allclose(out.D, ref.D, rtol=rtol, atol=rtol * scale)
    rng = np.random.default_rng(0)
    b = rng.standard_normal(ref.n).astype(ref.dtype)
    with backend.use_backend("python"):
        xr = ref.solve(b)
    with backend.use_backend("cpp"):
        xc = out.solve(b)
    assert xr.dtype == xc.dtype
    xs = max(np.max(np.abs(xr)), 1e-300)
    np.testing.assert_allclose(xc, xr, rtol=100 * rtol, atol=100 * rtol * xs)


def _nb_values(n):
    return [None, n // 2, 0, n - 1]


@pytest.mark.parametrize("name", list(MATRICES))
@pytest.mark.parametrize("modified", [False, True])
def test_ilu0_matches(name, modified):
    A = MATRICES[name]()
    for nB in _nb_values(A.shape[0]):
        _same_result(*_both(ilu0, A, nB=nB, modified=modified))


@pytest.mark.parametrize("name", list(MATRICES))
@pytest.mark.parametrize("lfil", [0, 1, 2, [1, 0, 2], [2, 1, 0]])
@pytest.mark.parametrize("modified", [False, True])
def test_iluk_matches(name, lfil, modified):
    A = MATRICES[name]()
    for nB in _nb_values(A.shape[0]):
        _same_result(*_both(iluk, A, lfil=lfil, nB=nB, modified=modified))


@pytest.mark.parametrize("name", list(MATRICES))
@pytest.mark.parametrize(
    "droptol,lfil",
    [
        (0.0, 1000),
        (1e-3, 100),
        (1e-1, 100),
        (1e-2, 2),
        (1e-4, 5),
        ([1e-2, 1e-1, 1e-3], [5, 3, 4]),
        (1e-2, 0),
    ],
)
@pytest.mark.parametrize("modified", [False, True])
def test_ilut_matches(name, droptol, lfil, modified):
    A = MATRICES[name]()
    for nB in _nb_values(A.shape[0]):
        _same_result(*_both(ilut, A, droptol=droptol, lfil=lfil, nB=nB, modified=modified))


@pytest.mark.parametrize("name", list(MATRICES))
@pytest.mark.parametrize("droptol,lfil", [(0.0, None), (1e-3, None), (1e-1, None), (1e-2, 2), (1e-4, 0)])
@pytest.mark.parametrize("drop", ["matlab", "itsol"])
def test_iluc_matches(name, droptol, lfil, drop):
    A = MATRICES[name]()
    _same_result(*_both(iluc, A, droptol=droptol, lfil=lfil, drop=drop))


@pytest.mark.parametrize("func,kw", [(iluk, {"lfil": -1}), (ilut, {"droptol": 1e-2, "lfil": -1})])
@pytest.mark.parametrize("name", ["cpp", "python"])
def test_negative_lfil_rejected_by_both_backends(func, kw, name):
    # A negative fill limit used to give a Python negative slice (ILUT) or a
    # diagonal-only factor (ILU(k)); both backends now reject it up front.
    A = MATRICES["lap2d"]()
    with backend.use_backend(name):
        with pytest.raises(ValueError, match="lfil"):
            func(A, **kw)


def test_real_factors_are_bit_identical():
    A = fd3d(10, 10, 1)
    for func, kw in [(ilu0, {}), (iluk, {"lfil": 2}), (ilut, {"droptol": 1e-3, "lfil": 4}),
                     (iluc, {"droptol": 1e-3, "lfil": 4})]:
        ref, out = _both(func, A, **kw)
        np.testing.assert_array_equal(out.L.data, ref.L.data)
        np.testing.assert_array_equal(out.U.data, ref.U.data)
        np.testing.assert_array_equal(out.D, ref.D)


def test_solve_with_complex_rhs_on_real_factor():
    A = fd3d(6, 6, 1)
    ref, out = _both(ilut, A, droptol=1e-2, lfil=5, nB=20)
    b = np.arange(A.shape[0]) * (1 + 0.5j)
    with backend.use_backend("python"):
        xr = ref.solve(b)
    xc = out.solve(b)
    assert xc.dtype == np.complex128
    np.testing.assert_allclose(xc, xr, rtol=1e-13)


def test_backend_switching():
    assert schurilu.get_backend() in ("cpp", "python")
    with backend.use_backend("python"):
        assert schurilu.get_backend() == "python"
    with pytest.raises(ValueError):
        backend.set_backend("fortran")


@pytest.mark.parametrize("ilu_type", ["ilut", "iluk"])
def test_gemslr_matches(ilu_type):
    A = fd3d(12, 12, 1)
    b = np.ones(A.shape[0])
    # Fix the partition so that only the ILU backend differs between runs.
    M0 = schurilu.GeMSLR(A, nlev=2, k=4, droptol=1e-2, rank_k=3)
    kw = dict(p=M0.p, lev_ptr=M0.lev_ptr, droptol=1e-2, rank_k=3, ilu_type=ilu_type)
    np.random.seed(7)
    with backend.use_backend("python"):
        yr = schurilu.GeMSLR(A, **kw).solve(b)
    np.random.seed(7)
    with backend.use_backend("cpp"):
        yc = schurilu.GeMSLR(A, **kw).solve(b)
    np.testing.assert_allclose(yc, yr, rtol=1e-9, atol=1e-12 * np.abs(yr).max())


def test_fgmres_matches():
    A = _convdiff(12)
    b = np.ones(A.shape[0])
    with backend.use_backend("python"):
        xr, infor = schurilu.fgmres(A, b, M=schurilu.ilut(A, droptol=1e-2), tol=1e-10)
    with backend.use_backend("cpp"):
        xc, infoc = schurilu.fgmres(A, b, M=schurilu.ilut(A, droptol=1e-2), tol=1e-10)
    assert infor == infoc == 0
    np.testing.assert_allclose(xc, xr, rtol=1e-10)


@pytest.mark.parametrize("name", MATRICES)
@pytest.mark.parametrize("tol, fill, pt, band", [
    (0.0, 100, 1, None),
    ((0.01, 0.05), (3, 5), .15, 8),
    (0.2, (4, 0), 0, 0),
])
def test_ilutp_matches(name, tol, fill, pt, band):
    p, c = _both(schurilu.ilutp, MATRICES[name](), droptol=tol, lfil=fill,
                 permtol=pt, mband=band)
    _same_result(p, c)
    np.testing.assert_array_equal(p.perm, c.perm)
    assert (p.npivots, p.nzero_pivots) == (c.npivots, c.nzero_pivots)
