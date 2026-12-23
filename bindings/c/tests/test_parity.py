"""Bitwise parity between libschurilu and the Python extension's C++ backend.

Both run SchurILU's kernels; the C library must reproduce every factor entry
and every preconditioner application exactly.
"""

from __future__ import annotations

import ctypes as C

import numpy as np
import pytest
import scipy.sparse as sp

import schurilu as si
from schurilu.utils import fd3d

import capi

PATH = capi.library_path()
pytestmark = [
    pytest.mark.skipif(PATH is None, reason="libschurilu is not built"),
    pytest.mark.skipif(not si.backend.compiled_available(), reason="needs the compiled extension"),
]

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


def numpy_contraction(dtype):
    """The complex multiply-add mode SchurILU's extension reads from NumPy."""
    real = np.finfo(dtype).dtype.type
    x = real(1) + np.finfo(real).eps
    z = np.asarray(x + 1j * x, dtype=dtype)
    r = (z * z).real
    return 1 if r > 0 else 2 if r < 0 else 0


@pytest.fixture(scope="module")
def lib():
    library = capi.Library(PATH)
    assert library.lib.schurilu_abi_version() == 1
    for dtype in (np.complex64, np.complex128):
        library.check(library.lib.schurilu_set_complex_contraction(
            capi.DTYPES[np.dtype(dtype)], numpy_contraction(dtype)))
    return library


def matrices(dtype):
    rng = np.random.default_rng(7)
    grid = fd3d(9, 8, 3).astype(dtype)
    n = 120
    random = sp.random(n, n, density=0.06, random_state=rng, format="csr")
    random = (random + sp.eye(n) * 4).astype(dtype)
    if np.dtype(dtype).kind == "c":
        random = random + 1j * sp.random(n, n, density=0.03, random_state=rng, format="csr")
        random = random.astype(dtype)
    random.sort_indices()
    return {"grid": grid.tocsr(), "random": random.tocsr()}


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes()


def check_factor(ours, theirs):
    info = ours.info()
    assert info.n == theirs.n and info.nb == theirs.nB
    assert info.nnz == theirs.nnz
    assert info.pivots_replaced == theirs.n_pivot_replaced
    assert info.first_pivot_replaced == theirs.first_pivot_replaced
    parts = [(capi.PART_L, theirs.L), (capi.PART_U, theirs.U)]
    if theirs.S is not None:
        parts += [(capi.PART_S, theirs.S), (capi.PART_E, theirs.E), (capi.PART_F, theirs.F)]
    for which, M in parts:
        ptr, idx, val = ours.part(which)
        M = M.tocsr()
        same(ptr, M.indptr.astype(np.int64))
        same(idx, M.indices.astype(np.int64))
        same(val, M.data)
    same(ours.diagonal(), np.asarray(theirs.D))


def check_solves(ours, theirs, dtype):
    rng = np.random.default_rng(3)
    b = rng.standard_normal(theirs.n)
    if np.dtype(dtype).kind == "c":
        b = b + 1j * rng.standard_normal(theirs.n)
    b = b.astype(dtype)
    same(ours.solve(b), theirs.solve(b))
    if theirs.S is not None:
        return
    # A factor applied in a wider type casts its values, as in Python.
    wide = np.result_type(dtype, np.float64)
    same(ours.solve(b, dtype=wide), theirs.solve(b.astype(wide)))


def ilut(lib, A, index, **kw):
    m = capi.Matrix(A, index)
    opt = capi.IlutOptions()
    lib.lib.schurilu_ilut_options_init(C.byref(opt))
    for key, value in kw.items():
        if key in ("droptol", "lfil"):
            getattr(opt, key)[:] = value
        else:
            setattr(opt, key, value)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_ilut(C.byref(m.csr), C.byref(opt), C.byref(handle)))
    return capi.Factor(lib, handle)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("name", ["grid", "random"])
def test_ilut_complete(lib, dtype, index, name):
    A = matrices(dtype)[name]
    ours = ilut(lib, A, index, droptol=[1e-3] * 3, lfil=[20] * 3)
    theirs = si.ilut(A, droptol=1e-3, lfil=20, backend="cpp")
    check_factor(ours, theirs)
    check_solves(ours, theirs, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_ilut_partial(lib, dtype):
    A = matrices(dtype)["grid"]
    nb = A.shape[0] - 40
    ours = ilut(lib, A, np.int32, nb=nb, droptol=[1e-3, 1e-3, 1e-4], lfil=[30, 30, 60])
    theirs = si.ilut(A, nB=nb, droptol=(1e-3, 1e-3, 1e-4), lfil=(30, 30, 60), backend="cpp")
    check_factor(ours, theirs)
    check_solves(ours, theirs, dtype)


@pytest.mark.parametrize("options", [
    dict(modified=1), dict(drop_fill=0), dict(drop_row=0), dict(row_scale=1),
    dict(drop_lower=1), dict(droptol=[0, 0, 0], lfil=[1000] * 3),
])
def test_ilut_options(lib, options):
    A = matrices(np.float64)["random"]
    ours = ilut(lib, A, np.int64, **options)
    kw = dict(options)
    if "modified" in kw:
        kw["modified"] = bool(kw["modified"])
    if "drop_fill" in kw:
        kw["drop_fill"] = bool(kw["drop_fill"])
    if "drop_row" in kw:
        kw["drop_row"] = bool(kw["drop_row"])
    if "row_scale" in kw:
        kw["row_scale"] = "l2"
    if "drop_lower" in kw:
        kw["drop_lower"] = "coefficient"
    if "droptol" in kw:
        kw["droptol"], kw["lfil"] = 0, 1000
    theirs = si.ilut(A, backend="cpp", **kw)
    check_factor(ours, theirs)
    check_solves(ours, theirs, np.float64)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("partial", [False, True])
def test_ilu0_iluk(lib, dtype, partial):
    A = matrices(dtype)["grid"]
    nb = A.shape[0] - 30 if partial else -1
    m = capi.Matrix(A)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_ilu0(C.byref(m.csr), nb, 0, C.byref(handle)))
    kw = {"nB": nb} if partial else {}
    check_factor(capi.Factor(lib, handle), si.ilu0(A, backend="cpp", **kw))
    lfil = (C.c_int64 * 3)(2, 1, 3)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_iluk(C.byref(m.csr), nb, lfil, 1, C.byref(handle)))
    theirs = si.iluk(A, lfil=(2, 1, 3), modified=True, backend="cpp", **kw)
    ours = capi.Factor(lib, handle)
    check_factor(ours, theirs)
    check_solves(ours, theirs, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", ["grid", "random"])
@pytest.mark.parametrize("drop", [-1, 0, 1, 2, 3, 4])
def test_iluc(lib, dtype, name, drop):
    A = matrices(dtype)[name]
    m = capi.Matrix(A)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_iluc(C.byref(m.csr), 1e-2, 15, drop, 0, C.byref(handle)))
    rule = "matlab" if drop == -1 else drop
    theirs = si.iluc(A, droptol=1e-2, lfil=15, drop=rule, backend="cpp")
    ours = capi.Factor(lib, handle)
    check_factor(ours, theirs)
    check_solves(ours, theirs, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_iluc_options(lib, dtype):
    rng = np.random.default_rng(3)
    A = (sp.random(70, 70, density=0.06, random_state=rng) + 4 * sp.eye(70)).tocsr()
    A = A.astype(dtype)
    A.sort_indices()
    m = capi.Matrix(A)
    for lfil, sym, kw in [(-1, 1, {"lfil": None, "symmetrize_pattern": True}),
                          (1000, 0, {"lfil": 1000}), (0, 1, {"lfil": 0, "symmetrize_pattern": True})]:
        handle = C.c_void_p()
        lib.check(lib.lib.schurilu_iluc(C.byref(m.csr), 1e-3, lfil, 0, sym, C.byref(handle)))
        check_factor(capi.Factor(lib, handle), si.iluc(A, droptol=1e-3, backend="cpp", **kw))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", ["grid", "random"])
@pytest.mark.parametrize("params", [
    {},
    {"droptol": (1e-3, 1e-2), "lfil": (12, 25), "permtol": 0.5, "mband": 10},
    {"droptol": 0.0, "lfil": 1000, "permtol": 1.0},
    {"permtol": 0.0},
])
def test_ilutp(lib, dtype, name, params):
    run_ilutp(lib, dtype, name, params)


def run_ilutp(lib, dtype, name, params):
    if not lib.lib.schurilu_has_itsol_methods():
        pytest.skip("built without the ITSOL methods")
    A = matrices(dtype)[name]
    if name == "random":
        # Weaken the diagonal so that columns are swapped.
        A = (A - 2.5 * sp.eye(A.shape[0], dtype=dtype)).tocsr()
        A.sort_indices()
    m = capi.Matrix(A)
    o = capi.IlutpOptions()
    lib.lib.schurilu_ilutp_options_init(C.byref(o))
    tol = params.get("droptol", 1e-2)
    o.droptol[:] = tol if isinstance(tol, tuple) else (tol, tol)
    fill = params.get("lfil", 100)
    o.lfil[:] = fill if isinstance(fill, tuple) else (fill, fill)
    o.permtol = params.get("permtol", 0.1)
    o.mband = params.get("mband", -1)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_ilutp(C.byref(m.csr), C.byref(o), C.byref(handle)))
    theirs = si.ilutp(A, backend="cpp", **params)
    ours = capi.Factor(lib, handle)
    check_factor(ours, theirs)
    same(ours.permutation(), np.asarray(theirs.perm, dtype=np.int64))
    assert ours.info().column_swaps == theirs.npivots
    check_solves(ours, theirs, dtype)
    return theirs.npivots


def test_ilutp_swaps_columns(lib):
    if not lib.lib.schurilu_has_itsol_methods():
        pytest.skip("built without the ITSOL methods")
    assert run_ilutp(lib, np.float64, "random", {"permtol": 1.0}) > 0


def hermitian(dtype, n=90, dominant=True, seed=8):
    rng = np.random.default_rng(seed)
    R = sp.random(n, n, density=0.05, random_state=rng, format="csr")
    if np.dtype(dtype).kind == "c":
        R = R + 1j * sp.random(n, n, density=0.05, random_state=rng, format="csr")
    H = R + R.conj().T
    if dominant:
        H = H + sp.diags(np.asarray(abs(H).sum(axis=1)).ravel() + 1.0)
    else:
        # Positive definite but not diagonally dominant: a shifted Gram matrix.
        G = sp.random(n, n, density=0.04, random_state=rng, format="csr")
        H = (G.T @ G + 0.5 * sp.eye(n)).astype(np.result_type(dtype, np.float64))
    H = H.astype(dtype).tocsr()
    H.sort_indices()
    H.sum_duplicates()
    return H


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("kind", ["grid", "dominant"])
def test_fsai0(lib, dtype, index, kind):
    A = sp.csr_matrix(matrices(dtype)["grid"]) if kind == "grid" else hermitian(dtype)
    if kind == "grid":
        A = ((A + A.conj().T) * 0.5).astype(dtype).tocsr()
        A.sort_indices()
    m = capi.Matrix(A, index)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_fsai0(C.byref(m.csr), 0, C.byref(handle)))
    ours = capi.Factor(lib, handle)
    theirs = si.fsai0(A, backend="cpp")
    ptr, idx, val = ours.part(capi.PART_L)
    L = theirs.L.tocsr()
    same(ptr, L.indptr.astype(np.int64))
    same(idx, L.indices.astype(np.int64))
    same(val, L.data)
    assert ours.info().nnz == theirs.nnz
    b = rhs(A.shape[0], dtype)
    same(ours.solve(b), theirs.solve(b))
    wide = np.result_type(dtype, np.float64)
    same(ours.solve(b, dtype=wide), theirs.solve(b.astype(wide)))


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsai0_unverified(lib, dtype):
    A = hermitian(dtype, dominant=False)
    m = capi.Matrix(A)
    handle = C.c_void_p()
    # Python verifies positive definiteness with LAPACK; the C library cannot.
    assert lib.lib.schurilu_fsai0(C.byref(m.csr), 0, C.byref(handle)) == 4
    assert b"assume_positive_definite" in lib.lib.schurilu_last_error()
    lib.check(lib.lib.schurilu_fsai0(C.byref(m.csr), 1, C.byref(handle)))
    ours = capi.Factor(lib, handle)
    theirs = si.fsai0(A, backend="cpp")
    same(ours.part(capi.PART_L)[2], theirs.L.data)
    b = rhs(A.shape[0], dtype)
    same(ours.solve(b), theirs.solve(b))


def test_fsai0_rejects(lib):
    A = hermitian(np.float64)
    B = A.tolil()
    B[0, 1] += 1.0
    B = B.tocsr()
    m = capi.Matrix(B)
    handle = C.c_void_p()
    assert lib.lib.schurilu_fsai0(C.byref(m.csr), 1, C.byref(handle)) == 3
    assert b"Hermitian" in lib.lib.schurilu_last_error()
    with pytest.raises(np.linalg.LinAlgError, match="Hermitian"):
        si.fsai0(B, backend="cpp")
    N = (-A).tocsr()
    m = capi.Matrix(N)
    assert lib.lib.schurilu_fsai0(C.byref(m.csr), 0, C.byref(handle)) == 3
    assert b"positive definite" in lib.lib.schurilu_last_error()


ARMS_OPTIONS = [
    {},
    {"scale": False},
    {"last_pivot": False},
    {"last_ordering": False, "pq_scan": "matlab"},
    {"nlev": 1, "bsize": 5, "droptol": 1e-4, "lfil": 40, "tol_dd": 0.3, "permtol": 0.5},
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", ["grid", "random"])
@pytest.mark.parametrize("params", ARMS_OPTIONS)
def test_arms(lib, dtype, name, params):
    if not lib.lib.schurilu_has_itsol_methods():
        pytest.skip("built without the ITSOL methods")
    A = matrices(dtype)[name]
    m = capi.Matrix(A)
    o = capi.ArmsOptions()
    lib.lib.schurilu_arms_options_init(C.byref(o))
    for key, value in params.items():
        if key == "droptol":
            o.droptol[:] = (value,) * 7
        elif key == "lfil":
            o.lfil[:] = (value,) * 7
        elif key == "pq_scan":
            o.pq_scan_c = int(value == "c")
        else:
            setattr(o, key, value)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_arms(C.byref(m.csr), C.byref(o), C.byref(handle)))
    ours = capi.Factor(lib, handle)
    theirs = si.arms(A, backend="cpp", **params)
    info = ours.info()
    assert info.nnz == theirs.nnz
    assert info.levels == theirs.nlev
    assert info.column_swaps == theirs.last.npivots
    b = rhs(A.shape[0], dtype)
    x = ours.solve(b)
    assert x.dtype == np.result_type(dtype, np.float64)
    same(x, theirs.solve(b))


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("scale", [True, False])
def test_arms_in_single_precision_krylov(lib, dtype, scale):
    """ARMS as a preconditioner in single precision, as Python's descriptor."""
    if not lib.lib.schurilu_has_itsol_methods():
        pytest.skip("built without the ITSOL methods")
    A = matrices(dtype)["grid"]
    theirs = si.arms(A, backend="cpp", scale=scale)
    b = exact_norm_rhs(A.shape[0], dtype)
    work = np.result_type(dtype, np.float32)
    history = []
    x_ref, info_ref = si.pcg(A, b, M=theirs, tol=1e-4, maxiter=50, callback=history.append, backend="cpp")
    assert x_ref.dtype == work
    m = capi.Matrix(A)
    o = capi.ArmsOptions()
    lib.lib.schurilu_arms_options_init(C.byref(o))
    o.scale = int(scale)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_arms(C.byref(m.csr), C.byref(o), C.byref(handle)))
    factor = capi.Factor(lib, handle)
    M = capi.make_op(lib, lib.lib.schurilu_op_from_factor, factor.handle, capi.DTYPES[np.dtype(work)],
                     keep=(factor,))
    x, info, hist, status = capi.krylov(lib, "pcg", operator_of(lib, A), M, b, dtype=work, tol=1e-4, maxiter=50)
    assert status == 0 and info == info_ref
    same(x, x_ref)
    assert hist == history


def test_arms_deep_hierarchy_small_stack(lib):
    """About 1100 levels apply in loops, so a 256 KiB thread stack suffices."""
    if not lib.lib.schurilu_has_itsol_methods():
        pytest.skip("built without the ITSOL methods")
    import threading

    n = 2200
    A = sp.diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    A.sort_indices()
    m = capi.Matrix(A)
    o = capi.ArmsOptions()
    lib.lib.schurilu_arms_options_init(C.byref(o))
    o.nlev, o.bsize, o.tol_dd, o.scale = 10**6, 1, 1.0, 0
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_arms(C.byref(m.csr), C.byref(o), C.byref(handle)))
    ours = capi.Factor(lib, handle)
    assert ours.info().levels > 1000
    theirs = si.arms(A, backend="cpp", nlev=10**6, bsize=1, tol_dd=1.0, scale=False)
    assert ours.info().levels == theirs.nlev
    b = np.arange(1.0, n + 1)
    out = {}
    old = threading.stack_size(256 * 1024)
    try:
        thread = threading.Thread(target=lambda: out.update(x=ours.solve(b)))
        thread.start()
        thread.join()
    finally:
        threading.stack_size(old)
    same(out["x"], theirs.solve(b))


def test_arms_rejects(lib):
    if not lib.lib.schurilu_has_itsol_methods():
        pytest.skip("built without the ITSOL methods")
    A = matrices(np.float64)["random"].tolil()
    A[3, :] = 0
    A = A.tocsr()
    m = capi.Matrix(A)
    handle = C.c_void_p()
    assert lib.lib.schurilu_arms(C.byref(m.csr), None, C.byref(handle)) == 1
    assert b"zero row (row 3)" in lib.lib.schurilu_last_error()
    with pytest.raises(ValueError, match="zero row"):
        si.arms(A, backend="cpp")


def partial_pair(lib, dtype, nb_from_end=30):
    """A partial ILUT computed by both implementations."""
    A = matrices(dtype)["grid"]
    nb = A.shape[0] - nb_from_end
    m = capi.Matrix(A)
    o = capi.IlutOptions()
    lib.lib.schurilu_ilut_options_init(C.byref(o))
    o.nb = nb
    o.droptol[:] = (1e-3, 1e-3, 1e-4)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_ilut(C.byref(m.csr), C.byref(o), C.byref(handle)))
    theirs = si.ilut(A, nB=nb, droptol=(1e-3, 1e-3, 1e-4), backend="cpp")
    return capi.Factor(lib, handle), theirs, m


def rhs(n, dtype, seed=5):
    rng = np.random.default_rng(seed)
    b = rng.standard_normal(n)
    if np.dtype(dtype).kind == "c":
        b = b + 1j * rng.standard_normal(n)
    return b.astype(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("permute", [False, True])
def test_two_level_ilu_solver(lib, dtype, permute):
    ours, theirs, _ = partial_pair(lib, dtype)
    # The Schur complement solver: ILUT of S, from each implementation.
    ptr, idx, val = ours.part(capi.PART_S)
    S = capi.Matrix(sp.csr_matrix((val, idx, ptr), shape=theirs.S.shape))
    s_handle = C.c_void_p()
    lib.check(lib.lib.schurilu_ilut(C.byref(S.csr), None, C.byref(s_handle)))
    s_ours = capi.Factor(lib, s_handle)
    s_theirs = si.ilut(theirs.S, backend="cpp")
    inner = capi.make_op(lib, lib.lib.schurilu_op_from_factor, s_ours.handle, 0)
    op = capi.make_op(lib, lib.lib.schurilu_op_two_level, ours.handle, inner.handle, 0)
    n = theirs.n
    if permute:
        p = np.random.default_rng(1).permutation(n).astype(np.int64)
        op = capi.make_op(lib, lib.lib.schurilu_op_permuted, p.ctypes.data_as(C.c_void_p),
                          p.ctypes.data_as(C.c_void_p), op.handle, 0, keep=(p,))
        reference = theirs.with_schur_solver(s_theirs, p=p)
    else:
        reference = theirs.with_schur_solver(s_theirs)
    b = rhs(n, dtype)
    assert op.shape() == (n, np.dtype(dtype))
    same(op(b), reference.solve(b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_two_level_matrix_solvers(lib, dtype):
    ours, theirs, _ = partial_pair(lib, dtype)
    n, m = theirs.n, theirs.n - theirs.nB
    b = rhs(n, dtype)

    # A sparse matrix, stored with unsorted rows.
    S = theirs.S.tocsr().copy()
    S.indices = S.indices.copy()
    S.data = S.data.copy()
    for i in range(m):
        lo, hi = S.indptr[i], S.indptr[i + 1]
        S.indices[lo:hi] = S.indices[lo:hi][::-1]
        S.data[lo:hi] = S.data[lo:hi][::-1]
    S.has_sorted_indices = False
    Sm = capi.Matrix(S)
    inner = capi.make_op(lib, lib.lib.schurilu_op_from_csr, C.byref(Sm.csr), 0, keep=(Sm,))
    op = capi.make_op(lib, lib.lib.schurilu_op_two_level, ours.handle, inner.handle, 0)
    same(op(b), theirs.with_schur_solver(S).solve(b))

    # A dense matrix, including one of a wider type than the factors.
    for dense_dtype in {np.dtype(dtype), np.dtype(np.complex128)}:
        D = np.random.default_rng(2).standard_normal((m, m)).astype(dense_dtype) / m
        inner = capi.make_op(lib, lib.lib.schurilu_op_from_dense, m, capi.DTYPES[np.dtype(dense_dtype)],
                             D.ctypes.data_as(C.c_void_p), 0)
        op = capi.make_op(lib, lib.lib.schurilu_op_two_level, ours.handle, inner.handle, 0)
        reference = theirs.with_schur_solver(D)
        assert op.shape()[1] == reference.dtype
        same(op(b), reference.solve(b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_two_level_callback(lib, dtype):
    ours, theirs, _ = partial_pair(lib, dtype)
    n, m = theirs.n, theirs.n - theirs.nB
    dtype = np.dtype(dtype)
    weights = np.linspace(0.5, 2.0, m).astype(dtype)
    calls = []

    @capi.CALLBACK
    def scale(ctx, x, y):
        xs = np.ctypeslib.as_array(C.cast(x, C.POINTER(C.c_char)), shape=(m * dtype.itemsize,))
        ys = np.ctypeslib.as_array(C.cast(y, C.POINTER(C.c_char)), shape=(m * dtype.itemsize,))
        ys.view(dtype)[:] = weights * xs.view(dtype)
        calls.append(1)
        return 0

    released = []

    @capi.RELEASE
    def release(ctx):
        released.append(ctx)

    inner = capi.make_op(lib, lib.lib.schurilu_op_from_callback, m, capi.DTYPES[dtype], scale, 42,
                         release, 0, keep=(scale, release))
    op = capi.make_op(lib, lib.lib.schurilu_op_two_level, ours.handle, inner.handle, 0)
    b = rhs(n, dtype)
    same(op(b), theirs.with_schur_solver(lambda x: weights * x).solve(b))
    assert calls
    # The callback is released once no operator uses it.
    del inner
    assert not released
    keep = op.keep
    del op
    assert released == [42]
    del keep

    @capi.CALLBACK
    def failing(ctx, x, y):
        return 1

    inner = capi.make_op(lib, lib.lib.schurilu_op_from_callback, m, capi.DTYPES[dtype], failing, None,
                         capi.RELEASE(), 0, keep=(failing,))
    op = capi.make_op(lib, lib.lib.schurilu_op_two_level, ours.handle, inner.handle, 0)
    y = np.empty(n, dtype=dtype)
    status = lib.lib.schurilu_op_apply(op.handle, b.ctypes.data_as(C.c_void_p), y.ctypes.data_as(C.c_void_p))
    assert status == 5 and b"callback" in lib.lib.schurilu_last_error()


def test_two_level_rejects(lib):
    ours, theirs, _ = partial_pair(lib, np.float64)
    wrong = capi.make_op(lib, lib.lib.schurilu_op_identity, 7, 2)
    handle = C.c_void_p()
    assert lib.lib.schurilu_op_two_level(ours.handle, wrong.handle, 0, C.byref(handle)) == 1
    complete = capi.Matrix(matrices(np.float64)["grid"])
    c_handle = C.c_void_p()
    lib.check(lib.lib.schurilu_ilut(C.byref(complete.csr), None, C.byref(c_handle)))
    full = capi.Factor(lib, c_handle)
    right = capi.make_op(lib, lib.lib.schurilu_op_identity, 0, 2)
    assert lib.lib.schurilu_op_two_level(full.handle, right.handle, 0, C.byref(handle)) == 1
    # A complex solver cannot act inside a real two-level operator.
    m = theirs.n - theirs.nB
    D = np.eye(m, dtype=np.complex128)
    inner = capi.make_op(lib, lib.lib.schurilu_op_from_dense, m, 4, D.ctypes.data_as(C.c_void_p), 0)
    assert lib.lib.schurilu_op_two_level(ours.handle, inner.handle, 2, C.byref(handle)) == 4


@pytest.mark.parametrize("dtype", DTYPES)
def test_noncanonical_input(lib, dtype):
    """Unsorted rows and duplicates are canonicalized as in Python."""
    A = matrices(dtype)["random"].tocoo()
    rng = np.random.default_rng(4)
    order = rng.permutation(A.nnz)
    extra = rng.choice(A.nnz, size=40, replace=False)
    third = 1.0 / 3.0 if np.dtype(dtype).kind == "f" else (1.0 - 1.0j) / 3.0
    rows = np.concatenate([A.row[order], A.row[extra]])
    cols = np.concatenate([A.col[order], A.col[extra]])
    vals = np.concatenate([A.data[order], (A.data[extra] * third).astype(dtype)])
    B = sp.coo_matrix((vals, (rows, cols)), shape=A.shape)
    # Build CSR without summing duplicates: rows grouped, order within kept.
    by_row = np.argsort(rows, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=A.shape[0]))])
    M = sp.csr_matrix((vals[by_row], cols[by_row], ptr), shape=A.shape)
    assert not M.has_canonical_format
    m = capi.Matrix(M)
    handle = C.c_void_p()
    lib.check(lib.lib.schurilu_ilut(C.byref(m.csr), None, C.byref(handle)))
    ours = capi.Factor(lib, handle)
    theirs = si.ilut(M, backend="cpp")
    check_factor(ours, theirs)
    check_solves(ours, theirs, dtype)
    del B


def operator_of(lib, A):
    m = capi.Matrix(A)
    return capi.make_op(lib, lib.lib.schurilu_op_from_csr, C.byref(m.csr), 0, keep=(m,))


def ilu_operator(lib, A, **kw):
    m = capi.Matrix(A)
    handle = C.c_void_p()
    o = capi.IlutOptions()
    lib.lib.schurilu_ilut_options_init(C.byref(o))
    for key, value in kw.items():
        if key == "droptol":
            o.droptol[:] = (value,) * 3
        else:
            setattr(o, key, value)
    lib.check(lib.lib.schurilu_ilut(C.byref(m.csr), C.byref(o), C.byref(handle)))
    factor = capi.Factor(lib, handle)
    return capi.make_op(lib, lib.lib.schurilu_op_from_factor, factor.handle, 0, keep=(factor,))


def python_solve(solver, A, b, M, **kw):
    history = []
    fn = si.fgmres if solver == "fgmres" else si.pcg
    x, info = fn(A, b, M=M, callback=history.append, backend="cpp", **kw)
    return x, info, history


def exact_norm_rhs(n, dtype):
    """A right-hand side whose 2-norm every summation order computes exactly."""
    b = np.zeros(n, dtype=dtype)
    b[0], b[n // 2] = 3, 4
    return b


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
def test_krylov_exact(lib, dtype, solver):
    A = matrices(dtype)["grid"]
    if solver == "pcg":
        A = ((A + A.conj().T) * 0.5).astype(dtype).tocsr()
        A.sort_indices()
    theirs_M = si.ilut(A, droptol=1e-2, backend="cpp")
    b = exact_norm_rhs(A.shape[0], dtype)
    tol = 1e-8 if np.finfo(dtype).bits == 64 else 1e-4
    x_ref, info_ref, hist_ref = python_solve(solver, A, b, theirs_M, tol=tol)
    work = x_ref.dtype   # fgmres works in complex128 for complex data
    x, info, hist, status = capi.krylov(lib, solver, operator_of(lib, A), ilu_operator(lib, A, droptol=1e-2),
                                        b, dtype=work, tol=tol)
    assert status == 0
    assert info == info_ref == 0
    same(x, x_ref)
    assert hist == hist_ref


@pytest.mark.parametrize("dtype", DTYPES)
def test_fgmres_generic_rhs(lib, dtype):
    """With a generic b, only the threshold may differ in its last bit."""
    A = matrices(dtype)["random"]
    b = rhs(A.shape[0], dtype)
    x_ref, info_ref, hist_ref = python_solve("fgmres", A, b, None, tol=1e-6, restart=10, maxiter=200)
    x, info, hist, status = capi.krylov(lib, "fgmres", operator_of(lib, A), None, b, dtype=x_ref.dtype,
                                        tol=1e-6, restart=10, maxiter=200)
    assert status == 0 and info == info_ref
    same(x, x_ref)
    assert hist == hist_ref


RESCALED = [  # (dtype, log2 scale, which rescaling Python applies)
    (np.float64, -600, "lift"), (np.complex128, -600, "lift"), (np.float32, -140, "lift"),
    (np.float64, 1010, "shift"), (np.complex128, 1010, "shift"), (np.float32, 110, "shift"),
]


@pytest.mark.parametrize("dtype,power,kind", RESCALED)
@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
def test_krylov_rescaled_matrices(lib, dtype, power, kind, solver):
    """Matrices with extreme entries are rescaled exactly as in Python."""
    from schurilu.krylov._common import iteration_matrix, lift_matrix
    scale = 2.0**power
    A = matrices(np.float64)["grid"]
    if solver == "pcg":
        A = ((A + A.T) * 0.5).tocsr()
    A = (A * scale).astype(dtype).tocsr()
    A.sort_indices()
    if kind == "shift":
        assert iteration_matrix(A, A.dtype)[1] > 0
    else:
        assert lift_matrix(A, A.dtype, 0, x=np.zeros(A.shape[0]))[1] < 0
    b = exact_norm_rhs(A.shape[0], dtype) * (scale if scale < 1 else 1)
    tol = 1e-8 if np.finfo(dtype).bits == 64 else 1e-4
    x_ref, info_ref, hist_ref = python_solve(solver, A, b, None, tol=tol, **({"restart": 30} if solver == "fgmres" else {}))
    x, info, hist, status = capi.krylov(lib, solver, operator_of(lib, A), None, b, dtype=x_ref.dtype, tol=tol,
                                        **({"restart": 30} if solver == "fgmres" else {}))
    assert status == 0 and info == info_ref
    same(x, x_ref)
    assert hist == hist_ref


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
@pytest.mark.parametrize("rhs_kind", ["zero", "generic"])
def test_krylov_initial_guess(lib, dtype, solver, rhs_kind):
    """A nonzero x0, including b = 0 (Python's tiny-rhs lifting)."""
    A = matrices(np.float64)["grid"]
    A = ((A + A.T) * 0.5).astype(dtype).tocsr()
    A.sort_indices()
    n = A.shape[0]
    rng = np.random.default_rng(12)
    x0 = rng.standard_normal(n).astype(dtype)
    b = np.zeros(n, dtype=dtype) if rhs_kind == "zero" else rhs(n, dtype)
    kw = dict(tol=1e-5, atol=1e-6, maxiter=60)
    if solver == "fgmres":
        kw["restart"] = 12
    history = []
    fn = si.fgmres if solver == "fgmres" else si.pcg
    x_ref, info_ref = fn(A, b, x0=x0, callback=history.append, backend="cpp", **kw)
    x, info, hist, status = capi.krylov(lib, solver, operator_of(lib, A), None, b, x0=x0, dtype=x_ref.dtype, **kw)
    assert status == 0 and info == info_ref
    same(x, x_ref)
    assert hist == history


def test_krylov_stagnation(lib):
    """1000 iterations short of an unreachable tolerance stay bitwise equal."""
    A = matrices(np.float32)["grid"]
    M = si.ilut(A, droptol=1e-2, backend="cpp")
    b = exact_norm_rhs(A.shape[0], np.float32)
    x_ref, info_ref, hist_ref = python_solve("fgmres", A, b, M, tol=1e-8)
    x, info, hist, status = capi.krylov(lib, "fgmres", operator_of(lib, A), ilu_operator(lib, A, droptol=1e-2), b,
                                        tol=1e-8)
    assert status == 0 and info == info_ref == 1000
    same(x, x_ref)
    assert hist == hist_ref


def test_krylov_dense_and_callback_operators(lib):
    A = matrices(np.float32)["random"]
    D = A.toarray()
    b = exact_norm_rhs(A.shape[0], np.float32)
    x_ref, info_ref, hist_ref = python_solve("fgmres", D, b, None, tol=1e-5)
    dense = capi.make_op(lib, lib.lib.schurilu_op_from_dense, D.shape[0], 1, D.ctypes.data_as(C.c_void_p), 0)
    x, info, hist, status = capi.krylov(lib, "fgmres", dense, None, b, tol=1e-5)
    assert status == 0 and info == info_ref
    same(x, x_ref)
    assert hist == hist_ref

    # A callable A in single precision: Python verifies residuals by calling
    # it on the rounded iterate and widening the result.
    n = A.shape[0]

    def matvec(v):
        return np.asarray(A @ v, dtype=np.float32)

    @capi.CALLBACK
    def apply(ctx, x, y):
        xs = np.ctypeslib.as_array(C.cast(x, C.POINTER(C.c_float)), shape=(n,))
        ys = np.ctypeslib.as_array(C.cast(y, C.POINTER(C.c_float)), shape=(n,))
        ys[:] = matvec(xs.copy())
        return 0

    x_ref, info_ref, hist_ref = python_solve("fgmres", matvec, b, None, tol=1e-5)
    op = capi.make_op(lib, lib.lib.schurilu_op_from_callback, n, 1, apply, None, capi.RELEASE(), 0,
                      keep=(apply,))
    x, info, hist, status = capi.krylov(lib, "fgmres", op, None, b, tol=1e-5)
    assert status == 0 and info == info_ref
    same(x, x_ref)
    assert hist == hist_ref


def test_krylov_failures(lib):
    A = matrices(np.float64)["grid"]
    n = A.shape[0]

    @capi.CALLBACK
    def failing(ctx, x, y):
        return 1

    M = capi.make_op(lib, lib.lib.schurilu_op_from_callback, n, 2, failing, None, capi.RELEASE(), 0,
                     keep=(failing,))
    b = exact_norm_rhs(n, np.float64)
    _, _, _, status = capi.krylov(lib, "fgmres", operator_of(lib, A), M, b)
    assert status == 5
    bad = b.copy()
    bad[0] = np.nan
    _, _, _, status = capi.krylov(lib, "pcg", operator_of(lib, A), None, bad)
    assert status == 1 and b"b contains NaN" in lib.lib.schurilu_last_error()
    _, _, _, status = capi.krylov(lib, "fgmres", operator_of(lib, A), None, b, restart=0)
    assert status == 1
    # Breakdown on an indefinite matrix: PCG reports -k, as in Python.
    N = (-A).tocsr()
    x_ref, info_ref, _ = python_solve("pcg", N, b, None)
    x, info, _, status = capi.krylov(lib, "pcg", operator_of(lib, N), None, b)
    assert status == 0 and info == info_ref < 0
    same(x, x_ref)


def ptr(a):
    return a.ctypes.data_as(C.c_void_p)


def order_graphs():
    rng = np.random.default_rng(3)
    grid = fd3d(9, 8, 4)
    rand = sp.random(150, 150, density=0.03, random_state=rng, format="csr") + sp.eye(150)
    # One dense row and column exercise AMD's deferred rows.
    dense = sp.lil_matrix(fd3d(12, 12, 1))
    dense[5, :] = 1.0
    dense[:, 7] = 1.0
    blocks = sp.block_diag([fd3d(4, 4, 1), fd3d(3, 5, 1)]).tocsr()  # disconnected
    return {"grid": grid.tocsr(), "random": rand.tocsr(), "dense": dense.tocsr(), "blocks": blocks}


@pytest.mark.parametrize("name", list(order_graphs()))
@pytest.mark.parametrize("itype", [np.int32, np.int64])
def test_orderings(lib, name, itype):
    from schurilu.reordering import amd, nested_dissection, rcm
    A = order_graphs()[name]
    n = A.shape[0]
    m = capi.Matrix(A, index=itype)
    perm = np.empty(n, dtype=np.int64)
    lib.check(lib.lib.schurilu_order_rcm(C.byref(m.csr), ptr(perm)))
    np.testing.assert_array_equal(perm, rcm(A, backend="cpp"))
    for dense in (10.0, 0.5, -3.0, 1e9):
        lib.check(lib.lib.schurilu_order_amd(C.byref(m.csr), dense, ptr(perm)))
        np.testing.assert_array_equal(perm, amd(A, dense, backend="cpp"))
    for leaf in (256, 8, 1):
        lib.check(lib.lib.schurilu_order_nd(C.byref(m.csr), leaf, ptr(perm)))
        np.testing.assert_array_equal(perm, nested_dissection(A, leaf, backend="cpp"))


def test_orderings_use_only_the_pattern(lib):
    from schurilu.reordering import rcm
    A = order_graphs()["random"]
    m = capi.Matrix(A)
    m.csr.data = None
    perm = np.empty(A.shape[0], dtype=np.int64)
    lib.check(lib.lib.schurilu_order_rcm(C.byref(m.csr), ptr(perm)))
    np.testing.assert_array_equal(perm, rcm(A, backend="cpp"))
    # Unsorted rows with duplicates give the graph of their canonical form.
    coo = A.tocoo()
    order = np.random.default_rng(1).permutation(coo.nnz)
    rows = np.concatenate([coo.row[order], coo.row[:20]])
    cols = np.concatenate([coo.col[order], coo.col[:20]])
    idx = np.argsort(rows, kind="stable")
    indptr = np.searchsorted(rows[idx], np.arange(A.shape[0] + 1)).astype(np.int64)
    indices = np.ascontiguousarray(cols[idx], dtype=np.int64)
    raw = capi.Csr(A.shape[0], A.shape[0], capi.INT64, 2, indptr.ctypes.data, indices.ctypes.data, None)
    lib.check(lib.lib.schurilu_order_rcm(C.byref(raw), ptr(perm)))
    np.testing.assert_array_equal(perm, rcm(A, backend="cpp"))


@pytest.mark.parametrize("dtype", DTYPES)
def test_ddpq(lib, dtype):
    from schurilu.reordering import ddpq
    mats = matrices(dtype)
    huge = mats["random"].astype(dtype).tolil()
    huge[3, 4] = np.finfo(np.float32 if np.finfo(dtype).bits == 32 else np.float64).max / 2
    with_zero = mats["grid"].astype(dtype).tolil()
    with_zero[2, 2] = 0
    cases = [mats["grid"], mats["random"], huge.tocsr(), with_zero.tocsr()]
    for A in cases:
        A = sp.csr_matrix(A)
        n = A.shape[0]
        m = capi.Matrix(A)
        for tol in (0.1, 0.0, 0.7, 1.0):
            for scan in ("matlab", "c"):
                p = np.empty(n, dtype=np.int64)
                q = np.empty(n, dtype=np.int64)
                nb = C.c_int64()
                lib.check(lib.lib.schurilu_ddpq(C.byref(m.csr), tol, scan == "c", ptr(p), ptr(q), C.byref(nb)))
                rp, rq, rnb = ddpq(A, tol, scan=scan, backend="cpp")
                np.testing.assert_array_equal(p, rp)
                np.testing.assert_array_equal(q, rq)
                assert nb.value == rnb


@pytest.mark.parametrize("name", ["grid", "random", "blocks"])
def test_partitions(lib, name):
    from schurilu.reordering import kway_partition, multilevel_partition_kway
    A = order_graphs()[name]
    n = A.shape[0]
    m = capi.Matrix(A)
    o = capi.PartitionOptions()
    settings = [dict(), dict(method=0, seed=7), dict(method=1, ufactor=5.0, niter=3, ncuts=2),
                dict(contig=1, seed=2**63 + 5)]
    names = {-1: "auto", 0: "kway", 1: "recursive"}
    for k in (1, 2, 3, 8, 16):
        for setting in settings:
            lib.lib.schurilu_partition_options_init(C.byref(o))
            for key, value in setting.items():
                setattr(o, key, value)
            part = np.empty(n, dtype=np.int64)
            lib.check(lib.lib.schurilu_kway_partition(C.byref(m.csr), k, C.byref(o), ptr(part)))
            kw = {key: (names[v] if key == "method" else bool(v) if key == "contig" else v)
                  for key, v in setting.items()}
            np.testing.assert_array_equal(part, kway_partition(A, k, **kw))
            if k < 2:
                continue
            for nlev, minsep in ((2, 16), (4, 0), (1, 5)):
                perm = np.empty(n, dtype=np.int64)
                lev = np.empty(nlev + 1, dtype=np.int64)
                dom = np.empty(1 + k * (nlev - 1), dtype=np.int64)
                levels, ndom = C.c_int64(), C.c_int64()
                lib.check(lib.lib.schurilu_multilevel_kway(
                    C.byref(m.csr), nlev, k, minsep, C.byref(o), ptr(perm), ptr(lev), C.byref(levels),
                    ptr(dom), C.byref(ndom)))
                rp, rlev, rnlev, rdom = multilevel_partition_kway(A, nlev, k, minsep, return_domains=True, **kw)
                np.testing.assert_array_equal(perm, rp)
                assert levels.value == rnlev
                np.testing.assert_array_equal(lev[:rnlev + 1], rlev)
                np.testing.assert_array_equal(dom[:ndom.value], rdom)


def test_ordering_rejects(lib):
    A = order_graphs()["grid"]
    m = capi.Matrix(A)
    perm = np.empty(A.shape[0], dtype=np.int64)
    assert lib.lib.schurilu_order_amd(C.byref(m.csr), float("nan"), ptr(perm)) == 1
    assert lib.lib.schurilu_order_nd(C.byref(m.csr), 0, ptr(perm)) == 1
    assert lib.lib.schurilu_ddpq(C.byref(m.csr), 1.5, 0, ptr(perm), ptr(perm), None) == 1
    assert lib.lib.schurilu_kway_partition(C.byref(m.csr), 0, None, ptr(perm)) == 1
    o = capi.PartitionOptions()
    lib.lib.schurilu_partition_options_init(C.byref(o))
    o.ufactor = -1
    assert lib.lib.schurilu_kway_partition(C.byref(m.csr), 4, C.byref(o), ptr(perm)) == 1
    assert lib.lib.schurilu_multilevel_kway(C.byref(m.csr), 2, 1, 16, None, ptr(perm), ptr(perm), None,
                                            None, None) == 1
    rect = capi.Matrix(sp.random(4, 5, density=0.5, format="csr"))
    assert lib.lib.schurilu_order_rcm(C.byref(rect.csr), ptr(perm)) == 1


def test_rejects_bad_input(lib):
    A = sp.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0]]))
    m = capi.Matrix(A)
    m.indices[0] = 5
    handle = C.c_void_p()
    status = lib.lib.schurilu_ilut(C.byref(m.csr), None, C.byref(handle))
    assert status == 1
    assert b"out of range" in lib.lib.schurilu_last_error()
    m = capi.Matrix(A)
    m.data[0] = np.nan
    assert lib.lib.schurilu_ilut(C.byref(m.csr), None, C.byref(handle)) == 1
    assert not handle.value
    m = capi.Matrix(A)
    m.indptr[1] = 3
    m.indptr[2] = 2
    assert lib.lib.schurilu_ilut(C.byref(m.csr), None, C.byref(handle)) == 1
