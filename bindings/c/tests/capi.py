"""ctypes access to libschurilu for the parity tests.

The library is found through SCHURILU_CAPI_LIB or in build/capi, where
`cmake -S bindings/c -B build/capi && cmake --build build/capi`
puts it.
"""

from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

OK = 0
DTYPES = {np.dtype(np.float32): 1, np.dtype(np.float64): 2,
          np.dtype(np.complex64): 3, np.dtype(np.complex128): 4}
NUMPY = {v: k for k, v in DTYPES.items()}
INT32, INT64 = 1, 2
PART_L, PART_U, PART_S, PART_E, PART_F = 1, 2, 3, 4, 5


class Csr(C.Structure):
    _fields_ = [("nrows", C.c_int64), ("ncols", C.c_int64), ("itype", C.c_int32),
                ("dtype", C.c_int32), ("indptr", C.c_void_p), ("indices", C.c_void_p),
                ("data", C.c_void_p)]


class FactorInfo(C.Structure):
    _fields_ = [("kind", C.c_int32), ("dtype", C.c_int32), ("n", C.c_int64), ("nb", C.c_int64),
                ("nnz", C.c_int64), ("pivots_replaced", C.c_int64),
                ("first_pivot_replaced", C.c_int64), ("column_swaps", C.c_int64),
                ("levels", C.c_int64)]


CALLBACK = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_void_p)
RELEASE = C.CFUNCTYPE(None, C.c_void_p)


PROGRESS = C.CFUNCTYPE(None, C.c_void_p, C.c_double)


class KrylovOptions(C.Structure):
    _fields_ = [("tol", C.c_double), ("atol", C.c_double), ("maxiter", C.c_int64),
                ("restart", C.c_int64), ("progress", PROGRESS), ("progress_ctx", C.c_void_p)]


class PartitionOptions(C.Structure):
    _fields_ = [("method", C.c_int32), ("ufactor", C.c_double), ("niter", C.c_int64),
                ("ncuts", C.c_int64), ("seed", C.c_uint64), ("contig", C.c_int32)]


class ArmsOptions(C.Structure):
    _fields_ = [("nlev", C.c_int64), ("droptol", C.c_double * 7), ("lfil", C.c_int64 * 7),
                ("tol_dd", C.c_double), ("bsize", C.c_int64), ("permtol", C.c_double),
                ("scale", C.c_int32), ("last_ordering", C.c_int32), ("last_pivot", C.c_int32),
                ("pq_scan_c", C.c_int32)]


class IlutpOptions(C.Structure):
    _fields_ = [("droptol", C.c_double * 2), ("lfil", C.c_int64 * 2),
                ("permtol", C.c_double), ("mband", C.c_int64)]


class IlutOptions(C.Structure):
    _fields_ = [("nb", C.c_int64), ("droptol", C.c_double * 3), ("lfil", C.c_int64 * 3),
                ("modified", C.c_int32), ("drop_fill", C.c_int32), ("drop_row", C.c_int32),
                ("row_scale", C.c_int32), ("drop_lower", C.c_int32), ("reserved", C.c_int32)]


def library_path() -> Path | None:
    if os.environ.get("SCHURILU_CAPI_LIB"):
        return Path(os.environ["SCHURILU_CAPI_LIB"])
    name = {"darwin": "libschurilu.dylib", "win32": "schurilu.dll"}.get(sys.platform, "libschurilu.so")
    for folder in (ROOT / "build" / "capi", ROOT / "build" / "capi" / "Release"):
        if (folder / name).exists():
            return folder / name
    return None


class Library:
    def __init__(self, path: Path):
        lib = self.lib = C.CDLL(str(path))
        P = C.c_void_p
        sigs = {
            "schurilu_abi_version": ([], C.c_int32),
            "schurilu_last_error": ([], C.c_char_p),
            "schurilu_set_complex_contraction": ([C.c_int32, C.c_int32], C.c_int32),
            "schurilu_ilu0": ([C.POINTER(Csr), C.c_int64, C.c_int32, C.POINTER(P)], C.c_int32),
            "schurilu_iluk": ([C.POINTER(Csr), C.c_int64, C.POINTER(C.c_int64), C.c_int32,
                               C.POINTER(P)], C.c_int32),
            "schurilu_ilut_options_init": ([C.POINTER(IlutOptions)], None),
            "schurilu_ilut": ([C.POINTER(Csr), C.POINTER(IlutOptions), C.POINTER(P)], C.c_int32),
            "schurilu_ilutp_options_init": ([C.POINTER(IlutpOptions)], None),
            "schurilu_ilutp": ([C.POINTER(Csr), C.POINTER(IlutpOptions), C.POINTER(P)], C.c_int32),
            "schurilu_has_itsol_methods": ([], C.c_int32),
            "schurilu_factor_get_permutation": ([P, C.POINTER(C.POINTER(C.c_int64)),
                                                 C.POINTER(C.c_int64)], C.c_int32),
            "schurilu_op_identity": ([C.c_int64, C.c_int32, C.POINTER(P)], C.c_int32),
            "schurilu_op_from_csr": ([C.POINTER(Csr), C.c_int32, C.POINTER(P)], C.c_int32),
            "schurilu_op_from_dense": ([C.c_int64, C.c_int32, P, C.c_int32, C.POINTER(P)], C.c_int32),
            "schurilu_op_from_callback": ([C.c_int64, C.c_int32, CALLBACK, P, RELEASE,
                                           C.c_int32, C.POINTER(P)], C.c_int32),
            "schurilu_op_permuted": ([P, P, P, C.c_int32, C.POINTER(P)], C.c_int32),
            "schurilu_op_two_level": ([P, P, C.c_int32, C.POINTER(P)], C.c_int32),
            "schurilu_fsai0": ([C.POINTER(Csr), C.c_int32, C.POINTER(P)], C.c_int32),
            "schurilu_arms_options_init": ([C.POINTER(ArmsOptions)], None),
            "schurilu_arms": ([C.POINTER(Csr), C.POINTER(ArmsOptions), C.POINTER(P)], C.c_int32),
            "schurilu_order_rcm": ([P, P], C.c_int32),
            "schurilu_order_amd": ([P, C.c_double, P], C.c_int32),
            "schurilu_order_nd": ([P, C.c_int64, P], C.c_int32),
            "schurilu_ddpq": ([P, C.c_double, C.c_int32, P, P, C.POINTER(C.c_int64)], C.c_int32),
            "schurilu_partition_options_init": ([C.POINTER(PartitionOptions)], None),
            "schurilu_kway_partition": ([P, C.c_int64, C.POINTER(PartitionOptions), P], C.c_int32),
            "schurilu_multilevel_kway": ([P, C.c_int64, C.c_int64, C.c_int64, C.POINTER(PartitionOptions),
                                          P, P, C.POINTER(C.c_int64), P, C.POINTER(C.c_int64)], C.c_int32),
            "schurilu_krylov_options_init": ([C.POINTER(KrylovOptions)], None),
            "schurilu_fgmres": ([P, P, C.c_int32, P, P, C.POINTER(KrylovOptions), C.POINTER(C.c_int64)],
                                C.c_int32),
            "schurilu_pcg": ([P, P, C.c_int32, P, P, C.POINTER(KrylovOptions), C.POINTER(C.c_int64)],
                             C.c_int32),
            "schurilu_iluc": ([C.POINTER(Csr), C.c_double, C.c_int64, C.c_int32, C.c_int32,
                               C.POINTER(P)], C.c_int32),
            "schurilu_factor_free": ([P], None),
            "schurilu_factor_get_info": ([P, C.POINTER(FactorInfo)], C.c_int32),
            "schurilu_factor_get_csr": ([P, C.c_int32, C.POINTER(Csr)], C.c_int32),
            "schurilu_factor_get_diagonal": ([P, C.POINTER(P), C.POINTER(C.c_int64)], C.c_int32),
            "schurilu_op_from_factor": ([P, C.c_int32, C.POINTER(P)], C.c_int32),
            "schurilu_op_free": ([P], None),
            "schurilu_op_apply": ([P, P, P], C.c_int32),
        }
        for name, (args, res) in sigs.items():
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = res

    def check(self, status):
        if status != OK:
            raise RuntimeError(f"status {status}: {self.lib.schurilu_last_error().decode()}")


class Matrix:
    """Keep a SciPy CSR matrix's arrays alive while C borrows them."""

    def __init__(self, A, index=np.int64):
        A = A.tocsr()
        self.indptr = np.ascontiguousarray(A.indptr, dtype=index)
        self.indices = np.ascontiguousarray(A.indices, dtype=index)
        self.data = np.ascontiguousarray(A.data)
        self.csr = Csr(A.shape[0], A.shape[1], INT32 if index == np.int32 else INT64,
                       DTYPES[self.data.dtype], self.indptr.ctypes.data,
                       self.indices.ctypes.data, self.data.ctypes.data)


def view_to_scipy(view: Csr):
    from scipy.sparse import csr_matrix

    dtype = NUMPY[view.dtype]
    ptr = np.ctypeslib.as_array(C.cast(view.indptr, C.POINTER(C.c_int64)), (view.nrows + 1,)).copy()
    nnz = int(ptr[-1])
    idx = (np.ctypeslib.as_array(C.cast(view.indices, C.POINTER(C.c_int64)), (nnz,)).copy()
           if nnz else np.zeros(0, np.int64))
    raw = C.cast(view.data, C.POINTER(C.c_char))
    val = (np.frombuffer(C.string_at(raw, nnz * dtype.itemsize), dtype=dtype).copy()
           if nnz else np.zeros(0, dtype))
    return ptr, idx, val


class Factor:
    def __init__(self, lib: Library, handle):
        self.lib, self.handle = lib, handle

    def __del__(self):
        self.lib.lib.schurilu_factor_free(self.handle)

    def info(self) -> FactorInfo:
        info = FactorInfo()
        self.lib.check(self.lib.lib.schurilu_factor_get_info(self.handle, C.byref(info)))
        return info

    def part(self, which):
        view = Csr()
        self.lib.check(self.lib.lib.schurilu_factor_get_csr(self.handle, which, C.byref(view)))
        return view_to_scipy(view)

    def diagonal(self):
        values, length = C.c_void_p(), C.c_int64()
        self.lib.check(self.lib.lib.schurilu_factor_get_diagonal(
            self.handle, C.byref(values), C.byref(length)))
        dtype = NUMPY[self.info().dtype]
        return np.frombuffer(C.string_at(values, length.value * dtype.itemsize), dtype=dtype).copy()

    def permutation(self):
        perm, length = C.POINTER(C.c_int64)(), C.c_int64()
        self.lib.check(self.lib.lib.schurilu_factor_get_permutation(
            self.handle, C.byref(perm), C.byref(length)))
        return np.ctypeslib.as_array(perm, shape=(length.value,)).copy()

    def solve(self, b, dtype=None):
        op = C.c_void_p()
        code = DTYPES[np.dtype(dtype)] if dtype is not None else 0
        self.lib.check(self.lib.lib.schurilu_op_from_factor(self.handle, code, C.byref(op)))
        try:
            n, work = C.c_int64(), C.c_int32()
            self.lib.check(self.lib.lib.schurilu_op_get_shape(op, C.byref(n), C.byref(work)))
            x = np.ascontiguousarray(b, dtype=NUMPY[work.value])
            y = np.empty_like(x)
            self.lib.check(self.lib.lib.schurilu_op_apply(op, x.ctypes.data, y.ctypes.data))
            return y
        finally:
            self.lib.lib.schurilu_op_free(op)


class Op:
    """An owned operator handle; keeps the objects it depends on alive."""

    def __init__(self, lib, handle, *keep):
        self.lib, self.handle, self.keep = lib, handle, keep

    def shape(self):
        n, dtype = C.c_int64(), C.c_int32()
        self.lib.check(self.lib.lib.schurilu_op_get_shape(self.handle, C.byref(n), C.byref(dtype)))
        return n.value, NUMPY[dtype.value]

    def __call__(self, x):
        n, dtype = self.shape()
        x = np.ascontiguousarray(x, dtype=dtype)
        y = np.empty(n, dtype=dtype)
        self.lib.check(self.lib.lib.schurilu_op_apply(
            self.handle, x.ctypes.data_as(C.c_void_p), y.ctypes.data_as(C.c_void_p)))
        return y

    def __del__(self):
        if self.handle:
            self.lib.lib.schurilu_op_free(self.handle)
            self.handle = None


def make_op(lib, fn, *args, keep=()):
    handle = C.c_void_p()
    lib.check(fn(*args, C.byref(handle)))
    return Op(lib, handle, *keep)


def krylov(lib, solver, A, M, b, x0=None, dtype=None, **options):
    """Run schurilu_fgmres or schurilu_pcg; return (x, info, residual history)."""
    dtype = np.dtype(dtype or b.dtype)
    o = KrylovOptions()
    lib.lib.schurilu_krylov_options_init(C.byref(o))
    history = []
    callback = PROGRESS(lambda ctx, value: history.append(value))
    o.progress = callback
    for key, value in options.items():
        setattr(o, key, value)
    b = np.ascontiguousarray(b, dtype=dtype)
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=dtype)
    info = C.c_int64()
    fn = lib.lib.schurilu_fgmres if solver == "fgmres" else lib.lib.schurilu_pcg
    status = fn(A.handle, M.handle if M is not None else None, DTYPES[dtype],
                b.ctypes.data_as(C.c_void_p), x.ctypes.data_as(C.c_void_p), C.byref(o), C.byref(info))
    return x, info.value, history, status
