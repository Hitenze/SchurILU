"""Conversions shared by block preconditioners and Krylov methods."""

import numpy as np
from scipy.sparse import issparse
from scipy.sparse.linalg import SuperLU


def permutation(p, n, name="p"):
    p = np.asarray(p)
    if p.shape != (n,):
        raise ValueError(f"{name} must be a 1-D array of length n={n}, got shape {p.shape}")
    if n and p.dtype.kind not in "iu":
        raise ValueError(f"{name} must hold integers")
    if n and (p.min() < 0 or p.max() >= n or not np.bincount(p.astype(np.intp), minlength=n).all()):
        raise ValueError(f"{name} must be a permutation of range(n)")
    return p.astype(np.int64)


def vector(v, n, name="b"):
    a = np.asarray(v)
    if a.shape not in ((n,), (n, 1)):
        raise ValueError(f"{name} must have shape ({n},) or ({n}, 1), got {a.shape}")
    if a.dtype.kind not in "biufc":
        raise TypeError(f"{name} must be numeric")
    return a if a.ndim == 1 else a.reshape(-1)


def action(op, inverse=True):
    if inverse and hasattr(op, "solve"):
        op = op.solve
    owner = getattr(op, "__self__", None)
    if isinstance(owner, SuperLU) and op.__name__ == "solve":
        dtype = owner.L.dtype

        def solve(x):
            if np.iscomplexobj(x) and dtype.kind != "c":
                return op(x.real.astype(dtype)) + 1j * op(x.imag.astype(dtype))
            return op(x.astype(dtype, copy=False))

        return solve
    if hasattr(op, "matvec"):
        return op.matvec
    if callable(op):
        return op
    if hasattr(op, "__matmul__"):
        return op.__matmul__
    raise TypeError("expected a matrix, callable, or object with solve or matvec")


def checked(op, n, dtype, inverse=True):
    apply = action(op, inverse)
    what = "preconditioner" if inverse else "operator"

    def call(x):
        y = vector(apply(x), n, f"{what} output")
        if not np.isfinite(y).all():
            raise ValueError(f"{what} returned NaN or Inf")
        if np.iscomplexobj(y) and np.dtype(dtype).kind != "c":
            raise TypeError(f"{what} returned complex values in a real solve; use fgmrez")
        return np.ascontiguousarray(y, dtype=dtype)

    return call


def csr(A, dtype):
    A = A.tocsr()
    return (np.ascontiguousarray(A.indptr, dtype=np.int64),
            np.ascontiguousarray(A.indices, dtype=np.int64),
            np.ascontiguousarray(A.data, dtype=dtype))


def native(op, n, dtype, inverse=True):
    """Describe one operator for the duration of a native solve."""
    if op is None and inverse:
        return ("identity",)
    if getattr(op, "shape", (n, n)) != (n, n) or getattr(op, "n", n) != n:
        raise ValueError(f"operator must have shape ({n}, {n})")
    if np.iscomplexobj(op) and np.dtype(dtype).kind != "c":
        raise TypeError("complex operator in a real solve; use fgmrez")
    if inverse and getattr(op, "backend", None) == "cpp" and hasattr(op, "_native"):
        return op._native(dtype)
    if issparse(op):
        return ("csr", csr(op, dtype))
    if isinstance(op, np.ndarray) and op.ndim == 2:
        return ("dense", np.ascontiguousarray(op, dtype=dtype).ravel())
    return ("callback", checked(op, n, dtype, inverse))
