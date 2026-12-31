from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import spmatrix
from scipy.sparse.csgraph import structural_rank
from scipy.sparse.linalg import spilu, splu

from schurilu._operators import permutation, scale_power2, superlu_solve
from schurilu.utils._helpers import _check_finite, ensure_csr
from schurilu._params import check_real
from schurilu.preconditioners._base import _magnitudes
from schurilu.reordering import ordering as _ordering


class SuperLUResult:

    def __init__(self, lu: Any, perm: npt.NDArray[np.int64], dtype: Any,
                 row_scale: Optional[npt.NDArray[np.float64]] = None) -> None:
        self.lu = lu
        self.perm = perm
        self.row_scale = row_scale
        self.n = int(perm.shape[0])
        self.dtype = np.dtype(dtype)

    @property
    def nnz(self) -> int:
        return int(self.lu.L.nnz + self.lu.U.nnz)

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        b = np.asarray(b)
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise ValueError(f"b must have shape (n,) or (n, k) with n={self.n}, got {b.shape}")
        b = b[self.perm]
        shift = None
        if self.row_scale is not None:
            b, shift = _scale_rhs(b, self.row_scale)
        y = superlu_solve(self.lu.solve, self.dtype, b)
        if shift is not None:
            y = scale_power2(y, shift)
        x = np.empty(y.shape, dtype=y.dtype)
        x[self.perm] = y
        return x

    def matvec(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)

    def __matmul__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)


def _scale_rhs(b, row_scale):
    """b with scaled rows, divided by a power of two per column that keeps the entries in range."""
    b = b.astype(np.result_type(b.dtype, np.float64), copy=False)
    exponents = np.frexp(row_scale)[1] - 1
    if b.ndim == 2:
        exponents = exponents[:, None]
    size = np.maximum(np.abs(b.real), np.abs(b.imag))
    top = np.where(size > 0, np.frexp(size)[1] + exponents, -10000).max(axis=0, initial=-10000)
    top = np.where(top > -10000, top, 0)
    return scale_power2(b, exponents - top), top


def _scale_rows(B):
    """Scale the rows of B by powers of two that bring their largest entries into [0.5, 1).

    Return the entries and the powers, or None if the rows stay as they are: if their sizes
    differ by a factor of at most 10, as in SuperLU's dgssvx, if every diagonal entry is the
    largest of its column and so a good pivot already, or if entries would underflow.
    """
    size = _magnitudes(B.data)
    rows = np.zeros(B.shape[0], dtype=size.dtype)
    np.maximum.at(rows, B.indices, size)
    if not np.isfinite(rows).all() or rows.min() >= 0.1 * rows.max():
        return None
    if np.all(_magnitudes(B.diagonal()) >= np.maximum.reduceat(size, B.indptr[:-1])):
        return None
    exponents = np.clip(-np.frexp(rows)[1], -1022, 1022)
    if np.any(np.ldexp(size, exponents[B.indices]) < np.finfo(size.dtype).tiny):
        return None
    return scale_power2(B.data, exponents[B.indices]).astype(B.dtype, copy=False), np.ldexp(1.0, exponents)


def superlu(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Optional[float] = 1e-4,
    fill_factor: float = 20.0,
    ordering: str = "nd",
    perm: Optional[npt.ArrayLike] = None,
    diag_pivot_thresh: Optional[float] = None,
    *,
    scale: bool = True,
    check_finite: bool = True,
) -> SuperLUResult:
    """Factor a permuted matrix with SuperLU. Set droptol to zero for full LU.

    With scale=True, full LU scales the rows of A first if their sizes differ much.
    """
    if getattr(A, "tensors", False) is True:
        device = getattr(A, "device", "a GPU")
        raise TypeError(f"superlu: expected a matrix on the CPU, got one on {device}")
    if not isinstance(scale, (bool, np.bool_)):
        raise TypeError("scale must be a boolean")
    A = ensure_csr(A, finite=check_finite)
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {A.shape}")
    if perm is not None:
        p = permutation(perm, n, "perm")
    elif str(ordering).lower() == "natural":
        p = np.arange(n, dtype=np.int64)
    else:
        p = _ordering.reorder(A, ordering)
    dtype = np.result_type(A.dtype, np.float64) if A.dtype.kind not in "fc" else A.dtype
    if dtype not in (np.float32, np.float64, np.complex64, np.complex128):
        dtype = np.complex128 if A.dtype.kind == "c" else np.float64
    B = A[p][:, p].tocsc().astype(dtype)
    if droptol is not None:
        droptol = check_real(droptol, "droptol")
    fill_factor = check_real(fill_factor, "fill_factor", minimum=1.0)
    if n:
        B = B.copy()
        B.sum_duplicates()
        B.eliminate_zeros()
        if check_finite:
            _check_finite(B.data, dtype)
        if np.any(np.diff(B.indptr) == 0) or np.bincount(B.indices, minlength=n).min() == 0:
            raise RuntimeError("Factor is exactly singular (empty row or column)")
        if np.any(B.diagonal() == 0) and structural_rank(B) < n:
            raise RuntimeError("Factor is exactly singular (structural rank deficient)")
    row_scale = None
    if not droptol and scale and n:
        scaled = _scale_rows(B)
        if scaled is not None:
            B.data, row_scale = scaled
    opts = {}
    if row_scale is not None:
        # The largest entries of the scaled rows differ by a factor of up to 2.
        opts["diag_pivot_thresh"] = 0.5
    if diag_pivot_thresh is not None:
        opts["diag_pivot_thresh"] = check_real(diag_pivot_thresh, "diag_pivot_thresh")
    if droptol is None or droptol == 0:
        lu = splu(B, permc_spec="NATURAL", **opts)
    else:
        lu = spilu(B, drop_tol=float(droptol), fill_factor=float(fill_factor), permc_spec="NATURAL", **opts)
    return SuperLUResult(lu, p, dtype, row_scale)
