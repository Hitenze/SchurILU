"""
SuperLU-based preconditioner for small drop tolerances.

For drop tolerances around 1e-4 and below, and for exact factorizations,
SuperLU's supernodal kernels (shipped inside SciPy, so no new dependency)
are usually faster than a row-by-row ILUT, provided the matrix is first
reordered to keep fill down. :func:`superlu` applies a fill-reducing
ordering from :mod:`schurilu.reordering`, then calls ``scipy.sparse.linalg``'s
``spilu`` (incomplete) or ``splu`` (complete).
"""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import csc_matrix, issparse, spmatrix
from scipy.sparse.linalg import splu, spilu
from scipy.sparse.csgraph import structural_rank

from schurilu.preconditioners._params import check_finite_matrix, check_real
from schurilu.reordering import ordering as _ordering


class SuperLUResult:
    """
    Preconditioner from a SuperLU factorization of a reordered matrix.

    Attributes
    ----------
    lu : scipy.sparse.linalg.SuperLU
        The factorization of ``A[perm][:, perm]``.
    perm : ndarray
        The symmetric ordering applied before factoring (``perm[k]`` is the
        old index of row ``k``).
    n : int
        Matrix size.
    """

    def __init__(self, lu: Any, perm: npt.NDArray[np.int64], dtype: Any) -> None:
        self.lu = lu
        self.perm = perm
        self.n = int(perm.shape[0])
        self.dtype = np.dtype(dtype)

    @property
    def nnz(self) -> int:
        """Stored entries of L and U together."""
        return int(self.lu.L.nnz + self.lu.U.nnz)

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """Apply the preconditioner: x ~ A^{-1} b."""
        b = np.asarray(b)
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise ValueError(f"b must have shape (n,) or (n, k) with n={self.n}, got {b.shape}")
        bp = b[self.perm]
        if np.iscomplexobj(bp) and self.dtype.kind != "c":
            # Complex right-hand side with a real factorization.
            y = self.lu.solve(np.ascontiguousarray(bp.real, dtype=self.dtype)) + 1j * self.lu.solve(
                np.ascontiguousarray(bp.imag, dtype=self.dtype)
            )
        else:
            y = self.lu.solve(np.ascontiguousarray(bp, dtype=self.dtype))
        x = np.empty(y.shape, dtype=y.dtype)
        x[self.perm] = y
        return x

    def matvec(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)

    def __matmul__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)


def superlu(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Optional[float] = 1e-4,
    fill_factor: float = 20.0,
    ordering: str = "nd",
    perm: Optional[npt.ArrayLike] = None,
    diag_pivot_thresh: Optional[float] = None,
) -> SuperLUResult:
    """
    SuperLU factorization of ``A`` after a fill-reducing ordering.

    Parameters
    ----------
    A : sparse matrix or array_like
        Square matrix.
    droptol : float or None
        Drop tolerance for ``spilu``. ``None`` or ``0`` gives a complete
        factorization with ``splu``.
    fill_factor : float
        Upper bound on fill for ``spilu``, as a multiple of ``nnz(A)``.
    ordering : str
        ``"nd"`` (default), ``"amd"``, ``"rcm"`` or ``"natural"``. ``"nd"``
        and ``"amd"`` need the compiled extension; without it ``"rcm"`` is
        used instead.
    perm : array_like, optional
        A symmetric ordering to use instead of ``ordering``.
    diag_pivot_thresh : float, optional
        Passed to SuperLU. The default lets SuperLU keep the diagonal pivots
        unless a row pivot is clearly better.

    Returns
    -------
    SuperLUResult
    """
    A = csc_matrix(A) if not issparse(A) else A.tocsc()
    check_finite_matrix(A)
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {A.shape}")
    if perm is not None:
        p = np.asarray(perm, dtype=np.int64)
        if p.shape != (n,) or not np.array_equal(np.sort(p), np.arange(n)):
            raise ValueError("perm must be a permutation of range(n)")
    elif str(ordering).lower() == "natural":
        p = np.arange(n, dtype=np.int64)
    else:
        try:
            p = _ordering.reorder(A, ordering)
        except ImportError:
            p = _ordering.rcm(A)
    dtype = np.result_type(A.dtype, np.float64) if A.dtype.kind not in "fc" else A.dtype
    if dtype not in (np.float32, np.float64, np.complex64, np.complex128):
        dtype = np.complex128 if A.dtype.kind == "c" else np.float64
    B = A[p][:, p].tocsc().astype(dtype)
    if droptol is not None:
        droptol = check_real(droptol, "droptol")
    fill_factor = check_real(fill_factor, "fill_factor", minimum=1.0)
    if n:
        # A structurally singular matrix needs no native factorization.
        B = B.copy()
        B.sum_duplicates()
        B.eliminate_zeros()
        check_finite_matrix(B)
        if np.any(np.diff(B.indptr) == 0) or np.bincount(B.indices, minlength=n).min() == 0:
            raise RuntimeError("Factor is exactly singular (empty row or column)")
        # A complete diagonal already certifies full structural rank.
        if np.any(B.diagonal() == 0) and structural_rank(B) < n:
            raise RuntimeError("Factor is exactly singular (structural rank deficient)")
    opts = {}
    if diag_pivot_thresh is not None:
        opts["diag_pivot_thresh"] = check_real(diag_pivot_thresh, "diag_pivot_thresh")
    if droptol is None or droptol == 0:
        lu = splu(B, permc_spec="NATURAL", **opts)
    else:
        lu = spilu(B, drop_tol=float(droptol), fill_factor=float(fill_factor), permc_spec="NATURAL", **opts)
    return SuperLUResult(lu, p, dtype)
