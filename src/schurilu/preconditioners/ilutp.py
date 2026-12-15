"""
ILUTP: ILUT with column pivoting.

Row-wise (IKJ) incomplete LU with dual threshold dropping and threshold
column pivoting, following the algorithm of Saad's ILUTP (SPARSKIT, and the
C version ``ilutpC`` in ITSOL 2).  The factorization satisfies

    A[:, perm] ~= (I + L) * (U + diag(1/D))

where ``perm`` maps a pivot position to a column of ``A``.

This is an independent implementation; ITSOL 2 and Octave were only used as
test oracles.
"""

from __future__ import annotations

import heapq
import numbers
import warnings
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, identity, diags, spmatrix
from scipy.sparse.linalg import LinearOperator, spsolve_triangular

from schurilu import backend as _backend
from schurilu.preconditioners._base import ILUResult, _magnitudes
from schurilu.utils._helpers import ensure_csr, get_dtype


__all__ = ["ilutp", "ILUTPResult"]


class ILUTPResult(ILUResult):
    """
    Result of :func:`ilutp`.

    ``L``, ``D`` and ``U`` are the factors of the column-permuted matrix
    ``A[:, perm]`` in the same storage convention as :class:`ILUResult`
    (``L`` strictly lower with implicit unit diagonal, ``U`` strictly upper,
    ``D`` the inverses of the pivots).

    Attributes
    ----------
    perm : ndarray of int
        ``perm[k]`` is the column of ``A`` that ended up in position ``k``.
    iperm : ndarray of int
        Inverse of ``perm``: ``iperm[perm[k]] == k``.
    npivots : int
        Number of column interchanges that were made.
    nzero_pivots : int
        Number of zero pivots that were replaced (see :func:`ilutp`).
    """

    def __init__(self, L, D, U, perm, npivots=0, nzero_pivots=0):
        super().__init__(L, D, U)
        self.perm = perm
        iperm = np.empty_like(perm)
        iperm[perm] = np.arange(perm.size, dtype=perm.dtype)
        self.iperm = iperm
        self.npivots = int(npivots)
        self.nzero_pivots = int(nzero_pivots)
        self._tri = None

    def _triangles(self):
        if self._tri is None:
            n = self.n
            eye = identity(n, dtype=self.dtype, format="csr")
            Lc = (self.L + eye).tocsr()
            Uc = (self.U + diags(1.0 / self.D, format="csr", dtype=self.dtype)).tocsr()
            Lc.sort_indices()
            Uc.sort_indices()
            self._tri = (Lc, Uc)
        return self._tri

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        """
        Apply the preconditioner: return ``x`` with ``M x = b``, where
        ``M[:, perm] = (I + L)(U + diag(1/D))``.
        """
        b_arr = np.asarray(b)
        if b_arr.shape not in ((self.n,), (self.n, 1)):
            raise ValueError(f"b must have shape ({self.n},) or ({self.n}, 1), got {b_arr.shape}")
        b_arr = b_arr.reshape(-1)
        out_dtype = np.result_type(self.dtype, b_arr.dtype)
        if self.n == 0:
            return np.zeros(0, dtype=out_dtype)
        Lc, Uc = self._triangles()
        z = b_arr.astype(out_dtype, copy=True)
        z = spsolve_triangular(Lc, z, lower=True, unit_diagonal=True)
        z = spsolve_triangular(Uc, z, lower=False)
        x = np.empty(self.n, dtype=out_dtype)
        x[self.perm] = z
        return x

    def to_linear_operator(self) -> LinearOperator:
        return LinearOperator(shape=(self.n, self.n), matvec=self.solve, dtype=self.dtype)

    def __repr__(self) -> str:
        return (f"ILUTPResult(n={self.n}, nnz(L)={self.L.nnz}, nnz(U)={self.U.nnz}, "
                f"npivots={self.npivots}, dtype={self.dtype})")


# ---------------------------------------------------------------------------
# parameter handling
# ---------------------------------------------------------------------------

def _real_nonneg(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")
    return value


def _int_nonneg(name: str, value: Any) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _pair(name: str, value: Any, conv) -> Tuple[Any, Any]:
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != 2:
            raise ValueError(f"{name} must be a scalar or a pair (L, U), got {len(value)} values")
        return conv(name, value[0]), conv(name, value[1])
    v = conv(name, value)
    return v, v


def _row_means(A: csr_matrix) -> npt.NDArray[np.float64]:
    """Mean modulus of the stored entries of each row, summed left to right."""
    # Rows are processed longest first so that step k only touches the rows
    # that have a k-th entry: total work O(nnz + max row length).
    n = A.shape[0]
    counts = np.diff(A.indptr)
    out = np.zeros(n, dtype=np.float64)
    if not A.nnz:
        return out
    absd = _magnitudes(A.data).astype(np.float64)
    order = np.argsort(-counts, kind="stable")
    neg_sorted = -counts[order]
    starts = A.indptr[:-1][order]
    acc = np.zeros(n, dtype=np.float64)
    for k in range(int(counts.max())):
        m = int(np.searchsorted(neg_sorted, -k, side="left"))
        acc[:m] += absd[starts[:m] + k]
    nonempty = counts[order] > 0
    out[order[nonempty]] = acc[nonempty] / counts[order][nonempty]
    return out


def _largest(idx: npt.NDArray[np.int64], val: npt.NDArray[Any], k: int):
    """Keep the k entries of largest modulus; ties go to the smaller index."""
    if idx.size <= k:
        return idx, val
    order = np.lexsort((idx, -_magnitudes(val)))[:k]
    return idx[order], val[order]


# ---------------------------------------------------------------------------
# factorization
# ---------------------------------------------------------------------------

def ilutp(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Union[float, Sequence[float]] = 1e-2,
    lfil: Union[int, Sequence[int]] = 100,
    permtol: float = 0.1,
    mband: Optional[int] = None,
    dtype: Optional[npt.DTypeLike] = None,
) -> ILUTPResult:
    """
    ILUT with threshold column pivoting (ILUTP). Python and auto modes only.

    Parameters
    ----------
    A : sparse matrix or array_like, shape (n, n)
    droptol : float or (float, float)
        Drop tolerances ``(tol_L, tol_U)``; a scalar is used for both.
        A multiplier ``l_ij`` is dropped (before it is used) when
        ``|l_ij| <= tol_L``.  An off-diagonal ``u_ij`` is dropped when
        ``|u_ij| <= tol_U * t_i``, with ``t_i`` the mean modulus of the
        stored entries of row ``i`` of ``A``.  These are the rules of
        SPARSKIT/ITSOL ILUTP.
    lfil : int or (int, int)
        Maximum number of off-diagonal entries kept in each row of ``L`` and
        of ``U`` (largest modulus first, ties to the smaller column).  ITSOL's
        ``lfil[6]`` counts the diagonal of ``U``, so ``lfil_U = lfil[6] - 1``.
    permtol : float
        Column ``j`` is swapped with the diagonal at step ``i`` when its
        entry is the largest kept one in row ``i`` of ``U`` and
        ``|u_ij| * permtol > |u_ii|`` (and ``|u_ij| > |u_ii|``).
        0 means no pivoting; 1 means partial pivoting.
    mband : int or None
        Only columns at positions ``i <= j < i + mband`` are pivot
        candidates. ``None`` means the whole row; 0 means no pivoting.
    dtype : dtype, optional
        Working dtype (default from ``A``; integer input becomes float64).

    Returns
    -------
    ILUTPResult
        Factors of ``A[:, result.perm]``.

    Notes
    -----
    A zero pivot is replaced by ``(1e-4 + tol_U) * t_i`` as in ITSOL; when
    row ``i`` of ``A`` is empty (``t_i = 0``) it is replaced by 1 instead.
    """
    if _backend._mode == "cpp":
        raise NotImplementedError(
            "ILUTP has no C++ kernel. Use use_backend('python') or 'auto' for ILUTP."
        )
    tol_L, tol_U = _pair("droptol", droptol, _real_nonneg)
    lfil_L, lfil_U = _pair("lfil", lfil, _int_nonneg)
    permtol = _real_nonneg("permtol", permtol)
    if mband is not None:
        mband = _int_nonneg("mband", mband)

    A = ensure_csr(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix A must be square, got shape {A.shape}")
    dtype = get_dtype(A, dtype)
    if dtype.kind not in "fc":
        raise TypeError(f"dtype must be a floating or complex type, got {dtype}")
    if A.dtype.kind == "c" and dtype.kind != "c":
        raise ValueError(f"A is complex but dtype {dtype} is real")
    if A.nnz and not np.all(np.isfinite(A.data)):
        raise ValueError("Matrix A contains NaN or Inf entries")
    A = A.astype(dtype, copy=False)
    A.sort_indices()

    n = A.shape[0]
    band = n if mband is None else mband
    pivoting = permtol > 0 and band > 0

    indptr, indices, data = A.indptr, A.indices, A.data
    tnorm = _row_means(A)

    w = np.zeros(n, dtype=dtype)          # work row, indexed by position
    mark = np.zeros(n, dtype=bool)        # position is in the work row
    col = np.arange(n, dtype=np.int64)    # position -> column of A
    pos = np.arange(n, dtype=np.int64)    # column of A -> position
    dinv = np.zeros(n, dtype=dtype)

    L_cols: List[npt.NDArray[np.int64]] = []
    L_vals: List[npt.NDArray[Any]] = []
    U_cols: List[npt.NDArray[np.int64]] = []   # columns of A, mapped at the end
    U_vals: List[npt.NDArray[Any]] = []

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        npiv, nzero = _factor(n, indptr, indices, data, tnorm, w, mark, col, pos, dinv,
                              L_cols, L_vals, U_cols, U_vals, tol_L, tol_U, lfil_L, lfil_U,
                              permtol, band, pivoting, dtype)

    L = _pack(L_cols, L_vals, n, dtype)
    U_pos = [pos[c] for c in U_cols]
    for r in range(n):
        if U_pos[r].size > 1:
            o = np.argsort(U_pos[r])
            U_pos[r], U_vals[r] = U_pos[r][o], U_vals[r][o]
    U = _pack(U_pos, U_vals, n, dtype)
    if not (np.all(np.isfinite(L.data)) and np.all(np.isfinite(U.data)) and np.all(np.isfinite(dinv))):
        warnings.warn("ilutp: the factors contain Inf or NaN (the factorization broke down; "
                      "try a smaller droptol, a larger lfil or a larger permtol)",
                      RuntimeWarning, stacklevel=2)
    return ILUTPResult(L, dinv, U, col, npiv, nzero)


def _factor(n, indptr, indices, data, tnorm, w, mark, col, pos, dinv,
            L_cols, L_vals, U_cols, U_vals, tol_L, tol_U, lfil_L, lfil_U,
            permtol, band, pivoting, dtype):
    """Main IKJ loop; fills the row lists and returns (npivots, nzero)."""
    zero = dtype.type(0)
    npiv = 0
    nzero = 0
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        p = pos[indices[s:e]]
        w[p] = data[s:e]
        mark[p] = True
        if not mark[i]:
            mark[i] = True
            w[i] = zero
        heap = p[p < i].tolist()
        heapq.heapify(heap)
        upper = p[p > i].tolist()

        lc: List[int] = []
        lv: List[Any] = []
        while heap:
            j = heapq.heappop(heap)
            fact = w[j] * dinv[j]
            mark[j] = False
            w[j] = zero
            if abs(fact) <= tol_L:
                continue
            uc = U_cols[j]
            if uc.size:
                q = pos[uc]
                fresh = q[~mark[q]]
                if fresh.size:
                    mark[fresh] = True
                    w[fresh] = zero
                    for c in fresh.tolist():
                        if c < i:
                            heapq.heappush(heap, c)
                        else:
                            upper.append(c)
                w[q] -= fact * U_vals[j]
            lc.append(j)
            lv.append(fact)

        lcols, lvals = _largest(np.asarray(lc, dtype=np.int64), np.asarray(lv, dtype=dtype), lfil_L)
        if lcols.size > 1:
            o = np.argsort(lcols)
            lcols, lvals = lcols[o], lvals[o]
        L_cols.append(lcols)
        L_vals.append(lvals)

        diag = w[i]
        mark[i] = False
        w[i] = zero
        ua = np.asarray(upper, dtype=np.int64)
        uv = w[ua]
        if ua.size:
            mark[ua] = False
            w[ua] = zero
            keep = _magnitudes(uv) > tol_U * tnorm[i]
            ua, uv = ua[keep], uv[keep]
        if ua.size:
            order = np.lexsort((ua, -_magnitudes(uv)))[:lfil_U]
            ua, uv = ua[order], uv[order]

        if pivoting and ua.size:
            cand = np.flatnonzero(ua - i < band)
            if cand.size:
                k = int(cand[0])  # largest modulus, smallest position on ties
                big = abs(uv[k])
                small = abs(diag)
                if big > small and big * permtol > small:
                    jpos = int(ua[k])
                    uv[k], diag = diag, uv[k]
                    ci, cj = col[i], col[jpos]
                    col[i], col[jpos] = cj, ci
                    pos[cj], pos[ci] = i, jpos
                    npiv += 1

        if diag == 0:
            diag = dtype.type((1e-4 + tol_U) * tnorm[i])
            if diag == 0:
                diag = dtype.type(1.0)
            nzero += 1
        dinv[i] = 1.0 / diag
        U_cols.append(col[ua])
        U_vals.append(uv)
    return npiv, nzero


def _pack(cols, vals, n, dtype) -> csr_matrix:
    counts = np.fromiter((c.size for c in cols), dtype=np.int64, count=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    if indptr[-1]:
        idx = np.concatenate(cols)
        val = np.concatenate(vals).astype(dtype, copy=False)
    else:
        idx = np.zeros(0, dtype=np.int64)
        val = np.zeros(0, dtype=dtype)
    return csr_matrix((val, idx, indptr), shape=(n, n))
