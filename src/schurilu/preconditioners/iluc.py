"""
Crout ILU (ILUC) with dual threshold dropping.

Algorithm of N. Li, Y. Saad and E. Chow, "Crout versions of ILU for general
sparse matrices", SIAM J. Sci. Comput. 25 (2003), pp. 716-728.

At step ``k`` the Crout form computes row ``k`` of ``U`` and column ``k`` of
``L`` at the same time, using only rows of ``U`` and columns of ``L`` that are
already final:

    U(k, k+1:) = A(k, k+1:) - sum_{j<k} L(k, j) U(j, k+1:)
    L(k+1:, k) = (A(k+1:, k) - sum_{j<k} L(k+1:, j) U(j, k)) / u_kk

so a whole row of ``U`` and a whole column of ``L`` can be dropped at once.
The diagonal entries ``u_mm`` (m > k) are updated after dropping, from the
kept entries only.

The numeric dropping rules and zero-pivot replacement follow ITSOL 2.
The "matlab" option uses the original row and column 2-norms.
"""

from __future__ import annotations

import heapq
import math
import warnings
from bisect import bisect_right
from numbers import Integral
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csr_matrix, spmatrix

from schurilu import backend as _backend
from schurilu.preconditioners._base import ILUResult, _result_from_arrays
from schurilu.preconditioners._params import check_int, check_real
from schurilu.utils._helpers import ensure_csr, get_dtype

# Weight of the diagonal-based threshold in the blended threshold
# ``BLEND * diag_tol + (1 - BLEND) * tol`` (ITSOL uses 0.1).
_BLEND = 0.1

# Dropping strategies (ITSOL numbering).
_DROP_MATLAB = -1
_DROP_STANDARD = 0
_DROP_AVERAGE = 1
_DROP_INVNORM = 2
_DROP_INVNORM_SIGN = 3
_DROP_INVNORM_GREEDY = 4


def _drop_rule(drop: Union[int, str]) -> int:
    if isinstance(drop, str):
        if drop == "itsol":
            return _DROP_STANDARD
        if drop == "matlab":
            return _DROP_MATLAB
    if isinstance(drop, Integral) and not isinstance(drop, bool) and 0 <= drop <= _DROP_INVNORM_GREEDY:
        return int(drop)
    raise ValueError(f"drop must be 0, 1, 2, 3, 4, 'itsol' or 'matlab', got {drop!r}")


def _sum_abs(values, start=0.0):
    # Scalar abs on NumPy complex scalars uses hypot. Accumulate in the
    # order used by the compiled kernel, including on Python >= 3.12.
    total = start
    for v in values:
        total += abs(v)
    return total


def _norm2(values):
    """Scaled sum of squares in the same order as common.hpp::row_norm2."""
    scale, ssq = 0.0, 1.0
    for x in np.ascontiguousarray(values).view(np.float64):
        ax = abs(x)
        if ax > scale:
            r = scale / ax
            ssq = 1.0 + ssq * r * r
            scale = ax
        elif ax:
            r = ax / scale
            ssq += r * r
    return scale * math.sqrt(ssq)


def _select(work: Dict[int, Any], threshold: float, lfil: int, strict: bool) -> List[int]:
    """Keep the largest qualifying entries, breaking ties by smaller index."""
    size = {i: abs(v) for i, v in work.items()}
    keep = [i for i, a in size.items() if (a > threshold if strict else a >= threshold)]
    if len(keep) > lfil:
        keep = heapq.nlargest(lfil, keep, key=lambda i: (size[i], -i))
    return sorted(keep)


class _InverseNormEstimator:
    """
    Running estimates of the size of row ``k`` of ``inv(L)`` and column ``k``
    of ``inv(U)`` (drop = 2, 3 or 4).  The thresholds for column ``k`` of
    ``L`` and row ``k`` of ``U`` are divided by these estimates.

    ``eL[m]`` holds ``(b - L e)_m`` for the right-hand side ``b`` of +-1
    chosen so far; ``eU`` is the same for ``U^T``, already divided by the
    pivots of the rows processed.
    """

    def __init__(self, n: int, rule: int) -> None:
        self.rule = rule
        start = 1.0 if rule == _DROP_INVNORM else 0.0
        self.eL = [start] * n
        self.eU = [start] * n

    @staticmethod
    def _pick_sign(e: Any) -> Any:
        # Choose b_k = +-1 so that |b_k - e| is the larger of the two.
        return 1 - e if abs(1 - e) > abs(-1 - e) else -1 - e

    @staticmethod
    def _pick_greedy(e: Any, inv_pivot: Any, work: Dict[int, Any], est: List[Any]) -> Any:
        # Choose b_k = +-1 so that the next estimates are larger in 1-norm.
        x1, x2 = 1 - e, -1 - e
        t1, t2 = x1 * inv_pivot, x2 * inv_pivot
        s1 = s2 = 0.0
        for m, w in work.items():
            s1 += abs(est[m] + w * t1)
            s2 += abs(est[m] + w * t2)
        return x1 if s1 > s2 else x2

    def scales(self, k: int, inv_pivot: Any,
               wl: Dict[int, Any], wu: Dict[int, Any]) -> Tuple[float, float]:
        """Set the estimates for step ``k``; return ``(max(1,|eL_k|), max(1,|eU_k|))``."""
        eL, eU = self.eL, self.eU
        if self.rule == _DROP_INVNORM:
            eU[k] *= inv_pivot
        elif self.rule == _DROP_INVNORM_SIGN:
            eL[k] = self._pick_sign(eL[k])
            eU[k] = self._pick_sign(eU[k]) * inv_pivot
        else:
            eL[k] = self._pick_greedy(eL[k], inv_pivot, wl, eL)
            eU[k] = self._pick_greedy(eU[k], inv_pivot, wu, eU) * inv_pivot
        return max(1.0, abs(eL[k])), max(1.0, abs(eU[k]))

    def update(self, k: int, inv_pivot: Any, wl: Dict[int, Any], l_keep: List[int],
               wu: Dict[int, Any], u_keep: List[int]) -> None:
        """Fold the kept column ``k`` of ``L`` and row ``k`` of ``U`` into the estimates."""
        eL, eU = self.eL, self.eU
        sign = -1 if self.rule == _DROP_INVNORM else 1
        t = sign * eL[k] * inv_pivot
        for m in l_keep:
            eL[m] += wl[m] * t
        t = sign * eU[k]
        for m in u_keep:
            eU[m] += wu[m] * t


def iluc(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: float = 1e-2,
    lfil: Optional[int] = 100,
    drop: Union[int, str] = 0,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    symmetrize_pattern: bool = False,
    backend: Optional[str] = None,
) -> ILUResult:
    """
    Compute the Crout ILU (ILUC) factorization with dual dropping.

    Each column of ``L`` and each row of ``U`` keeps at most ``lfil``
    entries that pass a threshold test controlled by ``droptol`` and
    ``drop``. The routine replaces exact zero pivots without permuting rows
    or columns (see Notes).

    Parameters
    ----------
    A : sparse matrix or array_like
        Square input matrix.
    droptol : float, optional
        Drop tolerance, finite and >= 0.  Default 1e-2.
    lfil : int or None, optional
        Maximum number of entries kept in each column of ``L`` and each row
        of ``U`` (diagonal excluded). Default 100. None removes the limit.
    drop : {0, 1, 2, 3, 4, "itsol", "matlab"}, optional
        Dropping strategy (numbering as in ITSOL):

        - 0 or "itsol": standard rule.  At step ``k`` an entry ``x`` of ``U(k,:)`` or of
          the not yet scaled ``L(:,k)`` is dropped when
          ``|x| <= 0.9 * droptol * |u_kk|``.  (Default.)
        - 1: threshold relative to the average size of the current row of
          ``U`` / column of ``L`` (pivot included).
        - 2, 3, 4: thresholds divided by running estimates of the norms of
          ``inv(L)`` and ``inv(U)`` (condition-estimator dropping of Li,
          Saad and Chow), blended with the diagonal rule.  2 uses the
          right-hand side of all ones, 3 picks each sign by the size of the
          next entry, 4 picks each sign greedily.
        - "matlab": drop entries smaller in magnitude than ``droptol`` times
          the 2-norm of the original row of ``A`` for ``U`` or the original
          column of ``A`` for the unscaled ``L``. Keep ties at the threshold.
    dtype : numpy dtype, optional
        Data type of the returned factors.  Default is A's dtype (integer
        and boolean input give float64).  The factorization itself is
        computed in double precision (complex double for complex input).
    symmetrize_pattern : bool, optional
        If True, add explicit zeros so the pattern of ``A`` is structurally
        symmetric before factorizing. Default False.

    Returns
    -------
    result : ILUResult
        ``L`` (strictly lower, unit diagonal implied), ``D`` (inverse of the
        diagonal of ``U``) and ``U`` (strictly upper), in CSR format, so that
        ``A ~ L_c U_c`` with ``L_c, U_c = result.to_complete()``.

    Notes
    -----
    - Set ``droptol=0`` and ``lfil=None`` to obtain the exact LU factorization
      without pivoting when it exists.
    - When more than ``lfil`` entries pass the threshold, the ``lfil``
      largest are kept. Ties favor the smaller index.
    - An exact zero pivot ``u_kk`` is replaced by ``(1e-4 + droptol) * m``,
      where ``m`` is the sum of the absolute values of the original
      entries ``A[k, k+1:]`` and ``A[k+1:, k]`` divided by the
      number of off-diagonal entries of row ``k`` of ``U`` and column ``k``
      of ``L`` before dropping.  If that gives 0 the pivot is set to 1.
      The result records the count in ``n_pivot_replaced`` and the index of
      the first replacement in ``first_pivot_replaced`` (-1 if none).
    """
    rule = _drop_rule(drop)
    droptol = check_real(droptol, "droptol")
    if not isinstance(symmetrize_pattern, (bool, np.bool_)):
        raise TypeError("symmetrize_pattern must be a boolean")

    A = ensure_csr(A, finite=True)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix A must be square, got shape {A.shape}")
    n = A.shape[0]
    limit = n if lfil is None else min(n, check_int(lfil, "lfil"))
    dtype = get_dtype(A, dtype)
    if np.iscomplexobj(A.data) and dtype.kind != "c":
        raise ValueError(f"A is complex but dtype {dtype} is real")
    work_dtype = np.complex128 if dtype.kind == "c" else np.float64
    A = A.astype(work_dtype, copy=False)
    if symmetrize_pattern:
        A = _symmetrize_pattern(A)

    # ILUResult warns once for non-finite factors. A zero inverse pivot
    # also signals overflow, even if all stored values are finite.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if _backend._use_compiled(dtype, backend):
            arrays = _backend._core.iluc(*_backend._csr_args(A), n, droptol, limit, rule)
            result = _result_from_arrays(arrays, n, n, dtype)
        else:
            result = _factor(A, droptol, limit, rule, dtype)
    if (np.any(result.D == 0) and np.isfinite(result.D).all()
            and np.isfinite(result.L.data).all() and np.isfinite(result.U.data).all()):
        warnings.warn(
            "iluc: the factors overflowed to Inf/NaN. A may need pivoting "
            "or a reordering (see ilutp)",
            RuntimeWarning,
            stacklevel=2,
        )
    return result


def _symmetrize_pattern(A: csr_matrix) -> csr_matrix:
    """Add explicit zeros at the pattern of ``A^T`` that ``A`` lacks."""
    C = A.tocoo()
    r = np.concatenate([C.row, C.col])
    c = np.concatenate([C.col, C.row])
    v = np.concatenate([C.data, np.zeros(C.nnz, dtype=C.data.dtype)])
    # coo -> csr sums duplicates and keeps explicit zeros
    S = sparse.coo_matrix((v, (r, c)), shape=A.shape).tocsr()
    S.sort_indices()
    return S


def _factor(A: csr_matrix, tol: float, lfil: int, drop: int, dtype) -> ILUResult:
    """Build U by row and L by column, updating only the retained diagonal products."""
    n = A.shape[0]
    C = A.tocsc()
    C.sort_indices()
    piv = A.diagonal().copy()
    npiv, first = 0, -1
    strict = drop != _DROP_MATLAB
    U_idx: List[List[int]] = [[] for _ in range(n)]
    U_val: List[List[Any]] = [[] for _ in range(n)]
    L_idx: List[List[int]] = [[] for _ in range(n)]
    L_val: List[List[Any]] = [[] for _ in range(n)]
    # Each active column or row is queued at its next unprocessed entry.
    l_row: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    u_col: List[List[Tuple[int, int]]] = [[] for _ in range(n)]

    def contributions(k, waiting, indices, values):
        active = waiting[k]
        if strict:
            active.reverse()  # ITSOL traverses each linked list head first.
        else:
            active.sort()
        for j, pos in active:
            if pos + 1 < len(indices[j]):
                waiting[indices[j][pos + 1]].append((j, pos + 1))
            yield j, values[j][pos]
        active.clear()

    inv_piv = [0.0] * n

    estimator = _InverseNormEstimator(n, drop) if drop >= _DROP_INVNORM else None
    blend_keep = 1.0 - _BLEND

    for k in range(n):
        # Row k of U: A(k, k+1:) - sum_j L(k, j) U(j, k+1:)
        row = slice(A.indptr[k], A.indptr[k + 1])
        cols, vals = A.indices[row], A.data[row]
        wu = {int(j): v for j, v in zip(cols, vals) if j > k}
        for j, lkj in contributions(k, l_row, L_idx, L_val):
            idx, val = U_idx[j], U_val[j]
            for p in range(bisect_right(idx, k), len(idx)):
                c = idx[p]
                if c in wu:
                    wu[c] -= lkj * val[p]
                else:
                    wu[c] = -(lkj * val[p])

        # Unscaled column k of L: A(k+1:, k) - sum_j L(k+1:, j) U(j, k)
        col = slice(C.indptr[k], C.indptr[k + 1])
        rows, entries = C.indices[col], C.data[col]
        wl = {int(i): v for i, v in zip(rows, entries) if i > k}
        for j, ujk in contributions(k, u_col, U_idx, U_val):
            idx, val = L_idx[j], L_val[j]
            for p in range(bisect_right(idx, k), len(idx)):
                r = idx[p]
                if r in wl:
                    wl[r] -= val[p] * ujk
                else:
                    wl[r] = -(val[p] * ujk)

        pivot = piv[k]
        if pivot == 0:
            count = len(wl) + len(wu)
            size = _sum_abs(vals[cols > k]) + _sum_abs(entries[rows > k])
            pivot = (1.0e-4 + tol) * (size / count) if count else 0.0
            if pivot == 0:
                pivot = 1.0
            pivot = A.dtype.type(pivot)
            if npiv == 0:
                first = k
            npiv += 1
        diag = abs(pivot)
        diag_tol = abs(pivot * tol)
        inv = 1.0 / pivot
        inv_piv[k] = inv

        if drop == _DROP_MATLAB:
            thr_l = tol * _norm2(entries)
            thr_u = tol * _norm2(vals)
        elif drop == _DROP_STANDARD:
            thr_l = thr_u = blend_keep * diag_tol
        elif drop == _DROP_AVERAGE:
            thr_l = blend_keep * (_sum_abs(wl.values(), diag) / (1.0 + len(wl)) * tol)
            thr_u = blend_keep * (_sum_abs(wu.values(), diag) / (1.0 + len(wu)) * tol)
        else:
            sl, su = estimator.scales(k, inv, wl, wu)
            thr_l = _BLEND * diag_tol + blend_keep * (tol * diag / sl)
            thr_u = _BLEND * diag_tol + blend_keep * (tol / su)

        u_keep = _select(wu, thr_u, lfil, strict)
        l_keep = _select(wl, thr_l, lfil, strict)
        if estimator is not None:
            estimator.update(k, inv, wl, l_keep, wu, u_keep)

        u_vals = [wu[c] for c in u_keep]
        l_vals = [wl[r] * inv for r in l_keep]
        U_idx[k], U_val[k] = u_keep, u_vals
        L_idx[k], L_val[k] = l_keep, l_vals
        if u_keep:
            u_col[u_keep[0]].append((k, 0))
        if l_keep:
            l_row[l_keep[0]].append((k, 0))

        # Only retained entries contribute to the update u_mm -= l_mk u_km.
        if len(l_keep) < len(u_keep):
            short, other = l_keep, set(u_keep)
        else:
            short, other = u_keep, set(l_keep)
        for m in short:
            if m in other:
                piv[m] -= wl[m] * wu[m] * inv

    result = _to_result(n, L_idx, L_val, U_idx, U_val, inv_piv, dtype)
    result.n_pivot_replaced = npiv
    result.first_pivot_replaced = first
    return result


def _to_result(n, L_idx, L_val, U_idx, U_val, inv_piv, dtype) -> ILUResult:
    def stack(idx, val):
        ptr = np.zeros(n + 1, dtype=np.int64)
        ptr[1:] = np.cumsum([len(x) for x in idx])
        ind = np.fromiter((i for x in idx for i in x), dtype=np.int64, count=int(ptr[-1]))
        dat = np.array([v for x in val for v in x], dtype=dtype).reshape(-1)
        return dat, ind, ptr

    U = csr_matrix(stack(U_idx, U_val), shape=(n, n), dtype=dtype)
    L = sparse.csc_matrix(stack(L_idx, L_val), shape=(n, n), dtype=dtype).tocsr()
    L.sort_indices()
    return ILUResult(L, np.array(inv_piv, dtype=dtype), U, n=n, nB=n, backend="python")
