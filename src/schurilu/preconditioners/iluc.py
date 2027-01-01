from __future__ import annotations

import heapq
import warnings
from bisect import bisect_right
from numbers import Integral
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csr_matrix, spmatrix

from schurilu import backend as _backend
from schurilu._params import check_int, check_real
from schurilu.preconditioners._base import (
    ILUResult,
    _ZERO_ROW_PIVOT,
    _TypicalSize,
    _factor_input,
    _magnitudes,
    _reciprocal,
    _replacement_pivot,
    _result_from_arrays,
    _row_norm2,
    _vanishing,
    _warn_replaced_pivots,
    _warn_unstable_solve,
)

_BLEND = 0.1
# Rounding error of a pivot in units of eps times the sum of the magnitudes of its terms.
_ROUNDING = 16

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
    total = start
    for v in values:
        total += abs(v)
    return total


def _average_threshold(work, pivot, tol):
    total = _sum_abs(work.values(), abs(pivot))
    scale = 1.
    if np.isinf(total):
        scale = np.finfo(pivot.dtype).tiny
        total = _sum_abs((v * scale for v in work.values()), abs(pivot * scale))
    return (1 - _BLEND) * (total / (1 + len(work)) * tol) / scale


def _select(work: Dict[int, Any], threshold: float, lfil: int, strict: bool) -> List[int]:
    size = {i: abs(v) for i, v in work.items()}
    keep = [i for i, a in size.items() if (a > threshold if strict else a >= threshold)]
    if len(keep) > lfil:
        keep = heapq.nlargest(lfil, keep, key=lambda i: (size[i], -i))
    return sorted(keep)


class _InverseNormEstimator:

    def __init__(self, n: int, rule: int) -> None:
        self.rule = rule
        start = 1.0 if rule == _DROP_INVNORM else 0.0
        self.eL = [start] * n
        self.eU = [start] * n

    @staticmethod
    def _pick_sign(e: Any) -> Any:
        return 1 - e if abs(1 - e) > abs(-1 - e) else -1 - e

    @staticmethod
    def _pick_greedy(e: Any, inv_pivot: Any, work: Dict[int, Any], est: List[Any]) -> Any:
        x1, x2 = 1 - e, -1 - e
        t1, t2 = x1 * inv_pivot, x2 * inv_pivot
        s1 = s2 = 0.0
        for m, w in work.items():
            s1 += abs(est[m] + w * t1)
            s2 += abs(est[m] + w * t2)
        return x1 if s1 > s2 else x2

    def scales(self, k: int, inv_pivot: Any,
               wl: Dict[int, Any], wu: Dict[int, Any]) -> Tuple[float, float]:
        eL, eU = self.eL, self.eU
        if self.rule == _DROP_INVNORM_SIGN:
            eL[k] = self._pick_sign(eL[k])
            eU[k] = self._pick_sign(eU[k])
        elif self.rule == _DROP_INVNORM_GREEDY:
            eL[k] = self._pick_greedy(eL[k], inv_pivot, wl, eL)
            eU[k] = self._pick_greedy(eU[k], inv_pivot, wu, eU)
        return max(1.0, abs(eL[k])), max(1.0, abs(eU[k]))

    def update(self, k: int, inv_pivot: Any, wl: Dict[int, Any], l_keep: List[int],
               wu: Dict[int, Any], u_keep: List[int]) -> None:
        eL, eU = self.eL, self.eU
        sign = -1 if self.rule == _DROP_INVNORM else 1
        t = sign * eL[k] * inv_pivot
        for m in l_keep:
            eL[m] += wl[m] * t
        t = sign * eU[k] * inv_pivot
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
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUResult:
    """Compute a Crout ILU with row and column dropping."""
    rule = _drop_rule(drop)
    droptol = check_real(droptol, "droptol")
    if not isinstance(symmetrize_pattern, (bool, np.bool_)):
        raise TypeError("symmetrize_pattern must be a boolean")

    A, dtype = _factor_input(A, dtype, double_work=True, check_finite=check_finite)
    n = A.shape[0]
    limit = n if lfil is None else min(n, check_int(lfil, "lfil"))
    if symmetrize_pattern:
        A = _symmetrize_pattern(A)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if _backend._use_compiled(dtype, backend):
            arrays = _backend._core.iluc(*_backend._csr_args(A), n, droptol, limit, rule,
                                            float(np.finfo(dtype).max), float(np.finfo(dtype).eps))
            result = _result_from_arrays(arrays, n, n, dtype)
        else:
            result = _factor(A, droptol, limit, rule, dtype)
    if (np.any(result.D == 0) and np.isfinite(result.D).all()
            and np.isfinite(result.L.data).all() and np.isfinite(result.U.data).all()):
        warnings.warn(
            "iluc: the factors overflowed",
            RuntimeWarning,
            stacklevel=2,
        )
    _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "iluc")
    if check_stability:
        _warn_unstable_solve(result, "iluc")
    return result


def _symmetrize_pattern(A: csr_matrix) -> csr_matrix:
    C = A.tocoo()
    r = np.concatenate([C.row, C.col])
    c = np.concatenate([C.col, C.row])
    v = np.concatenate([C.data, np.zeros(C.nnz, dtype=C.data.dtype)])
    S = sparse.coo_matrix((v, (r, c)), shape=A.shape).tocsr()
    S.sort_indices()
    return S


def _largest(entries, ptr):
    """The largest magnitude in each row (or column)."""
    out = np.zeros(len(ptr) - 1, dtype=np.finfo(entries.dtype).dtype)
    full = np.flatnonzero(np.diff(ptr))
    if full.size:
        out[full] = np.maximum.reduceat(_magnitudes(entries), ptr[full])
    return out


def _buries(work, pivot, others, size):
    """Whether elimination with this pivot buries the entries of a later row (or column) of A."""
    largest = max(others.values(), default=0.)
    return any(w / pivot * largest > size[j] for j, w in work.items())


def _factor(A: csr_matrix, tol: float, lfil: int, drop: int, dtype) -> ILUResult:
    n = A.shape[0]
    C = A.tocsc()
    C.sort_indices()
    piv = A.diagonal().copy()
    limits = np.finfo(dtype)
    eps = np.float64(limits.eps)
    # The largest entries of the rows and columns of A times eps, and the sums of the magnitudes of
    # the terms of each pivot times the working precision, which bound its rounding error.
    row_max, col_max = (_largest(X.data * eps, X.indptr) for X in (A, C))
    unit = np.finfo(piv.dtype).eps
    terms = _magnitudes(piv * unit)
    typical = _TypicalSize(A.data)
    npiv, first = 0, -1
    strict = drop != _DROP_MATLAB
    U_idx: List[List[int]] = [[] for _ in range(n)]
    U_val: List[List[Any]] = [[] for _ in range(n)]
    L_idx: List[List[int]] = [[] for _ in range(n)]
    L_val: List[List[Any]] = [[] for _ in range(n)]
    l_row: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    u_col: List[List[Tuple[int, int]]] = [[] for _ in range(n)]

    def contributions(k, waiting, indices, values):
        active = waiting[k]
        if strict:
            active.reverse()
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
        # Below this a pivot has no correct digits and can stand for an exact zero.
        size_k, rounding = abs(pivot), _ROUNDING * terms[k]
        lost, buried = _vanishing(pivot, limits) or size_k < rounding, False
        if not lost and size_k < min(row_max[k], col_max[k]):
            wu_eps, wl_eps = ({j: abs(v * eps) for j, v in w.items()} for w in (wu, wl))
            buried = (_buries(wl_eps, size_k, wu_eps, row_max)
                      and _buries(wu_eps, size_k, wl_eps, col_max))
        if lost or buried:
            if size_k < rounding:
                pivot = piv.dtype.type(0)  # the phase of a rounding error is random
            # An accurate pivot that is too small to use gets a size that does not grow with tol.
            factor, count = 1.0e-4 if buried else 1.0e-4 + tol, len(wl) + len(wu)
            rest = [vals[cols > k], entries[rows > k]]
            if not any(v.any() for v in rest):
                # Nothing beyond the pivot: use the rest of the row and column of A.
                rest = [vals[cols != k], entries[rows != k]]
                factor, count = _ZERO_ROW_PIVOT, len(rest[0]) + len(rest[1])
            scale = 1.
            total = _sum_abs(rest[0]) + _sum_abs(rest[1])
            if np.isinf(total):
                scale = limits.tiny
                total = _sum_abs(rest[0] * scale) + _sum_abs(rest[1] * scale)
            size = 0.
            if total > 0:
                size = factor * (total / count) / scale
            elif pivot == 0:
                size = typical.times(_ZERO_ROW_PIVOT)
            pivot = _replacement_pivot(pivot, max(size, rounding), limits)
            # Take the sign with which more of the later pivots grow instead of cancelling.
            inv, grow = _reciprocal(pivot), 0
            for j in wl.keys() & wu.keys():
                update = wl[j] * inv * wu[j]
                plus, minus = abs(piv[j] - update), abs(piv[j] + update)
                grow += int(plus > minus) - int(plus < minus)
            if grow < 0:
                pivot = -pivot
            if npiv == 0:
                first = k
            npiv += 1
        diag_tol = abs(pivot * tol)
        inv = _reciprocal(pivot)
        inv_piv[k] = inv

        if drop == _DROP_MATLAB:
            thr_l = _row_norm2(entries, tol)
            thr_u = _row_norm2(vals, tol)
        elif drop == _DROP_STANDARD:
            thr_l = thr_u = blend_keep * diag_tol
        elif drop == _DROP_AVERAGE:
            thr_l = _average_threshold(wl, pivot, tol)
            thr_u = _average_threshold(wu, pivot, tol)
        else:
            assert estimator is not None
            sl, su = estimator.scales(k, inv, wl, wu)
            thr_l = _BLEND * diag_tol + blend_keep * (diag_tol / sl)
            thr_u = _BLEND * diag_tol + blend_keep * (diag_tol / su)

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

        upper = set(u_keep)
        for m, multiplier in zip(l_keep, l_vals):
            if m in upper:
                term = multiplier * wu[m]
                piv[m] -= term
                terms[m] += abs(term * unit)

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
