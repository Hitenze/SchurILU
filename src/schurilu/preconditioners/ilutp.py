# SPDX-FileCopyrightText: 2026 Tianshi Xu
# SPDX-License-Identifier: LGPL-2.1-only

from __future__ import annotations

import heapq
import numbers
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, spmatrix

from schurilu import backend as _backend
from schurilu._operators import csr, native_solve
from schurilu.preconditioners._base import (
    ILUResult, _TypicalSize, _ZERO_ROW_PIVOT, _factor_input, _magnitudes, _reciprocal,
    _subtract_scaled, _replacement_pivot, _vanishing, _warn_replaced_pivots, _warn_unstable_solve,
)

__all__ = ["ilutp", "ILUTPResult"]


@native_solve
class ILUTPResult(ILUResult):

    _nonfinite_message = "ilutp: factors contain NaN or Inf"

    def __init__(self, L, D, U, perm, npivots=0, nzero_pivots=0, *, backend=None, first_zero=-1):
        super().__init__(L, D, U, backend=backend)
        self.perm = perm
        iperm = np.empty_like(perm)
        iperm[perm] = np.arange(perm.size, dtype=perm.dtype)
        self.iperm = iperm
        self.npivots = int(npivots)
        self.nzero_pivots = self.n_pivot_replaced = int(nzero_pivots)
        self.first_pivot_replaced = int(first_zero)

    def _native(self, dtype):
        return ("permute", None, self.perm, super()._native(dtype))

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        z = super().solve(b)
        x = np.empty_like(z)
        x[self.perm] = z
        return x

    def __repr__(self) -> str:
        return (f"ILUTPResult(n={self.n}, nnz(L)={self.L.nnz}, nnz(U)={self.U.nnz}, "
                f"npivots={self.npivots}, dtype={self.dtype})")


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
    n = A.shape[0]
    counts = np.diff(A.indptr)
    out = np.zeros(n, dtype=np.float64)
    if not A.nnz:
        return out
    order = np.argsort(-counts, kind="stable")
    neg_sorted = -counts[order]
    starts = A.indptr[:-1][order]
    acc = np.zeros(n, dtype=np.float64)
    with np.errstate(over="ignore"):
        absd = _magnitudes(A.data).astype(np.float64)
        for k in range(int(counts.max())):
            m = int(np.searchsorted(neg_sorted, -k, side="left"))
            acc[:m] += absd[starts[:m] + k]
    nonempty = counts[order] > 0
    out[order[nonempty]] = acc[nonempty] / counts[order][nonempty]
    return out


def _largest(idx: npt.NDArray[np.int64], val: npt.NDArray[Any], k: int):
    if idx.size <= k:
        return idx, val
    order = np.lexsort((idx, -_magnitudes(val)))[:k]
    return idx[order], val[order]


def ilutp(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Union[float, Sequence[float]] = 1e-2,
    lfil: Union[int, Sequence[int]] = 100,
    permtol: float = 0.1,
    mband: Optional[int] = None,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUTPResult:
    """Factor A[:, perm] using threshold dropping and column pivoting."""
    tol_L, tol_U = _pair("droptol", droptol, _real_nonneg)
    lfil_L, lfil_U = _pair("lfil", lfil, _int_nonneg)
    permtol = _real_nonneg("permtol", permtol)
    if mband is not None:
        mband = _int_nonneg("mband", mband)

    A, dtype = _factor_input(A, dtype, check_finite=check_finite)
    n = A.shape[0]
    band = n if mband is None else mband
    if _backend._use_compiled(dtype, backend):
        lp, lj, la, up, uj, ua, d, perm, swaps, zeros, first = _backend._core.ilutp(
            *csr(A, dtype), n, tol_L, tol_U, min(n, lfil_L), min(n, lfil_U),
            permtol, min(n, band),
        )
        L = csr_matrix((la, lj, lp), shape=A.shape)
        U = csr_matrix((ua, uj, up), shape=A.shape)
        result = ILUTPResult(L, d, U, perm, swaps, zeros, backend="cpp", first_zero=first)
        _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "ilutp")
        if check_stability:
            _warn_unstable_solve(result, "ilutp")
        return result
    pivoting = permtol > 0 and band > 0

    indptr, indices, data = A.indptr, A.indices, A.data
    tnorm = _row_means(A)

    w = np.zeros(n, dtype=dtype)
    mark = np.zeros(n, dtype=bool)
    col = np.arange(n, dtype=np.int64)
    pos = np.arange(n, dtype=np.int64)
    dinv = np.zeros(n, dtype=dtype)

    L_cols: List[npt.NDArray[np.int64]] = []
    L_vals: List[npt.NDArray[Any]] = []
    U_cols: List[npt.NDArray[np.int64]] = []
    U_vals: List[npt.NDArray[Any]] = []

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        npiv, nzero, first = _factor(n, indptr, indices, data, tnorm, w, mark, col, pos, dinv,
                              L_cols, L_vals, U_cols, U_vals, tol_L, tol_U, lfil_L, lfil_U,
                              permtol, band, pivoting, dtype)

    L = _pack(L_cols, L_vals, n, dtype)
    U_pos = [pos[c] for c in U_cols]
    for r in range(n):
        if U_pos[r].size > 1:
            o = np.argsort(U_pos[r])
            U_pos[r], U_vals[r] = U_pos[r][o], U_vals[r][o]
    U = _pack(U_pos, U_vals, n, dtype)
    result = ILUTPResult(L, dinv, U, col, npiv, nzero, backend="python", first_zero=first)
    _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "ilutp")
    if check_stability:
        _warn_unstable_solve(result, "ilutp")
    return result


def _factor(n, indptr, indices, data, tnorm, w, mark, col, pos, dinv,
            L_cols, L_vals, U_cols, U_vals, tol_L, tol_U, lfil_L, lfil_U,
            permtol, band, pivoting, dtype):
    zero = dtype.type(0)
    limits = np.finfo(dtype)
    typical = _TypicalSize(data[:indptr[-1]])
    npiv = 0
    nzero = 0
    first = -1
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
                _subtract_scaled(w, q, fact, U_vals[j])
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
        mean, divisor = tnorm[i], 1.
        half = dtype.kind == "c" and mean >= np.finfo(dtype).max / max(1, e - s)
        if np.isinf(mean):
            divisor = np.finfo(dtype).tiny
            scaled = _magnitudes(data[s:e] * divisor)
            mean = np.cumsum(scaled, dtype=np.float64)[-1] / (e - s)
        if ua.size:
            mark[ua] = False
            w[ua] = zero
            magnitudes = _magnitudes(uv * .5 if half else uv)
            threshold = tol_U * (mean * .5 if half else mean) / divisor
            keep = (uv != 0) if half and threshold == 0 else (
                magnitudes.astype(np.float64, copy=False) > threshold
            )
            ua, uv = ua[keep], uv[keep]
        if ua.size:
            order = np.lexsort((ua, -magnitudes[keep]))[:lfil_U]
            ua, uv = ua[order], uv[order]

        if pivoting and ua.size:
            cand = np.flatnonzero(ua - i < band)
            if cand.size:
                k = int(cand[0])
                big = abs(uv[k])
                small = abs(diag)
                if np.isinf(big):
                    big, small = abs(uv[k] * .5), abs(diag * .5)
                if big > small and big * permtol > small:
                    jpos = int(ua[k])
                    uv[k], diag = diag, uv[k]
                    ci, cj = col[i], col[jpos]
                    col[i], col[jpos] = cj, ci
                    pos[cj], pos[ci] = i, jpos
                    npiv += 1

        if _vanishing(diag, limits):
            size = ((1e-4 + tol_U) * mean / divisor if mean > 0
                    else typical.times(_ZERO_ROW_PIVOT))
            diag = _replacement_pivot(diag, size, limits)
            if nzero == 0:
                first = i
            nzero += 1
        dinv[i] = _reciprocal(diag)
        U_cols.append(col[ua])
        U_vals.append(uv)
    return npiv, nzero, first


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
