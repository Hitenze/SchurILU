# SPDX-FileCopyrightText: 2026 Tianshi Xu
# SPDX-License-Identifier: LGPL-2.1-only

from __future__ import annotations

import heapq
from fractions import Fraction
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend
from schurilu._operators import apply_native, csr, described, native_solve
from schurilu._params import check_int, check_real
from schurilu.preconditioners._base import (
    _on_gpu,
    _magnitudes, _reciprocal, _replacement_pivot, _row_mean_abs, _subtract_scaled, _vanishing,
    _warn_replaced_pivots,
)
from schurilu.reordering.ddpq import ddpq
from schurilu.utils._helpers import _canonical_csr, _check_finite, ensure_csr, get_dtype

__all__ = ["ARMSLastLevel", "ARMSLevel", "ARMSResult", "arms", "ddpq_ordering"]

_ITSOL_DROPCOEF = (1.6, 1.6, 1.6, 1.6, 0.004, 0.004, 0.004)
_DROPTOL_NAMES = ("L", "U", "L^{-1}F", "EU^{-1}", "Schur", "last L", "last U")


def _keep_largest(cols, vals, limit):
    m = cols.size
    if m > limit:
        order = np.lexsort((cols, -_magnitudes(vals)))[:limit]
        cols = cols[order]
        vals = vals[order]
    if cols.size > 1:
        order = np.argsort(cols, kind="stable")
        cols = cols[order]
        vals = vals[order]
    return cols, vals


def _rows_of(M):
    ip, ix, dv = M.indptr, M.indices, M.data
    return [(ix[ip[i] : ip[i + 1]], dv[ip[i] : ip[i + 1]]) for i in range(M.shape[0])]


def _pack_rows(rows_c, rows_v, nrows, ncols, dtype):
    counts = np.fromiter((c.size for c in rows_c), dtype=np.int64, count=nrows)
    indptr = np.zeros(nrows + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    if indptr[-1]:
        indices = np.concatenate(rows_c).astype(np.int64, copy=False)
        data = np.concatenate(rows_v).astype(dtype, copy=False)
    else:
        indices = np.zeros(0, dtype=np.int64)
        data = np.zeros(0, dtype=dtype)
    M = csr_matrix((data, indices, indptr), shape=(nrows, ncols))
    M.has_sorted_indices = True
    return M


def _rowsum_sequential(indptr, vals):
    n = indptr.size - 1
    lens = np.diff(indptr)
    out = np.zeros(n, dtype=vals.dtype)
    if n == 0 or vals.size == 0:
        return out
    order = np.argsort(-lens, kind="stable")
    slens = lens[order]
    starts = indptr[:-1][order]
    neg = -slens
    for k in range(int(slens[0])):
        m = int(np.searchsorted(neg, -k, side="left"))
        idx = order[:m]
        out[idx] += vals[starts[:m] + k]
    return out


def _permute(S, p, q):
    C = S.tocoo()
    out = csr_matrix((C.data, (p[C.row], q[C.col])), shape=S.shape)
    out.sum_duplicates()
    return out


def _scale(S, axis):
    index = S.indices if axis else np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
    sums = np.zeros(S.shape[axis])
    with np.errstate(over="ignore"):
        np.add.at(sums, index, _magnitudes(S.data))
        d = np.divide(1., sums, out=np.ones_like(sums), where=sums != 0)
    if np.isinf(sums).any():
        tiny = np.finfo(S.dtype).tiny
        for i in np.flatnonzero(np.isinf(sums)):
            entries = S.data[index == i]
            d[i] = tiny / np.cumsum(_magnitudes(entries * tiny), dtype=np.float64)[-1]
    d[np.isinf(d)] = np.finfo(float).max
    out = S.copy()
    out.data = S.data * d[index]
    return d, out


def ddpq_ordering(S: spmatrix, tol: float, scan: str = "c") -> Tuple[np.ndarray, np.ndarray, int]:
    """Return old-to-new ddPQ permutations and the leading block size."""
    S = ensure_csr(S, finite=True)
    if S.shape[0] != S.shape[1]:
        raise ValueError("ddpq_ordering: matrix must be square")
    if S.shape[0]:
        if np.any(np.diff(S.indptr) == 0):
            raise ValueError("ddpq_ordering: matrix has an empty row")
        if not np.logical_or.reduceat(S.data != 0, S.indptr[:-1]).all():
            raise ValueError("ddpq_ordering: matrix has a zero row")
    p, q, nB = ddpq(S, tol=tol, scan=scan)
    return np.argsort(p), np.argsort(q), nB


def _fractions(z):
    """The real and the imaginary part as exact fractions."""
    return Fraction(*z.real.as_integer_ratio()), Fraction(*z.imag.as_integer_ratio())


def _minus_product(x, a, b):
    """x - a * b without rounding, as fractions."""
    (ar, ai), (br, bi) = _fractions(a), _fractions(b)
    return x[0] - ar * br + ai * bi, x[1] - ar * bi - ai * br


def _pilu(B, F, E, C, droptol, lfil, scaled, dtype):
    limits = np.finfo(dtype)
    replaced = []
    coupling_noise: List[Any] = []  # eps times the sums of the rows of W
    nB = B.shape[0]
    nC = C.shape[0]
    drop0, drop1, drop2, drop3, drop4 = droptol[:5]
    fil0, fil1, fil2, fil3, fil4 = lfil[:5]

    w = np.zeros(nB, dtype=dtype)
    mark = np.zeros(nB, dtype=bool)
    w2 = np.zeros(nC, dtype=dtype)
    mark2 = np.zeros(nC, dtype=bool)

    L_c: List[np.ndarray] = []
    L_v: List[np.ndarray] = []
    U_c: List[np.ndarray] = []
    U_v: List[np.ndarray] = []
    W_c: List[np.ndarray] = []
    W_v: List[np.ndarray] = []
    piv = np.zeros(nB, dtype=dtype)
    dinv = np.zeros(nB, dtype=dtype)
    Brows = _rows_of(B)
    Frows = _rows_of(F)

    def row_size(left, right):
        # Scaled rows have size about one; other rows need the mean of |a_ij|.
        return 1 if scaled else _row_mean_abs(np.concatenate([left, right]))

    def cancelled(cols, vals, cc, cv, multipliers, before):
        # Whether rounding errors explain each entry. If no operation was rounded, a small entry is
        # exact and stays. An elimination or scaled rows can have rounded the terms before.
        half = limits.eps / 2
        rounded = scaled or any(L_c[j].size or U_c[j].size for j, _ in multipliers)
        errors = np.zeros(cols.size, dtype=limits.dtype)
        exact = [_fractions(0.)] * cols.size
        where = np.searchsorted(cols, cc)
        errors[where] += _magnitudes(cv * half)
        for at, v in zip(where.tolist(), cv):
            exact[at] = _fractions(v)
        for j, fact in multipliers:
            rounded = rounded or any(_minus_product(_fractions(before[j]), fact, piv[j]))
            term = np.zeros_like(W_v[j])
            _subtract_scaled(term, slice(None), fact, W_v[j])
            where = np.searchsorted(cols, W_c[j])
            errors[where] += _magnitudes(term * half)
            for at, v in zip(where.tolist(), W_v[j]):
                exact[at] = _minus_product(exact[at], fact, v)
        left = np.array([_minus_product(x, 1., v) for x, v in zip(exact, vals)], dtype=float)
        errors += np.hypot(*left.astype(limits.dtype).T)
        return bool((rounded or left.any()) and (_magnitudes(vals) <= 2 * errors).all())

    for i in range(nB):
        bc, bv = Brows[i]
        if not np.any(bv != 0):
            raise ValueError(f"arms: zero row {i} in a B block")
        mark[bc] = True
        w[bc] = bv
        if not mark[i]:
            mark[i] = True
            w[i] = 0
        heap = bc[bc < i].tolist()
        heapq.heapify(heap)
        upper = bc[bc > i].tolist()
        fc, fv = Frows[i]
        mark2[fc] = True
        w2[fc] = fv
        touched2 = fc.tolist()
        lc: List[int] = []
        lv: List[Any] = []
        while heap:
            j = heapq.heappop(heap)
            fact = w[j] * dinv[j]
            mark[j] = False
            w[j] = 0
            if abs(fact) > drop0:
                uc, uv = U_c[j], U_v[j]
                if uc.size:
                    new = uc[~mark[uc]]
                    if new.size:
                        mark[new] = True
                        w[new] = 0
                        for c in new.tolist():
                            if c < i:
                                heapq.heappush(heap, c)
                            else:
                                upper.append(c)
                    _subtract_scaled(w, uc, fact, uv)
                cols, values = W_c[j], W_v[j]
                if cols.size:
                    new = cols[~mark2[cols]]
                    if new.size:
                        mark2[new] = True
                        w2[new] = 0
                        touched2.extend(new.tolist())
                    _subtract_scaled(w2, cols, fact, values)
                lc.append(j)
                lv.append(fact)
        lcols = np.asarray(lc, dtype=np.int64)
        lvals = np.asarray(lv, dtype=dtype)
        lcols, lvals = _keep_largest(lcols, lvals, fil0)
        L_c.append(lcols)
        L_v.append(lvals)
        t = w[i]
        tnorm = abs(t)
        ucols = np.asarray(upper, dtype=np.int64)
        uvals = w[ucols]
        keep = _magnitudes(uvals) > drop1 * tnorm
        ucols, uvals = _keep_largest(ucols[keep], uvals[keep], fil1 - 1)
        U_c.append(ucols)
        U_v.append(uvals.copy())
        if _vanishing(t, limits):
            t = _replacement_pivot(t, limits.dtype.type(0.0001 + drop1) * row_size(bv, fv), limits)
            replaced.append(i)
        piv[i] = t
        dinv[i] = _reciprocal(t)
        wcols = np.asarray(touched2, dtype=np.int64)
        wvals = w2[wcols]
        keep = _magnitudes(wvals) > drop2 * tnorm
        wcols, wvals = _keep_largest(wcols[keep], wvals[keep], fil2)
        W_c.append(wcols)
        W_v.append(wvals.copy())
        coupling_noise.append(_magnitudes(wvals).sum() * limits.eps)
        mark[i] = False
        w[i] = 0
        if upper:
            ua = np.asarray(upper, dtype=np.int64)
            mark[ua] = False
            w[ua] = 0
        if touched2:
            ta = np.asarray(touched2, dtype=np.int64)
            mark2[ta] = False
            w2[ta] = 0

    S_c: List[np.ndarray] = []
    S_v: List[np.ndarray] = []
    Erows = _rows_of(E)
    Crows = _rows_of(C)
    for i in range(nC):
        ec, ev = Erows[i]
        mark[ec] = True
        w[ec] = ev
        heap = ec.tolist()
        heapq.heapify(heap)
        gc: List[int] = []
        gv: List[Any] = []
        before = {}  # the entries that the multipliers eliminate
        while heap:
            j = heapq.heappop(heap)
            fact = w[j] * dinv[j]
            before[j] = w[j]
            mark[j] = False
            w[j] = 0
            if abs(fact) > drop3:
                uc, uv = U_c[j], U_v[j]
                if uc.size:
                    new = uc[~mark[uc]]
                    if new.size:
                        mark[new] = True
                        w[new] = 0
                        for c in new.tolist():
                            heapq.heappush(heap, c)
                    _subtract_scaled(w, uc, fact, uv)
                gc.append(j)
                gv.append(fact)
        gcols = np.asarray(gc, dtype=np.int64)
        gvals = np.asarray(gv, dtype=dtype)
        if gcols.size > fil3:
            gcols, gvals = _keep_largest(gcols, gvals, fil3)
        cc, cv = Crows[i]
        cv = cv.astype(dtype, copy=False)
        mark2[cc] = True
        w2[cc] = cv
        touched2 = cc.tolist()
        multipliers = list(zip(gcols.tolist(), gvals.tolist()))
        noise = _magnitudes(cv).sum() * limits.eps
        for j, fact in multipliers:
            noise += abs(fact) * coupling_noise[j]
            wc, wv = W_c[j], W_v[j]
            if wc.size:
                new = wc[~mark2[wc]]
                if new.size:
                    mark2[new] = True
                    w2[new] = 0
                    touched2.extend(new.tolist())
                _subtract_scaled(w2, wc, fact, wv)
        scols = np.sort(np.asarray(touched2, dtype=np.int64))
        svals = w2[scols].copy()
        if touched2:
            mark2[scols] = False
            w2[scols] = 0
        with np.errstate(over="ignore"):
            a = _magnitudes(svals)
            tnorm = float(np.cumsum(a)[-1]) if a.size else 0.
        if (0 < tnorm <= 2 * (1 + len(multipliers)) * noise
                and cancelled(scols, svals, cc, cv, multipliers, before)):
            tnorm = 0.
        if np.isinf(tnorm):
            a = _magnitudes(svals * np.finfo(dtype).tiny)
            tnorm = float(np.cumsum(a)[-1])
        if tnorm == 0.0:
            scols, svals = scols[:0], svals[:0]
        else:
            tmax = float(a.max())
            tabs = drop4 * (tmax / tnorm) * tmax / a.size
            keep = a > tabs
            scols, svals = scols[keep], svals[keep]
        scols, svals = _keep_largest(scols, svals, fil4)
        if not scols.size:
            scols = np.array([i], dtype=np.int64)
            svals = np.full(1, row_size(ev, cv), dtype=dtype)
            replaced.append(nB + i)
        S_c.append(scols)
        S_v.append(svals)

    L = _pack_rows(L_c, L_v, nB, nB, dtype)
    U = _pack_rows(U_c, U_v, nB, nB, dtype)
    S = _pack_rows(S_c, S_v, nC, nC, dtype)
    return L, piv, dinv, U, S, (len(replaced), replaced[0] if replaced else -1)


def _ilut_last(S, drop5, drop6, fil5, fil6, pivot, permtol, dtype):
    n = S.shape[0]
    limits = np.finfo(dtype)
    replaced = []
    rows = _rows_of(S)
    w = np.zeros(n, dtype=dtype)
    mark = np.zeros(n, dtype=bool)
    iperm = np.arange(n, dtype=np.int64)
    iprev = np.arange(n, dtype=np.int64)
    L_c: List[np.ndarray] = []
    L_v: List[np.ndarray] = []
    U_c: List[np.ndarray] = []
    U_v: List[np.ndarray] = []
    piv = np.zeros(n, dtype=dtype)
    dinv = np.zeros(n, dtype=dtype)
    npiv = 0
    with np.errstate(over="ignore"):
        rowsums = _rowsum_sequential(S.indptr, _magnitudes(S.data))
    for i in range(n):
        rc, rv = rows[i]
        rowsum = float(rowsums[i])
        if rowsum == 0.0:
            raise ValueError(f"arms: zero row {i} in the last Schur complement")
        divisor = 1.
        if np.isinf(rowsum):
            divisor = np.finfo(rv.dtype).tiny
            rowsum = np.cumsum(_magnitudes(rv * divisor), dtype=np.float64)[-1]
        avg = rowsum / rv.size
        pc = iprev[rc] if pivot else rc
        mark[pc] = True
        w[pc] = rv
        if not mark[i]:
            mark[i] = True
            w[i] = 0
        heap = pc[pc < i].tolist()
        heapq.heapify(heap)
        upper = pc[pc > i].tolist()
        lc: List[int] = []
        lv: List[Any] = []
        while heap:
            j = heapq.heappop(heap)
            fact = w[j] * dinv[j]
            mark[j] = False
            w[j] = 0
            if abs(fact) > drop5:
                uc = U_c[j]
                if uc.size:
                    uc = iprev[uc] if pivot else uc
                    new = uc[~mark[uc]]
                    if new.size:
                        mark[new] = True
                        w[new] = 0
                        for c in new.tolist():
                            if c < i:
                                heapq.heappush(heap, c)
                            else:
                                upper.append(c)
                    _subtract_scaled(w, uc, fact, U_v[j])
                lc.append(j)
                lv.append(fact)
        lcols, lvals = _keep_largest(np.asarray(lc, dtype=np.int64), np.asarray(lv, dtype=dtype), fil5)
        L_c.append(lcols)
        L_v.append(lvals)
        t = w[i]
        ucols = np.asarray(upper, dtype=np.int64)
        uvals = w[ucols].copy()
        thr = drop6 * avg / divisor if pivot else drop6 * abs(t)
        keep = _magnitudes(uvals) > thr
        ucols, uvals = _keep_largest(ucols[keep], uvals[keep], fil6 - 1)
        mark[i] = False
        w[i] = 0
        if upper:
            ua = np.asarray(upper, dtype=np.int64)
            mark[ua] = False
            w[ua] = 0
        if pivot and ucols.size:
            au = _magnitudes(uvals)
            k = int(np.argmax(au))
            if au[k] * permtol > abs(t):
                j = int(ucols[k])
                uvals[k], t = t, uvals[k]
                a, b = iperm[i], iperm[j]
                iperm[i], iperm[j] = b, a
                iprev[iperm[i]] = i
                iprev[iperm[j]] = j
                npiv += 1
        if _vanishing(t, limits):
            t = _replacement_pivot(t, (0.0001 + drop6) * avg / divisor, limits)
            replaced.append(i)
        piv[i] = t
        dinv[i] = _reciprocal(t)
        if pivot:
            ucols = iperm[ucols]
        U_c.append(ucols)
        U_v.append(uvals)
    if pivot:
        U_c = [iprev[c] for c in U_c]
        for i, cols in enumerate(U_c):
            order = np.argsort(cols)
            U_c[i], U_v[i] = cols[order], U_v[i][order]
    L = _pack_rows(L_c, L_v, n, n, dtype)
    U = _pack_rows(U_c, U_v, n, n, dtype)
    colperm = iperm if pivot else None
    return L, piv, dinv, U, colperm, npiv, (len(replaced), replaced[0] if replaced else -1)


@native_solve
class _TriFactors:

    def __init__(self, L, piv, dinv, U):
        if not all(np.isfinite(a).all() for a in (piv, dinv, L.data, U.data)):
            raise RuntimeError("ARMS produced non-finite factors; check scaling and pivoting")
        self.L = L
        self.piv = piv
        self.dinv = dinv
        self.U = U
        self.n = L.shape[0]

    def _native(self, dtype):
        return ("ilu", self.n, csr(self.L, dtype), csr(self.U, dtype),
                np.ascontiguousarray(self.dinv, dtype=dtype))

    def lsolve(self, b):
        x = np.array(b, copy=True)
        ip, ix, dv = self.L.indptr, self.L.indices, self.L.data
        for i in range(self.n):
            for k in range(ip[i], ip[i + 1]):
                x[i] = x[i] - dv[k] * x[ix[k]]
        return x

    def usolve(self, b):
        x = np.array(b, copy=True)
        ip, ix, dv = self.U.indptr, self.U.indices, self.U.data
        for i in range(self.n - 1, -1, -1):
            for k in range(ip[i], ip[i + 1]):
                x[i] = x[i] - dv[k] * x[ix[k]]
            x[i] = x[i] * self.dinv[i]
        return x

    @property
    def nnz(self):
        return int(self.L.nnz + self.U.nnz + self.n)


class ARMSLevel:

    def __init__(self, n, nB, D1, D2, p, q, fac, E, F):
        self.n = n
        self.nB = nB
        self.D1 = D1
        self.D2 = D2
        self.p = p
        self.q = q
        self._fac = fac
        self.E = E
        self.F = F

    L = property(lambda self: self._fac.L)
    U = property(lambda self: self._fac.U)
    piv = property(lambda self: self._fac.piv)

    @property
    def nnz(self):
        return self._fac.nnz + self.E.nnz + self.F.nnz


class ARMSLastLevel:

    def __init__(self, n, D1, D2, p, q, fac, colperm, npivots):
        self.n = n
        self.D1 = D1
        self.D2 = D2
        self.p = p
        self.q = q
        self._fac = fac
        self.colperm = colperm
        self.npivots = npivots

    L = property(lambda self: self._fac.L)
    U = property(lambda self: self._fac.U)
    piv = property(lambda self: self._fac.piv)

    @property
    def nnz(self):
        return self._fac.nnz


def _coupling(A, x):
    rows = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    result = np.zeros((A.shape[0],) + x.shape[1:], dtype=x.dtype)
    data = A.data

    def apply(v, out):
        values = v[A.indices]
        if np.iscomplexobj(v):
            products = np.empty_like(values)
            products.real = data.real * values.real - data.imag * values.imag
            products.imag = data.real * values.imag + data.imag * values.real
        else:
            products = data * values
        np.add.at(out, rows, products)

    if x.ndim == 1:
        apply(x, result)
    else:
        for v, out in zip(x.T, result.T):
            apply(v, out)
    return result


@native_solve
class ARMSResult:

    def __init__(self, n, levels, last, dtype, params, last_solver):
        self.n = n
        self.levels = levels
        self.last = last
        self.dtype = dtype
        self.params = params
        self.variant = params["variant"]
        self.last_solver = last_solver
        self.backend = _backend._resolve(dtype=dtype)
        self.n_pivot_replaced = 0
        self.first_pivot_replaced = -1

    def _row_before(self, level, row):
        """The position of a row of a level before its permutation."""
        return np.flatnonzero(level.p == row)[0]

    def _note_replaced(self, counts):
        """Add up (count, first row) over the levels, and name the first row as a row of A."""
        self.n_pivot_replaced = sum(count for count, _ in counts)
        if not self.n_pivot_replaced:
            return
        depth, row = next((k, first) for k, (count, first) in enumerate(counts) if count)
        levels = [*self.levels, self.last][:depth + 1]
        for k in reversed(range(len(levels))):
            if getattr(levels[k], "p", None) is not None:
                row = self._row_before(levels[k], row)
            if k:
                row += levels[k-1].nB
        self.first_pivot_replaced = int(row)

    @property
    def nlev(self) -> int:
        return len(self.levels)

    @property
    def nnz(self) -> int:
        return int(sum(lv.nnz for lv in self.levels) + self.last.nnz)

    def _check_b(self, b):
        b = np.asarray(b)
        if b.ndim not in (1, 2) or b.shape[0] != self.n:
            raise ValueError(f"b must have shape ({self.n},) or ({self.n}, k); got {b.shape}")
        if not np.all(np.isfinite(b)):
            raise ValueError("b contains non-finite values")
        dtype = np.result_type(self.dtype, b.dtype, np.float64)
        return b.astype(dtype, order="F", copy=True)

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        x = self._check_b(b)
        if self.backend == "cpp" and x.dtype in _backend._SUPPORTED and self.n:
            op = self._native(x.dtype)
            x = np.asfortranarray(apply_native(op, np.ascontiguousarray(x)))
        else:
            x = self._apply(x)
        if not np.isfinite(x).all():
            raise ValueError("ARMS preconditioner returned NaN or Inf")
        return x

    def _solve_reference(self, b):
        return self._apply(self._check_b(b))

    def _native(self, dtype):
        def scaled(level, op):
            if level.p is None and level.D1 is None:
                return op
            return ("scaled_order", level.p, level.q, level.D1, level.D2, op)

        op = described(self.last._fac, dtype)
        if self.last.colperm is not None:
            op = ("permute", None, self.last.colperm, op)
        op = scaled(self.last, op)
        for level in reversed(self.levels):
            op = scaled(level, ("arms", level.nB, described(level._fac, dtype),
                                csr(level.E, dtype), csr(level.F, dtype), op))
        return op

    def _apply(self, x):
        if self.n == 0:
            return x
        two_d = x.ndim == 2
        first = 0
        for lv in self.levels:
            seg = x[first : first + lv.n]
            if lv.D1 is not None:
                seg *= lv.D1[:, None] if two_d else lv.D1
            work = np.empty_like(seg)
            work[lv.p] = seg
            y1 = lv._fac.lsolve(work[: lv.nB])
            z1 = lv._fac.usolve(y1)
            seg[: lv.nB] = y1
            seg[lv.nB :] = work[lv.nB :] - _coupling(lv.E, z1)
            first += lv.nB
        last = self.last
        seg = x[first:]
        if last.D1 is not None:
            seg *= last.D1[:, None] if two_d else last.D1
        work = seg.copy()
        if last.p is not None:
            work[last.p] = seg
        y = last._fac.usolve(last._fac.lsolve(work))
        if last.colperm is not None:
            tmp = np.empty_like(y)
            tmp[last.colperm] = y
            y = tmp
        if last.q is not None:
            y = y[last.q]
        if last.D2 is not None:
            y = y * (last.D2[:, None] if two_d else last.D2)
        seg[:] = y
        for lv in reversed(self.levels):
            first -= lv.nB
            seg = x[first : first + lv.n]
            x2 = seg[lv.nB :]
            work1 = seg[: lv.nB] - lv._fac.lsolve(_coupling(lv.F, x2))
            work = np.empty_like(seg)
            work[: lv.nB] = lv._fac.usolve(work1)
            work[lv.nB :] = x2
            seg[:] = work[lv.q]
            if lv.D2 is not None:
                seg *= lv.D2[:, None] if two_d else lv.D2
        return x

    def __call__(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        return self.solve(b)

    def to_linear_operator(self) -> LinearOperator:
        return LinearOperator((self.n, self.n), matvec=self.solve, matmat=self.solve, dtype=self.dtype)

    def __repr__(self) -> str:
        sizes = ", ".join(f"{lv.n}->{lv.n - lv.nB}" for lv in self.levels)
        return (
            f"ARMSResult(variant={self.variant!r}, n={self.n}, nlev={self.nlev}, levels=[{sizes}], "
            f"last={self.last.n}, last_solver={self.last_solver!r}, nnz={self.nnz}, dtype={self.dtype})"
        )


def _expand(name, value, default, kind):
    if value is None:
        value = default
    if np.isscalar(value):
        vals = [value] * 7
    else:
        vals = list(value)
        if len(vals) != 7:
            raise ValueError(f"{name} must be a scalar or a sequence of 7 values")
    check = check_int if kind == "int" else check_real
    return [check(v, f"{name}[{i}]") for i, v in enumerate(vals)]


def arms(
    A: Union[spmatrix, npt.ArrayLike],
    nlev: Optional[int] = None,
    *,
    droptol: Union[float, Sequence[float], None] = None,
    lfil: Union[int, Sequence[int], None] = None,
    variant: str = "itsol",
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
    **options: Any,
) -> ARMSResult:
    """Build a multilevel ARMS preconditioner using ITSOL or armsC ordering."""
    if not isinstance(variant, str) or variant not in ("itsol", "armsc"):
        raise ValueError(f"variant must be 'itsol' or 'armsc', got {variant!r}")
    if _on_gpu(A, backend):
        from schurilu import parallel

        if variant == "armsc":
            options["check_stability"] = check_stability
        return parallel.arms(A, nlev, droptol=droptol, lfil=lfil, variant=variant,
                             check_finite=check_finite, **options)  # type: ignore[return-value]
    if variant == "itsol":
        A = _canonical_csr(A, options.get("dtype"), check_finite)
        dtype = get_dtype(A, options.get("dtype"))
        with _backend.use_backend(_backend._resolve(backend, dtype)):
            result = _arms_itsol(A, 10 if nlev is None else nlev, droptol, lfil,
                                 check_finite=check_finite, **options)
        _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "arms")
        return result

    from schurilu.preconditioners._armsc import _armsc

    A = ensure_csr(A, finite=check_finite)

    with _backend.use_backend(_backend._resolve(backend, np.result_type(A.dtype, np.float64))):
        return _armsc(
            A,
            4 if nlev is None else nlev,
            1e-2 if droptol is None else droptol,
            100 if lfil is None else lfil,
            check_finite=check_finite,
            check_stability=check_stability,
            **options,
        )


def _native_itsol(A, params, bsize, last_solver):
    n = A.shape[0]
    blocks, order, tri, perm, swaps = _backend._core.arms(
        *csr(A, A.dtype), n, params["droptol"], tuple(min(v, n) for v in params["lfil"]),
        min(params["nlev"], n), bsize, params["tol_dd"], params["permtol"],
        params["scale"], params["last_ordering"], params["last_pivot"], params["pq_scan"] == "c",
        _backend._runtime(),
    )

    def matrix(arrays, width):
        p, j, a = arrays
        if not params["scale"]:
            a = a.astype(A.dtype, copy=False)
        return csr_matrix((a, j, p), shape=(len(p) - 1, width))

    def factors(tri):
        L, pivots, dinv, U = tri[:4]
        k = len(pivots)
        return _TriFactors(matrix(L, k), pivots, dinv, matrix(U, k))

    def ordering(values) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        d1, d2, p, q = (v if v.size else None for v in values)
        return d1, d2, p, q

    levels = []
    size = n
    for transform, data, E, F in blocks:
        fac = factors(data)
        k = fac.n
        levels.append(ARMSLevel(size, k, *ordering(transform), fac,
                                matrix(E, k), matrix(F, size - k)))
        size -= k
    last = ARMSLastLevel(size, *ordering(order), factors(tri),
                         perm if params["last_pivot"] else None, swaps)
    result = ARMSResult(n, levels, last, A.dtype, params, last_solver)
    result._note_replaced([data[4:] for _, data, _, _ in blocks] + [tri[4:]])
    return result


def _arms_itsol(
    A: csr_matrix,
    nlev: int,
    droptol: Union[float, Sequence[float], None],
    lfil: Union[int, Sequence[int], None],
    *,
    tol_dd: float = 0.7,
    bsize: int = 30,
    scale: bool = True,
    last_ordering: bool = True,
    last_pivot: bool = True,
    permtol: float = 0.99,
    pq_scan: str = "c",
    dtype: Optional[npt.DTypeLike] = None,
    check_finite: bool = True,
) -> ARMSResult:
    if dtype is not None and np.dtype(dtype).kind not in "fc":
        raise TypeError(f"dtype must be a floating or complex type, got {dtype}")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    dt = np.dtype(get_dtype(A, dtype))
    if dt.kind not in "fc":
        raise TypeError(f"unsupported dtype {dt}")
    if A.dtype.kind == "c" and dt.kind != "c":
        raise ValueError(f"A is complex but dtype {dt} is real")
    narrowed = A.dtype != dt
    with np.errstate(over="ignore"):
        A = A.astype(dt, copy=True)
    A.eliminate_zeros()
    A.sort_indices()
    n = A.shape[0]
    if check_finite and narrowed:
        _check_finite(A.data, dt)
    nlev = check_int(nlev, "nlev")
    bsize = check_int(bsize, "bsize")
    tol_dd = check_real(tol_dd, "tol_dd")
    if tol_dd > 1:
        raise ValueError("tol_dd must be in [0, 1]")
    permtol = check_real(permtol, "permtol")
    if not 0 < permtol <= 1:
        raise ValueError("permtol must be in (0, 1]")
    if not isinstance(pq_scan, str) or pq_scan not in ("matlab", "c"):
        raise ValueError(f"pq_scan must be 'matlab' or 'c', got {pq_scan!r}")
    for name, v in (("scale", scale), ("last_ordering", last_ordering), ("last_pivot", last_pivot)):
        if not isinstance(v, (bool, np.bool_)):
            raise TypeError(f"{name} must be a bool, got {v!r}")
    nnz_per_row = A.nnz // n if n else 1
    drops = _expand("droptol", droptol, tuple(1e-3 * c for c in _ITSOL_DROPCOEF), "real")
    fills = _expand("lfil", lfil, 50 * max(nnz_per_row, 1), "int")
    for k in (1, 4, 6):
        if fills[k] < 1:
            raise ValueError(f"lfil[{k}] must be >= 1 (it counts the diagonal), got {fills[k]}")
    if n and np.any(np.diff(A.indptr) == 0):
        bad = int(np.flatnonzero(np.diff(A.indptr) == 0)[0])
        raise ValueError(f"A has a zero row (row {bad}); ARMS needs every row nonzero")

    last_solver = "ilutp" if last_pivot else "ilut"
    params = {
        "variant": "itsol",
        "nlev": nlev,
        "droptol": tuple(drops),
        "lfil": tuple(fills),
        "tol_dd": tol_dd,
        "bsize": bsize,
        "scale": bool(scale),
        "last_ordering": bool(last_ordering),
        "last_pivot": bool(last_pivot),
        "permtol": permtol,
        "pq_scan": pq_scan,
    }
    empty = csr_matrix((0, 0), dtype=dt)
    if n == 0:
        fac = _TriFactors(empty, np.zeros(0, dt), np.zeros(0, dt), empty)
        last = ARMSLastLevel(0, None, None, None, None, fac, None, 0)
        return ARMSResult(0, [], last, dt, params, last_solver)

    bsize_eff = bsize if bsize < n else n - 1
    if _backend._use_compiled(dt):
        return _native_itsol(A, params, bsize_eff, last_solver)

    S = A
    levels: List[ARMSLevel] = []
    replaced = []
    for _ in range(nlev):
        nA = S.shape[0]
        if nA <= bsize_eff:
            break
        D1 = D2 = None
        Ss = S
        if scale:
            D1, Ss = _scale(Ss, 0)
            D2, Ss = _scale(Ss, 1)
        p, q, nB = ddpq_ordering(Ss, tol_dd, pq_scan)
        nC = nA - nB
        if nB == 0 or nC == 0:
            break
        P = _permute(Ss, p, q)
        B = P[:nB, :nB].tocsr()
        F = P[:nB, nB:].tocsr()
        E = P[nB:, :nB].tocsr()
        C = P[nB:, nB:].tocsr()
        for M_ in (B, F, E, C):
            M_.sort_indices()
        L, piv, dinv, U, S, count = _pilu(B, F, E, C, drops, fills, bool(scale), dt)
        replaced.append(count)
        levels.append(ARMSLevel(nA, nB, D1, D2, p, q, _TriFactors(L, piv, dinv, U), E, F))

    nS = S.shape[0]
    D1 = D2 = None
    Ss = S
    if scale:
        D1, Ss = _scale(Ss, 0)
        D2, Ss = _scale(Ss, 1)
    last_p = last_q = None
    if last_ordering:
        last_p, last_q, _ = ddpq_ordering(Ss, 0.0, pq_scan)
        Ss = _permute(Ss, last_p, last_q)
    L, piv, dinv, U, colperm, npiv, count = _ilut_last(
        Ss, drops[5], drops[6], fills[5], fills[6], bool(last_pivot), permtol, dt
    )
    last = ARMSLastLevel(nS, D1, D2, last_p, last_q, _TriFactors(L, piv, dinv, U), colperm, npiv)
    result = ARMSResult(n, levels, last, dt, params, last_solver)
    result._note_replaced([*replaced, count])
    return result
