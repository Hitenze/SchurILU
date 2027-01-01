# SPDX-FileCopyrightText: 2026 Tianshi Xu
# SPDX-License-Identifier: LGPL-2.1-only

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from schurilu._operators import csr, described, native, native_solve
from schurilu._params import check_int, check_real
from schurilu.preconditioners._arms_superlu import ExportedLU, export
from schurilu.preconditioners._base import ILUResult, _factor_block, _zero_block_pivots
from schurilu.preconditioners.arms import ARMSResult, _coupling
from schurilu.preconditioners.ilut import ilut
from schurilu.reordering.ddpq import ddpq
from schurilu.reordering.ordering import permute

native_solve(ExportedLU)  # its module also runs as a script, which cannot import schurilu at the top


def _triple(value, name, check):
    entries = [value] * 3 if np.isscalar(value) else list(value)
    if len(entries) != 3:
        raise ValueError(f"{name} must be a number or a sequence of 3")
    return tuple(check(v, f"{name}[{i}]") for i, v in enumerate(entries))


class _Level(NamedTuple):
    p: np.ndarray
    q: np.ndarray
    nB: int
    lower: ILUResult
    upper: ILUResult
    E: csr_matrix
    F: csr_matrix

    @property
    def n(self):
        return len(self.p)

    @property
    def nnz(self):
        return self.lower.L.nnz + self.upper.U.nnz + self.nB + self.E.nnz + self.F.nnz


@native_solve
class _ArmsCResult(ARMSResult):
    def _native(self, dtype):
        op = native(self.last, self.n - sum(lv.nB for lv in self.levels), dtype)
        for lv in reversed(self.levels):
            L, U = (described(f, dtype) for f in (lv.lower, lv.upper))
            lu = ("ilu", lv.nB, L[2], U[3], U[4])
            block = ("armsc", lv.nB, lu, csr(lv.E, dtype), csr(lv.F, dtype), op)
            op = ("permute", lv.p, lv.q, block)
        return op

    def _row_before(self, level, row):
        return level.p[row]

    def _apply(self, x):
        if x.ndim == 1:
            return self._solve(x)
        for column in x.T:
            column[:] = self._solve(column)
        return x

    def _solve(self, b):
        # Loops, not recursion, so any number of levels works.
        saved = []
        for lv in self.levels:
            y = b[lv.p]
            y1 = lv.lower.solve(y[: lv.nB])
            saved.append((y1, y.dtype))
            b = y[lv.nB :] - _coupling(lv.E, y1)
        x2 = self.last.solve(b)
        for lv, (y1, dtype) in zip(reversed(self.levels), reversed(saved)):
            x1 = lv.upper.solve(y1 - _coupling(lv.F, x2))
            x = np.empty(lv.n, dtype=dtype)
            x[lv.q] = np.concatenate([x1, x2])
            x2 = x
        return x2


def _last_level(S, zero_block_pivots, last, droptol, lfil, drop_fill, check_finite=True,
                check_stability=True):
    if last == "superlu":
        if np.iscomplexobj(S.data):
            from schurilu.preconditioners._arms_superlu import (
                isolated_superlu as factor,
            )
        else:
            from schurilu.preconditioners.superlu import superlu as factor

        errors = []
        for dt in [droptol, None] if droptol else [None]:
            try:
                result = factor(S, droptol=dt, check_finite=check_finite)
                if not np.iscomplexobj(S.data):
                    if not np.isfinite(result.lu.U.data).all():
                        raise RuntimeError("SuperLU produced non-finite factors")
                    result = ExportedLU(*export(result, S))
            except RuntimeError as exc:
                errors.append(str(exc))
                continue
            if errors:
                warnings.warn(
                    f"incomplete SuperLU failed on the last level ({errors[0]}). Using a complete LU there",
                    RuntimeWarning,
                    stacklevel=4,
                )
            return result, "spilu" if dt else "splu"
        warnings.warn(
            f"SuperLU failed on the last level ({', '.join(errors)}), using ILUT there",
            RuntimeWarning,
            stacklevel=4,
        )
    result = _factor_block(ilut, S, zero_block_pivots, droptol=droptol, lfil=lfil, drop_fill=drop_fill,
                           check_finite=check_finite, check_stability=check_stability)
    if not all(np.isfinite(a).all() for a in (result.L.data, result.U.data, result.D)):
        raise RuntimeError("ARMS last-level ILUT produced non-finite factors")
    return result, "ilut"


def _armsc(
    A,
    nlev,
    droptol,
    lfil,
    *,
    tol_ind: float = 0.2,
    droptol_last: float = 1e-3,
    lfil_last: int = 100,
    min_block: int = 0,
    last: str = "superlu",
    drop_fill: bool = False,
    pq_scan: str = "matlab",
    check_finite: bool = True,
    check_stability: bool = True,
) -> ARMSResult:
    n = A.shape[0]
    if A.ndim != 2 or A.shape[1] != n:
        raise ValueError("Matrix A must be square")
    nlev = check_int(nlev, "nlev")
    tol_ind = check_real(tol_ind, "tol_ind")
    if tol_ind > 1:
        raise ValueError("tol_ind must be in [0, 1]")
    min_block = check_int(min_block, "min_block")
    droptol_last = check_real(droptol_last, "droptol_last")
    lfil_last = check_int(lfil_last, "lfil_last")
    if last not in ("ilut", "superlu"):
        raise ValueError("last must be 'ilut' or 'superlu'")
    if pq_scan not in ("matlab", "c"):
        raise ValueError("pq_scan must be 'matlab' or 'c'")
    if not isinstance(drop_fill, (bool, np.bool_)):
        raise TypeError("drop_fill must be a bool")
    droptol = _triple(droptol, "droptol", check_real)
    lfil = _triple(lfil, "lfil", check_int)
    params = {
        "variant": "armsc",
        "nlev": nlev,
        "tol_ind": tol_ind,
        "pq_scan": pq_scan,
        "droptol": droptol,
        "lfil": lfil,
        "droptol_last": droptol_last,
        "lfil_last": lfil_last,
        "min_block": min_block,
        "last": last,
        "drop_fill": drop_fill,
    }
    dtype = np.result_type(A.dtype, np.float64)
    S = A.astype(dtype, copy=False)
    levels: list[_Level] = []
    replaced = []
    while len(levels) < nlev and S.shape[0] > 0:
        m = S.shape[0]
        p, q, nB = ddpq(S, tol=tol_ind, scan=pq_scan)
        if nB >= m or nB == 0 or nB < min_block:
            break
        A1 = permute(S, p, q)
        r = ilut(A1, droptol=droptol, lfil=lfil, nB=nB, drop_fill=drop_fill,
                 check_finite=check_finite, check_stability=check_stability)
        LB = r.L[:nB, :nB].tocsr()
        UB = r.U[:nB, :nB].tocsr()
        empty = csr_matrix((nB, nB), dtype=dtype)
        lower = ILUResult(LB, np.ones(nB, dtype=dtype), empty, n=nB, nB=nB)
        upper = ILUResult(empty, np.asarray(r.D[:nB]), UB, n=nB, nB=nB)
        assert r.E is not None and r.F is not None and r.S is not None
        levels.append(_Level(p, q, nB, lower, upper, r.E, r.F))
        replaced.append((r.n_pivot_replaced, r.first_pivot_replaced))
        S = r.S.tocsr()
        S.sum_duplicates()

    def zero_block_pivots():
        # The diagonal of the Schur complement without dropping in it, if it is not just rounding.
        rows = cols = np.arange(S.shape[0])
        diagonal, sizes = np.zeros(len(rows), dtype=dtype), np.zeros(len(rows))
        with np.errstate(all="ignore"):
            for lv in reversed(levels):
                terms = lv.E[rows].multiply(lv.F.tocsc()[:, cols].T.tocsr())
                diagonal -= np.asarray(terms.sum(axis=1)).ravel()
                sizes += np.asarray(abs(terms).sum(axis=1)).ravel()
                rows, cols = lv.p[lv.nB + rows], lv.q[lv.nB + cols]
            entries = np.asarray(A[rows, cols]).ravel()
            diagonal += entries
            sizes += abs(entries)
            usable = np.isfinite(diagonal) & (abs(diagonal) > 16 * np.finfo(dtype).eps * sizes)
        return np.where(usable, diagonal, _zero_block_pivots(A, rows, cols))

    factor, solver = _last_level(S, zero_block_pivots, last, droptol_last, lfil_last, drop_fill,
                                 check_finite, check_stability)
    replaced.append((getattr(factor, "n_pivot_replaced", 0),
                     getattr(factor, "first_pivot_replaced", -1)))
    result = _ArmsCResult(n, levels, factor, dtype, params, solver)
    result._note_replaced(replaced)
    return result
