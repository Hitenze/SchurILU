from __future__ import annotations

import heapq
from typing import List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import spmatrix

from schurilu import backend as _backend
from schurilu._params import check_droptols, check_fill_limits, check_nB
from schurilu.preconditioners._base import (
    ILUResult,
    _factor_input,
    _on_gpu,
    _reciprocal,
    _result_from_arrays,
    _row_mean_abs,
    _row_norm2,
    _warn_replaced_pivots,
    _warn_unstable_solve,
)
from schurilu.preconditioners._rows import RowFactors


def ilut(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Union[float, List[float], Tuple[float, ...]] = 1e-2,
    lfil: Union[int, List[int], Tuple[int, ...]] = 100,
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    drop_fill: bool = True,
    *,
    drop_row: bool = True,
    row_scale: str = "mean",
    drop_lower: str = "coefficient",
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUResult:
    """Compute threshold ILU with separate drop and fill limits for B, E/F and S."""
    for name, flag in (("drop_fill", drop_fill), ("drop_row", drop_row)):
        if not isinstance(flag, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean")
    if not isinstance(row_scale, str) or row_scale not in ("mean", "l2"):
        raise ValueError("row_scale must be 'mean' or 'l2'")
    if not isinstance(drop_lower, str) or drop_lower not in ("multiplier", "coefficient"):
        raise ValueError("drop_lower must be 'multiplier' or 'coefficient'")
    coefficient = drop_lower == "coefficient"
    if _on_gpu(A, backend):
        from schurilu import parallel

        return parallel.ilut(A, droptol, lfil, nB, modified, dtype, drop_fill, drop_row=drop_row,
                             row_scale=row_scale, drop_lower=drop_lower, check_finite=check_finite,
                             check_stability=check_stability)  # type: ignore[return-value]
    A, dtype = _factor_input(A, dtype, check_finite=check_finite)
    n = A.shape[0]
    nB = check_nB(nB, n)
    tolerances = check_droptols(droptol)
    b, ef, s = check_fill_limits(lfil)
    limits = min(n, b), min(n, ef), min(n, s)

    if _backend._use_compiled(dtype, backend):
        arrays = _backend._factorize(
            "ilut", A, nB,
            *tolerances, *limits, bool(modified), bool(drop_fill), bool(drop_row),
            row_scale == "l2", coefficient,
        )
        result = _result_from_arrays(arrays, n, nB, dtype)
    else:
        norm = _row_norm2 if row_scale == "l2" else _row_mean_abs
        result = _factor(A, nB, tolerances, limits, modified, drop_fill, drop_row, norm, coefficient)
    _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "ilut")
    if check_stability:
        _warn_unstable_solve(result, "ilut")
    return result


def _keep_entries(columns, row, threshold, limit, coefficients=None, magnitude=abs):
    values = row if coefficients is None else coefficients
    kept = [j for j in columns if magnitude(values[j]) >= threshold]
    if len(kept) > limit:
        kept.sort(key=lambda j: -magnitude(row[j]))
        del kept[limit:]
    return sorted(kept)


def _factor(A, nB, tolerances, limits, modified, drop_fill, drop_row, norm, coefficient):
    factors = RowFactors(A, nB)
    real = np.finfo(A.dtype).dtype.type
    tol_b, tol_ef, tol_s = (real(t) for t in tolerances)
    fill_b, fill_ef, fill_s = limits
    zero = A.dtype.type(0)
    sums: list[np.number] = []
    max_abs = np.finfo(A.dtype).max

    def half_abs(x):
        return abs(x * real(.5))

    for i in range(A.shape[0]):
        start, end = A.indptr[i:i + 2]
        values = A.data[start:end]
        row = dict(zip(A.indices[start:end].tolist(), values))
        row.setdefault(i, zero)
        scale = norm(values)
        split = min(i, nB)
        left, right = (tol_b, tol_ef) if i < nB else (tol_ef, tol_s)
        tol_l = left
        half = A.dtype.kind == "c" and scale >= max_abs / max(1, values.size)
        magnitude = half_abs if half else abs
        if half:
            scale *= real(.5)
            tol_l *= real(.5)
        if np.isinf(scale):
            tiny = np.finfo(A.dtype).tiny
            scale = norm(values * tiny)
            if half:
                scale *= real(.5)
            left, right = left * scale / tiny, right * scale / tiny
        else:
            left, right = left * scale, right * scale

        pending = [j for j in row if j < split]
        heapq.heapify(pending)
        coefficients: Optional[dict[int, np.number]] = {} if coefficient and drop_row else None
        while pending:
            pivot = heapq.heappop(pending)
            if coefficients is not None:
                coefficients[pivot] = row[pivot]
            multiplier = row[pivot] * factors.D[pivot]
            row[pivot] = multiplier
            for col, u in factors.U[pivot].items():
                if col in row:
                    row[col] -= u * multiplier
                elif drop_fill and magnitude(u * multiplier) < (left if col < nB else right):
                    if modified:
                        row[i] -= u * multiplier
                else:
                    row[col] = -u * multiplier
                    if col < split:
                        heapq.heappush(pending, col)

        if not drop_row:
            left = right = tol_l = 0
        lower = [j for j in row if j < split]
        upper = [j for j in row if j >= split and j != i]
        # A multiplier has no unit, so it is compared with the tolerance itself.
        keep_l = _keep_entries(lower, row, left if coefficient else tol_l,
                               fill_b if i < nB else fill_ef, coefficients, magnitude)
        if i < nB:
            keep_u = _keep_entries((j for j in upper if j < nB), row, left, fill_b, magnitude=magnitude)
            keep_u += _keep_entries((j for j in upper if j >= nB), row, right, fill_ef, magnitude=magnitude)
        else:
            keep_u = _keep_entries(upper, row, right, fill_s, magnitude=magnitude)

        if modified:
            kept = set(keep_l + keep_u)
            row[i] += sum((row[j] * sums[j] for j in lower if j not in kept), zero)
            row[i] += sum((row[j] for j in upper if j not in kept), zero)
        factors.append(i, row, keep_l, keep_u, values, tolerances[0])
        if modified and i < nB:
            sums.append(_reciprocal(factors.D[i]) + sum(factors.U[i].values(), zero))
    return factors.result()
