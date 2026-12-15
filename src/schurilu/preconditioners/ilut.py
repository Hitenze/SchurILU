"""Threshold incomplete LU with optional partial elimination."""

from __future__ import annotations

from typing import Optional, Union, List, Tuple
import numpy as np
import numpy.typing as npt
from scipy.sparse import spmatrix
import heapq

from schurilu import backend as _backend
from schurilu.preconditioners._base import (
    ILUResult, _result_from_arrays, _row_mean_abs, _warn_replaced_pivots,
)
from schurilu.preconditioners._params import check_droptols, check_fill_limits, check_nB
from schurilu.preconditioners._rows import RowFactors
from schurilu.utils._helpers import ensure_csr, get_dtype


def ilut(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Union[float, List[float], Tuple[float, ...]] = 1e-2,
    lfil: Union[int, List[int], Tuple[int, ...]] = 100,
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    drop_fill: bool = True,
    *,
    backend: Optional[str] = None,
) -> ILUResult:
    """
    Compute the ILUT factorization with optional Schur complement.

    Entries smaller in magnitude than ``droptol * r_i`` are dropped.
    Here ``r_i`` is the mean magnitude of the stored entries in the original
    row of A, including explicit zeros. Empty rows have size zero.

    Parameters
    ----------
    A : sparse matrix or array_like
        Square matrix to factor.
    droptol : float or list, optional
        Finite non-negative drop tolerance. A scalar applies to all parts
        (default 1e-2). A sequence of three gives separate values for B,
        E/F, and S. With two values, S uses the B tolerance.
    lfil : int or list, optional
        Maximum number of retained off-diagonal entries per row of each
        factor or coupling block (default 100).
        Sequences follow the same convention as ``droptol``.
    nB : int, optional
        Size of the B block, an integer with 0 <= nB <= n.
        Default is n (full factorization).
    modified : bool, optional
        If True, use modified ILU (dropped entries added to diagonal).
        Default is False.
    dtype : numpy dtype, optional
        Data type for computation. Default is A's dtype.
    drop_fill : bool, optional
        If True (default), discard small fill as it is created during
        elimination. If False, allow it to affect later updates before
        applying the same threshold to the completed row.

    Returns
    -------
    result : ILUResult
        Triangular factors and reciprocal pivots. For a partial factorization,
        the result also includes the transformed couplings and Schur complement.

    Notes
    -----
    A zero or tiny pivot is replaced using ``(1e-4 + droptol_B) * r_i``,
    keeping its sign or complex phase and taking a positive real value for
    exact zeros. Both ILUT and modified ILUT warn once if any pivots were
    replaced. The result reports ``n_pivot_replaced`` and the zero-based
    ``first_pivot_replaced`` (-1 if none).
    """
    A = ensure_csr(A, finite=True)
    n = A.shape[0]

    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be square")

    nB = check_nB(nB, n)
    tolerances = check_droptols(droptol)
    limits = tuple(min(n, cap) for cap in check_fill_limits(lfil))

    dtype = get_dtype(A, dtype)
    if A.dtype != dtype:
        A = A.astype(dtype)

    if _backend._use_compiled(dtype, backend):
        indptr, indices, data = _backend._csr_args(A)
        arrays = _backend._core.ilut(
            indptr, indices, data, n, int(nB),
            *tolerances, *limits, bool(modified), bool(drop_fill),
        )
        result = _result_from_arrays(arrays, n, nB, dtype)
    else:
        result = _factor(A, nB, tolerances, limits, modified, drop_fill)
    _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "ilut")
    return result


def _keep_entries(columns, row, threshold, limit):
    kept = [j for j in columns if abs(row[j]) >= threshold]
    if len(kept) > limit:
        kept.sort(key=lambda j: -abs(row[j]))
        del kept[limit:]
    return sorted(kept)


def _factor(A, nB, tolerances, limits, modified, drop_fill):
    factors = RowFactors(A, nB)
    real = np.finfo(A.dtype).dtype.type
    tol_b, tol_ef, tol_s = (real(t) for t in tolerances)
    fill_b, fill_ef, fill_s = limits
    zero = A.dtype.type(0)
    sums = []
    for i in range(A.shape[0]):
        start, end = A.indptr[i:i + 2]
        values = A.data[start:end]
        row = dict(zip(A.indices[start:end].tolist(), values))
        row.setdefault(i, zero)
        scale = _row_mean_abs(values)
        split = min(i, nB)
        if i < nB:
            left, right = tol_b * scale, tol_ef * scale
        else:
            left, right = tol_ef * scale, tol_s * scale

        pending = [j for j in row if j < split]
        heapq.heapify(pending)
        while pending:
            pivot = heapq.heappop(pending)
            multiplier = row[pivot] * factors.D[pivot]
            row[pivot] = multiplier
            for col, u in factors.U[pivot].items():
                if col in row:
                    row[col] -= u * multiplier
                elif drop_fill and abs(u * multiplier) < (left if col < nB else right):
                    if modified:
                        row[i] -= u * multiplier
                else:
                    row[col] = -u * multiplier
                    if col < split:
                        heapq.heappush(pending, col)

        # Preserve insertion order for ties at the fill limit and for MILUT sums.
        lower = [j for j in row if j < split]
        upper = [j for j in row if j >= split and j != i]
        keep_l = _keep_entries(lower, row, left, fill_b if i < nB else fill_ef)
        if i < nB:
            keep_u = _keep_entries((j for j in upper if j < nB), row, left, fill_b)
            keep_u += _keep_entries((j for j in upper if j >= nB), row, right, fill_ef)
        else:
            keep_u = _keep_entries(upper, row, right, fill_s)

        if modified:
            kept = set(keep_l + keep_u)
            row[i] += sum((row[j] * sums[j] for j in lower if j not in kept), zero)
            row[i] += sum((row[j] for j in upper if j not in kept), zero)
        factors.append(i, row, keep_l, keep_u, values, tolerances[0])
        if modified and i < nB:
            sums.append(A.dtype.type(1) / factors.D[i] + sum(factors.U[i].values(), zero))
    return factors.result()
