"""Level-of-fill incomplete LU with optional partial elimination."""

from __future__ import annotations

from typing import Optional, Union, List, Tuple
import numpy.typing as npt
from scipy.sparse import spmatrix
import heapq

from schurilu import backend as _backend
from schurilu.preconditioners._base import (
    ILUResult, _result_from_arrays, _warn_replaced_pivots,
)
from schurilu.preconditioners._params import check_levels, check_nB
from schurilu.preconditioners._rows import fixed_pattern
from schurilu.utils._helpers import ensure_csr, get_dtype


def iluk(
    A: Union[spmatrix, npt.ArrayLike],
    lfil: Union[int, List[int], Tuple[int, ...]] = 1,
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    backend: Optional[str] = None,
) -> ILUResult:
    """
    Compute ILU(k) with an optional Schur complement.

    Original entries have level zero. An update from entries at levels
    ``i`` and ``j`` creates fill at level ``i + j + 1``. Each position
    retains the lowest level reached by any update.

    Parameters
    ----------
    A : sparse matrix or array_like
        Square matrix to factor.
    lfil : int or list, optional
        Maximum fill level (default 1). A scalar applies to all blocks.
        Three values set the levels for B, E/F and S. With two values,
        S uses the level for B.
    nB : int, optional
        Size of the B block, an integer with 0 <= nB <= n.
        Default is n (full factorization).
    modified : bool, optional
        If True, use modified ILU (dropped entries added to diagonal).
        Default is False.
    dtype : numpy dtype, optional
        Data type for computation. Default is A's dtype.

    Returns
    -------
    result : ILUResult
        Triangular factors and reciprocal pivots. For a partial factorization,
        the result also includes the transformed couplings and Schur complement.

    Notes
    -----
    Even with ``modified=True``, a zero or tiny pivot is replaced using
    ``1e-4 * mean_j |a_ij|`` over the stored entries of the original row.
    The replacement keeps the pivot's sign or complex phase and is
    positive real for exact zeros. The result reports ``n_pivot_replaced``
    and ``first_pivot_replaced`` (zero-based, -1 if none). A single warning
    is issued if any pivots were replaced.
    """
    A = ensure_csr(A, finite=True)
    n = A.shape[0]

    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be square")

    nB = check_nB(nB, n)
    levels = tuple(min(n, level) for level in check_levels(lfil))

    dtype = get_dtype(A, dtype)
    if A.dtype != dtype:
        A = A.astype(dtype)

    if _backend._use_compiled(dtype, backend):
        indptr, indices, data = _backend._csr_args(A)
        arrays = _backend._core.iluk(
            indptr, indices, data, n, int(nB),
            *levels, bool(modified),
        )
        result = _result_from_arrays(arrays, n, nB, dtype)
    else:
        symbolic = _symbolic_rows(nB, *levels, dtype.type(0))
        result = fixed_pattern(A, nB, modified, symbolic)
    _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "iluk")
    return result


def _symbolic_rows(nB, block, coupling, schur, zero):
    upper_levels = []

    def expand(i, row):
        split = min(i, nB)
        left, right = (block, coupling) if i < nB else (coupling, schur)
        level = dict.fromkeys(row, 0)
        pending = [j for j in row if j < split]
        heapq.heapify(pending)
        while pending:
            pivot = heapq.heappop(pending)
            for col, ulevel in upper_levels[pivot].items():
                candidate = level[pivot] + ulevel + 1
                if candidate > (left if col < nB else right):
                    continue
                if col not in row:
                    row[col] = zero
                    if col < split:
                        heapq.heappush(pending, col)
                elif candidate >= level[col]:
                    continue
                # Every path to col goes through a smaller pivot, so its
                # minimum level is final when col reaches the heap front.
                level[col] = candidate
        if i < nB:
            upper_levels.append({j: level[j] for j in sorted(row) if j > i})

    return expand
