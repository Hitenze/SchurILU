from __future__ import annotations

import heapq
from typing import List, Optional, Tuple, Union

import numpy.typing as npt
from scipy.sparse import spmatrix

from schurilu import backend as _backend
from schurilu._params import check_levels, check_nB
from schurilu.preconditioners._base import (
    ILUResult,
    _factor_input,
    _on_gpu,
    _result_from_arrays,
    _warn_replaced_pivots,
    _warn_unstable_solve,
)
from schurilu.preconditioners._rows import fixed_pattern


def iluk(
    A: Union[spmatrix, npt.ArrayLike],
    lfil: Union[int, List[int], Tuple[int, ...]] = 1,
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUResult:
    """Compute level-of-fill ILU, eliminating the first nB rows."""
    if _on_gpu(A, backend):
        from schurilu import parallel

        return parallel.iluk(A, lfil, nB, modified, dtype, check_finite=check_finite,
                             check_stability=check_stability)  # type: ignore[return-value]
    A, dtype = _factor_input(A, dtype, check_finite=check_finite)
    n = A.shape[0]
    nB = check_nB(nB, n)
    b, ef, s = check_levels(lfil)
    levels = min(n, b), min(n, ef), min(n, s)

    if _backend._use_compiled(dtype, backend):
        arrays = _backend._factorize(
            "iluk", A, nB,
            *levels, bool(modified),
        )
        result = _result_from_arrays(arrays, n, nB, dtype)
    else:
        symbolic = _symbolic_rows(nB, *levels, dtype.type(0))
        result = fixed_pattern(A, nB, modified, symbolic)
    _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "iluk")
    if check_stability:
        _warn_unstable_solve(result, "iluk")
    return result


def _symbolic_rows(nB, block, coupling, schur, zero):
    upper_levels: list[dict[int, int]] = []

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
                level[col] = candidate
        if i < nB:
            upper_levels.append({j: level[j] for j in sorted(row) if j > i})

    return expand
