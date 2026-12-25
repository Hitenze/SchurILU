from __future__ import annotations

from typing import Optional, Union

import numpy.typing as npt
from scipy.sparse import spmatrix

from schurilu import backend as _backend
from schurilu._params import check_nB
from schurilu.preconditioners._base import (
    ILUResult,
    _factor_input,
    _result_from_arrays,
    _warn_replaced_pivots,
    _warn_unstable_solve,
)
from schurilu.preconditioners._rows import fixed_pattern


def ilu0(
    A: Union[spmatrix, npt.ArrayLike],
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    backend: Optional[str] = None,
    check_finite: bool = True,
) -> ILUResult:
    """Compute a full or partial ILU(0) factorization."""
    A, dtype = _factor_input(A, dtype, check_finite=check_finite)
    n = A.shape[0]
    nB = check_nB(nB, n)

    if _backend._use_compiled(dtype, backend):
        indptr, indices, data = _backend._csr_args(A)
        arrays = _backend._core.ilu0(indptr, indices, data, n, int(nB), bool(modified))
        result = _result_from_arrays(arrays, n, nB, dtype)
    else:
        result = fixed_pattern(A, nB, modified)
    _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "ilu0")
    _warn_unstable_solve(result, "ilu0")
    return result
