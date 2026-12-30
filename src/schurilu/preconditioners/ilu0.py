from __future__ import annotations

from typing import Any, Optional, Union

import numpy.typing as npt
from scipy.sparse import spmatrix

from schurilu import backend as _backend
from schurilu._params import check_nB
from schurilu.preconditioners._base import (
    ILUResult,
    _factor_input,
    _on_gpu,
    _result_from_arrays,
    _warn_replaced_pivots,
    _warn_unstable_solve,
)
from schurilu.preconditioners._rows import fixed_pattern


def _factor(A, nB, modified, dtype, backend=None) -> ILUResult:
    if _backend._use_compiled(dtype, backend):
        arrays = _backend._factorize("ilu0", A, nB, bool(modified))
        return _result_from_arrays(arrays, A.shape[0], nB, dtype)
    return fixed_pattern(A, nB, modified)


def ilu0(
    A: Union[spmatrix, npt.ArrayLike],
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    backend: Optional[str] = None,
    check_finite: bool = True,
    check_stability: bool = True,
) -> ILUResult:
    """Compute a full or partial ILU(0) factorization.

    For a matrix on a GPU, made by sip.SpMV(A, device="cuda"), setup and solve run there.
    """
    if _on_gpu(A, backend):
        from schurilu.gpu._ilu0 import ilu0 as build

        result: Any = build(A, nB, modified, dtype, check_finite=check_finite)
    else:
        A, dtype = _factor_input(A, dtype, check_finite=check_finite)
        result = _factor(A, check_nB(nB, A.shape[0]), modified, dtype, backend)
    _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "ilu0")
    if check_stability:
        _warn_unstable_solve(result, "ilu0")
    return result
