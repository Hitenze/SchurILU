"""Zero-fill incomplete LU with optional partial elimination."""

from __future__ import annotations

from typing import Optional, Union
import numpy.typing as npt
from scipy.sparse import spmatrix

from schurilu import backend as _backend
from schurilu.preconditioners._base import (
    ILUResult, _result_from_arrays, _warn_replaced_pivots,
)
from schurilu.preconditioners._params import check_nB
from schurilu.preconditioners._rows import fixed_pattern
from schurilu.utils._helpers import ensure_csr, get_dtype


def ilu0(
    A: Union[spmatrix, npt.ArrayLike],
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    *,
    backend: Optional[str] = None,
) -> ILUResult:
    """
    Compute ILU(0) on the original sparsity pattern of A.

    For ``nB < n``, factor the leading ``nB`` rows and columns and return
    the approximate Schur complement of that block.

    Parameters
    ----------
    A : sparse matrix or array_like
        Square matrix to factor.
    nB : int, optional
        Size of the B block, an integer with 0 <= nB <= n.
        Default is n (full factorization).
    modified : bool, optional
        If True, add dropped entries to the diagonal and raise zero or
        tiny pivots to the numerical floor ``max(tiny, eps * max_j |a_ij|)``
        to preserve row sums as closely as possible. Default is False.
    dtype : numpy dtype, optional
        Data type for computation. Default is A's dtype.

    Returns
    -------
    result : ILUResult
        Triangular factors and reciprocal pivots. For a partial factorization,
        the result also includes the transformed couplings and Schur complement.

    Notes
    -----
    By default, a zero or tiny pivot is replaced using
    ``1e-4 * mean_j |a_ij|`` over the stored entries of the original row.
    The replacement keeps the pivot's sign or complex phase and is
    positive real for exact zeros. The result reports ``n_pivot_replaced``
    and ``first_pivot_replaced`` (zero-based, -1 if none). A single warning
    is issued if any pivots were replaced.

    Examples
    --------
    >>> from schurilu import ilu0
    >>> import scipy.sparse as sp
    >>>     >>> A = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(100, 100))
    >>> result = ilu0(A)
    >>> b = np.ones(100)
    >>> x = result.solve(b)
    """
    A = ensure_csr(A, finite=True)
    n = A.shape[0]

    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be square")

    nB = check_nB(nB, n)
    dtype = get_dtype(A, dtype)
    if A.dtype != dtype:
        A = A.astype(dtype)

    if _backend._use_compiled(dtype, backend):
        indptr, indices, data = _backend._csr_args(A)
        arrays = _backend._core.ilu0(indptr, indices, data, n, int(nB), bool(modified))
        result = _result_from_arrays(arrays, n, nB, dtype)
    else:
        result = fixed_pattern(A, nB, modified)
    _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "ilu0", modified)
    return result
