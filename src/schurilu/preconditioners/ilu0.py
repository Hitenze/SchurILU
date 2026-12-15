"""Zero-fill incomplete LU with optional partial elimination."""

from __future__ import annotations

from typing import Optional, Union
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, spmatrix

from schurilu import backend as _backend
from schurilu.preconditioners._base import (
    ILUResult, _inverse_pivot, _result_from_arrays, _warn_replaced_pivots,
)
from schurilu.preconditioners._params import check_nB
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
    >>> import numpy as np
    >>> A = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(100, 100))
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
        _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "ilu0", modified)
        return result

    nS = n - nB

    A_indptr = A.indptr
    A_indices = A.indices
    A_data = A.data

    nnz = A.nnz
    expand_fact = 1.25

    L_size = max(nB + nnz // 2, 1)
    U_size = L_size
    S_size = max(nS + nnz * nS // n, 1) if nS > 0 else 1

    L_indptr = np.zeros(n + 1, dtype=np.int64)
    L_indices = np.zeros(L_size, dtype=np.int64)
    L_data = np.zeros(L_size, dtype=dtype)

    U_indptr = np.zeros(n + 1, dtype=np.int64)
    U_indices = np.zeros(U_size, dtype=np.int64)
    U_data = np.zeros(U_size, dtype=dtype)

    S_indptr = np.zeros(nS + 1, dtype=np.int64)
    S_indices = np.zeros(S_size, dtype=np.int64)
    S_data = np.zeros(S_size, dtype=dtype)

    D = np.zeros(n, dtype=dtype)

    # iw[col] points into wL or wU. A negative index marks an inactive column.
    iw = -np.ones(n, dtype=np.int64)
    iL = np.zeros(n, dtype=np.int64)
    wL = np.zeros(n, dtype=dtype)
    iU = np.zeros(n, dtype=np.int64)
    wU = np.zeros(n, dtype=dtype)

    L_ptr = 0
    U_ptr = 0
    S_ptr = 0

    # Factor B and update the upper coupling block F.
    n_pivot_replaced, first_pivot_replaced = 0, -1
    for i in range(nB):
        row_start = A_indptr[i]
        row_end = A_indptr[i + 1]

        drop = np.zeros(1, dtype=dtype)[0]
        dd = np.zeros(1, dtype=dtype)[0]
        lenl = 0
        lenu = 0
        iw[i] = i

        for k in range(row_start, row_end):
            col = A_indices[k]
            val = A_data[k]

            if col < i:
                iw[col] = lenl
                iL[lenl] = col
                wL[lenl] = val
                lenl += 1
            elif col > i:
                iw[col] = lenu
                iU[lenu] = col
                wU[lenu] = val
                lenu += 1
            else:
                dd = val

        # Eliminate lower entries in increasing pivot order.
        if lenl > 0:
            order = np.argsort(iL[:lenl])
            iL[:lenl] = iL[:lenl][order]
            wL[:lenl] = wL[:lenl][order]
            for j in range(lenl):
                iw[iL[j]] = j

        for j in range(lenl):
            jpiv = iL[j]
            dpiv = wL[j] * D[jpiv]
            wL[j] = dpiv

            iw[jpiv] = -1

            U_row_start = U_indptr[jpiv]
            U_row_end = U_indptr[jpiv + 1]

            for k in range(U_row_start, U_row_end):
                col = U_indices[k]
                jpos = iw[col]

                if jpos < 0:
                    # MILU adds the discarded updates to the diagonal to preserve row sums.
                    drop = drop - U_data[k] * dpiv
                    continue

                lxu = -U_data[k] * dpiv

                if col < i:
                    wL[jpos] = wL[jpos] + lxu
                elif col > i:
                    wU[jpos] = wU[jpos] + lxu
                else:
                    dd = dd + lxu

        iw[i] = -1
        for j in range(lenu):
            iw[iU[j]] = -1

        if lenl > 0:
            if L_ptr + lenl > L_size:
                while L_ptr + lenl > L_size:
                    L_size = int(L_size * expand_fact + 1)
                L_indices = np.resize(L_indices, L_size)
                L_data = np.resize(L_data, L_size)

            L_indices[L_ptr : L_ptr + lenl] = iL[:lenl]
            L_data[L_ptr : L_ptr + lenl] = wL[:lenl]
        L_ptr += lenl
        L_indptr[i + 1] = L_ptr

        if modified:
            dd = dd + drop

        D[i], replaced = _inverse_pivot(dd, A_data[row_start:row_end], 0.0, modified)
        if replaced:
            if n_pivot_replaced == 0:
                first_pivot_replaced = i
            n_pivot_replaced += 1

        if lenu > 0:
            if U_ptr + lenu > U_size:
                while U_ptr + lenu > U_size:
                    U_size = int(U_size * expand_fact + 1)
                U_indices = np.resize(U_indices, U_size)
                U_data = np.resize(U_data, U_size)

            U_indices[U_ptr : U_ptr + lenu] = iU[:lenu]
            U_data[U_ptr : U_ptr + lenu] = wU[:lenu]
        U_ptr += lenu
        U_indptr[i + 1] = U_ptr

    # Eliminate only columns of B. The remaining columns form the Schur complement.
    for i in range(nB, n):
        row_start = A_indptr[i]
        row_end = A_indptr[i + 1]

        drop = np.zeros(1, dtype=dtype)[0]
        dd = np.zeros(1, dtype=dtype)[0]
        lenl = 0
        lenu = 0

        iw[i] = nB

        for k in range(row_start, row_end):
            col = A_indices[k]
            val = A_data[k]

            if col < nB:
                iw[col] = lenl
                iL[lenl] = col
                wL[lenl] = val
                lenl += 1
            elif col != i:
                iw[col] = lenu
                iU[lenu] = col
                wU[lenu] = val
                lenu += 1
            else:
                dd = val

        if lenl > 0:
            order = np.argsort(iL[:lenl])
            iL[:lenl] = iL[:lenl][order]
            wL[:lenl] = wL[:lenl][order]
            for j in range(lenl):
                iw[iL[j]] = j

        for j in range(lenl):
            jpiv = iL[j]
            dpiv = wL[j] * D[jpiv]
            wL[j] = dpiv

            iw[jpiv] = -1

            U_row_start = U_indptr[jpiv]
            U_row_end = U_indptr[jpiv + 1]

            for k in range(U_row_start, U_row_end):
                col = U_indices[k]
                jpos = iw[col]

                if jpos < 0:
                    drop = drop - U_data[k] * dpiv
                    continue

                lxu = -U_data[k] * dpiv

                if col < nB:
                    wL[jpos] = wL[jpos] + lxu
                elif col != i:
                    wU[jpos] = wU[jpos] + lxu
                else:
                    dd = dd + lxu

        if modified:
            dd = dd + drop

        iw[i] = -1
        for k in range(lenu):
            iw[iU[k]] = -1

        # Store the transformed coupling E U_B^{-1} in the last rows of L.
        if lenl > 0:
            if L_ptr + lenl > L_size:
                while L_ptr + lenl > L_size:
                    L_size = int(L_size * expand_fact + 1)
                L_indices = np.resize(L_indices, L_size)
                L_data = np.resize(L_data, L_size)

            L_indices[L_ptr : L_ptr + lenl] = iL[:lenl]
            L_data[L_ptr : L_ptr + lenl] = wL[:lenl]
        L_ptr += lenl
        L_indptr[i + 1] = L_ptr

        si = i - nB

        if S_ptr + lenu + 1 > S_size:
            while S_ptr + lenu + 1 > S_size:
                S_size = int(S_size * expand_fact + 1)
            S_indices = np.resize(S_indices, S_size)
            S_data = np.resize(S_data, S_size)

        S_indices[S_ptr] = si
        S_data[S_ptr] = dd
        S_ptr += 1

        if lenu > 0:
            S_indices[S_ptr : S_ptr + lenu] = iU[:lenu] - nB
            S_data[S_ptr : S_ptr + lenu] = wU[:lenu]
        S_ptr += lenu

        S_indptr[si + 1] = S_ptr

    if nB < n:
        U_indptr[nB + 1 :] = U_ptr

    L_indices = L_indices[:L_ptr]
    L_data = L_data[:L_ptr]
    U_indices = U_indices[:U_ptr]
    U_data = U_data[:U_ptr]
    S_indices = S_indices[:S_ptr]
    S_data = S_data[:S_ptr]

    L = csr_matrix((L_data, L_indices, L_indptr), shape=(n, n), dtype=dtype)
    U = csr_matrix((U_data, U_indices, U_indptr), shape=(n, n), dtype=dtype)

    if nB < n:
        S = csr_matrix((S_data, S_indices, S_indptr), shape=(nS, nS), dtype=dtype)
        E = L[nB:, :nB].tocsr()
        F = U[:nB, nB:].tocsr()
    else:
        E = None
        F = None
        S = None

    result = ILUResult(L, D, U, E=E, F=F, S=S, n=n, nB=nB, backend="python")
    result.n_pivot_replaced = n_pivot_replaced
    result.first_pivot_replaced = first_pivot_replaced
    _warn_replaced_pivots(n_pivot_replaced, first_pivot_replaced, "ilu0", modified)
    return result
