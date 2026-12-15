"""Level-of-fill incomplete LU with optional partial elimination."""

from __future__ import annotations

from typing import Optional, Union, List, Tuple
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, spmatrix
import heapq

from schurilu import backend as _backend
from schurilu.preconditioners._base import (
    ILUResult, _inverse_pivot, _result_from_arrays, _warn_replaced_pivots,
)
from schurilu.preconditioners._params import check_levels, check_nB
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
    lfilb, lfilef, lfils = check_levels(lfil)

    dtype = get_dtype(A, dtype)
    if A.dtype != dtype:
        A = A.astype(dtype)

    if _backend._use_compiled(dtype, backend):
        indptr, indices, data = _backend._csr_args(A)
        arrays = _backend._core.iluk(
            indptr, indices, data, n, int(nB),
            lfilb, lfilef, lfils, bool(modified),
        )
        result = _result_from_arrays(arrays, n, nB, dtype)
        _warn_replaced_pivots(result.n_pivot_replaced, result.first_pivot_replaced, "iluk")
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

    # Fill levels are indexed by column, independently of the order in the row workspace.
    levl = np.full(n, -1, dtype=np.int32)
    levu = np.full(n, -1, dtype=np.int32)

    iw = -np.ones(n, dtype=np.int64)
    iL = np.zeros(n, dtype=np.int64)
    wL = np.zeros(n, dtype=dtype)
    iU = np.zeros(n, dtype=np.int64)
    wU = np.zeros(n, dtype=dtype)
    lU = np.zeros(n, dtype=np.int32)

    # Keep levels for symbolic elimination and values for numeric updates.
    U_levels = [[] for _ in range(n)]
    U_values = [{} for _ in range(n)]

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
                levl[col] = 0
                iL[lenl] = col
                wL[lenl] = val
                lenl += 1
            elif col > i:
                iw[col] = lenu
                levu[col] = 0
                iU[lenu] = col
                wU[lenu] = val
                lenu += 1
            else:
                dd = val

        # Process pivots in column order. When several paths reach the same column,
        # the smallest level must propagate to later fill.
        l_heap = [(iL[j], 0) for j in range(lenl)]
        heapq.heapify(l_heap)
        processed = set()

        while l_heap:
            jpiv, lev_jpiv = heapq.heappop(l_heap)
            if jpiv in processed:
                continue
            if lev_jpiv > lfilb:
                levl[jpiv] = -1
                continue
            processed.add(jpiv)

            for ucol, ulev in U_levels[jpiv]:
                new_lev = lev_jpiv + ulev + 1

                if ucol < i:
                    if new_lev <= lfilb:
                        if iw[ucol] < 0:
                            iw[ucol] = lenl
                            levl[ucol] = new_lev
                            iL[lenl] = ucol
                            wL[lenl] = np.zeros(1, dtype=dtype)[0]
                            lenl += 1
                            heapq.heappush(l_heap, (ucol, new_lev))
                        elif levl[ucol] > new_lev:
                            levl[ucol] = new_lev
                            heapq.heappush(l_heap, (ucol, new_lev))
                elif ucol > i:
                    lfil_check = lfilb if ucol < nB else lfilef
                    if new_lev <= lfil_check:
                        if iw[ucol] < 0:
                            iw[ucol] = lenu
                            levu[ucol] = new_lev
                            iU[lenu] = ucol
                            wU[lenu] = np.zeros(1, dtype=dtype)[0]
                            lenu += 1
                        elif levu[ucol] > new_lev:
                            levu[ucol] = new_lev

        if lenl > 0:
            order = np.argsort(iL[:lenl])
            iL[:lenl] = iL[:lenl][order]
            wL[:lenl] = wL[:lenl][order]
            levl_temp = np.array([levl[iL[j]] for j in range(lenl)])
            for j in range(lenl):
                iw[iL[j]] = j
                levl[iL[j]] = levl_temp[j]

        # The symbolic pass fixes the pattern before any numerical updates.
        for j in range(lenl):
            jpiv = iL[j]
            if levl[jpiv] < 0 or levl[jpiv] > lfilb:
                continue
            dpiv = wL[j] * D[jpiv]
            wL[j] = dpiv

            for ucol, uval in U_values[jpiv].items():
                jpos = iw[ucol]

                if jpos < 0:
                    drop = drop - uval * dpiv
                    continue

                lxu = -uval * dpiv

                if ucol < i:
                    wL[jpos] = wL[jpos] + lxu
                elif ucol > i:
                    wU[jpos] = wU[jpos] + lxu
                else:
                    dd = dd + lxu

        iw[i] = -1

        final_lenl = 0
        for j in range(lenl):
            col = iL[j]
            if levl[col] >= 0 and levl[col] <= lfilb:
                iL[final_lenl] = col
                wL[final_lenl] = wL[j]
                final_lenl += 1
            iw[col] = -1
            levl[col] = -1
        lenl = final_lenl

        final_lenu = 0
        for j in range(lenu):
            col = iU[j]
            lfil_check = lfilb if col < nB else lfilef
            if levu[col] >= 0 and levu[col] <= lfil_check:
                iU[final_lenu] = col
                wU[final_lenu] = wU[j]
                lU[final_lenu] = levu[col]
                final_lenu += 1
            iw[col] = -1
            levu[col] = -1
        lenu = final_lenu

        if lenl > 0:
            if L_ptr + lenl > L_size:
                while L_ptr + lenl > L_size:
                    L_size = int(L_size * expand_fact + 1)
                L_indices = np.resize(L_indices, L_size)
                L_data = np.resize(L_data, L_size)

            order = np.argsort(iL[:lenl])
            L_indices[L_ptr : L_ptr + lenl] = iL[:lenl][order]
            L_data[L_ptr : L_ptr + lenl] = wL[:lenl][order]
        L_ptr += lenl
        L_indptr[i + 1] = L_ptr

        if modified:
            dd = dd + drop

        D[i], replaced = _inverse_pivot(dd, A_data[row_start:row_end], 0.0)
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

            order = np.argsort(iU[:lenu])
            sorted_cols = iU[:lenu][order]
            sorted_vals = wU[:lenu][order]
            sorted_levs = lU[:lenu][order]
            U_indices[U_ptr : U_ptr + lenu] = sorted_cols
            U_data[U_ptr : U_ptr + lenu] = sorted_vals

            for j in range(lenu):
                col = sorted_cols[j]
                U_levels[i].append((col, int(sorted_levs[j])))
                U_values[i][col] = sorted_vals[j]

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
                levl[col] = 0
                iL[lenl] = col
                wL[lenl] = val
                lenl += 1
            elif col != i:
                iw[col] = lenu
                levu[col] = 0
                iU[lenu] = col
                wU[lenu] = val
                lenu += 1
            else:
                dd = val

        # Use the coupling limit for pivots in E and the Schur limit for fill in S.
        l_heap = [(iL[j], 0) for j in range(lenl)]
        heapq.heapify(l_heap)
        processed = set()

        while l_heap:
            jpiv, lev_jpiv = heapq.heappop(l_heap)
            if jpiv in processed:
                continue
            if lev_jpiv > lfilef:
                levl[jpiv] = -1
                continue
            processed.add(jpiv)

            for ucol, ulev in U_levels[jpiv]:
                new_lev = lev_jpiv + ulev + 1

                if ucol < nB:
                    if new_lev <= lfilef:
                        if iw[ucol] < 0:
                            iw[ucol] = lenl
                            levl[ucol] = new_lev
                            iL[lenl] = ucol
                            wL[lenl] = np.zeros(1, dtype=dtype)[0]
                            lenl += 1
                            heapq.heappush(l_heap, (ucol, new_lev))
                        elif levl[ucol] > new_lev:
                            levl[ucol] = new_lev
                            heapq.heappush(l_heap, (ucol, new_lev))
                elif ucol != i:
                    if new_lev <= lfils:
                        if iw[ucol] < 0:
                            iw[ucol] = lenu
                            levu[ucol] = new_lev
                            iU[lenu] = ucol
                            wU[lenu] = np.zeros(1, dtype=dtype)[0]
                            lenu += 1
                        elif levu[ucol] > new_lev:
                            levu[ucol] = new_lev

        if lenl > 0:
            order = np.argsort(iL[:lenl])
            iL[:lenl] = iL[:lenl][order]
            wL[:lenl] = wL[:lenl][order]
            levl_temp = np.array([levl[iL[j]] for j in range(lenl)])
            for j in range(lenl):
                iw[iL[j]] = j
                levl[iL[j]] = levl_temp[j]

        for j in range(lenl):
            jpiv = iL[j]
            if levl[jpiv] < 0 or levl[jpiv] > lfilef:
                continue
            dpiv = wL[j] * D[jpiv]
            wL[j] = dpiv

            for ucol, uval in U_values[jpiv].items():
                jpos = iw[ucol]

                if jpos < 0:
                    drop = drop - uval * dpiv
                    continue

                lxu = -uval * dpiv

                if ucol < nB:
                    wL[jpos] = wL[jpos] + lxu
                elif ucol != i:
                    wU[jpos] = wU[jpos] + lxu
                else:
                    dd = dd + lxu

        if modified:
            dd = dd + drop

        iw[i] = -1

        final_lenl = 0
        for j in range(lenl):
            col = iL[j]
            if levl[col] >= 0 and levl[col] <= lfilef:
                iL[final_lenl] = col
                wL[final_lenl] = wL[j]
                final_lenl += 1
            iw[col] = -1
            levl[col] = -1
        lenl = final_lenl

        final_lenu = 0
        for j in range(lenu):
            col = iU[j]
            if levu[col] >= 0 and levu[col] <= lfils:
                iU[final_lenu] = col
                wU[final_lenu] = wU[j]
                final_lenu += 1
            iw[col] = -1
            levu[col] = -1
        lenu = final_lenu

        # Store the transformed coupling E U_B^{-1} in the last rows of L.
        if lenl > 0:
            if L_ptr + lenl > L_size:
                while L_ptr + lenl > L_size:
                    L_size = int(L_size * expand_fact + 1)
                L_indices = np.resize(L_indices, L_size)
                L_data = np.resize(L_data, L_size)

            order = np.argsort(iL[:lenl])
            L_indices[L_ptr : L_ptr + lenl] = iL[:lenl][order]
            L_data[L_ptr : L_ptr + lenl] = wL[:lenl][order]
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
    _warn_replaced_pivots(n_pivot_replaced, first_pivot_replaced, "iluk")
    return result
