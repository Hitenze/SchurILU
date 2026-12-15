"""
ILUT factorization with threshold-based dropping and Schur complement support.
"""

from __future__ import annotations

from typing import Optional, Union, List, Tuple
import numpy as np
import numpy.typing as npt
from scipy.linalg import norm
from scipy.sparse import csr_matrix, spmatrix
import heapq

from schurilu import backend as _backend
from schurilu.preconditioners._base import ILUResult, _inverse_pivot, _result_from_arrays
from operator import index

from schurilu.utils._helpers import ensure_csr, get_dtype

def _all_int(*values):
    try:
        for v in values:
            index(v)
    except TypeError:
        return False
    return True


def _all_real(*values):
    return all(
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, bool)
        for v in values
    )



def _keep_entries(columns, work, threshold, limit, strict=False):
    entries = [(col, work[col], abs(work[col])) for col in columns
               if (abs(work[col]) > threshold if strict
                   else abs(work[col]) >= threshold)]
    entries.sort(key=lambda entry: -entry[2])
    return sorted(entries[:limit], key=lambda entry: entry[0])


def _discarded_sum(columns, kept, work, upper_row_sums=None):
    kept_cols = {col for col, _, _ in kept}
    dropped = (col for col in columns if col not in kept_cols)
    if upper_row_sums is None:
        return sum(work[col] for col in dropped)
    return sum(work[col] * upper_row_sums[col] for col in dropped)


def ilut(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: Union[float, List[float], Tuple[float, ...]] = 1e-2,
    lfil: Union[int, List[int], Tuple[int, ...]] = 100,
    nB: Optional[int] = None,
    modified: bool = False,
    dtype: Optional[npt.DTypeLike] = None,
    drop_fill: bool = False,
) -> ILUResult:
    """
    Compute the ILUT factorization with optional Schur complement.

    ILUT computes an incomplete LU factorization using threshold-based dropping.
    Entries with |value| < droptol * ||row|| are dropped, and the number of
    entries per row is limited by lfil.

    Parameters
    ----------
    A : sparse matrix
        Input matrix (will be converted to CSR format).
    droptol : float or list, optional
        Drop tolerance. Entries with |value| < droptol * ||row|| are dropped.
        Can be:
        - float: Same tolerance for all parts (default 1e-2)
        - [drolb, drolef, drols]: Different tolerances for B, E/F, and S parts
    lfil : int or list, optional
        Maximum fill per row. Can be:
        - int: Same limit for all parts (default 100)
        - [lfilb, lfilef, lfils]: Different limits for B, E/F, and S parts
    nB : int, optional
        Size of the B block. Default is n (full factorization).
    modified : bool, optional
        If True, use modified ILU (dropped entries added to diagonal).
        Default is False.
    dtype : numpy dtype, optional
        Data type for computation. Default is A's dtype.
    drop_fill : bool, optional
        If True, skip new fill smaller than the drop threshold during
        elimination, as pargemslr does. Faster; results differ. Default False.

    Returns
    -------
    result : ILUResult
        Object containing L, D, U factors and optionally E, F, S.

    Notes
    -----
    The factorization is stored as:
    - L: Lower triangular without diagonal (unit diagonal implied)
    - D: Inverse of diagonal of U (1/d_ii)
    - U: Upper triangular without diagonal
    - E: E * U^{-1} block (when nB < n)
    - F: L^{-1} * F block (when nB < n)
    - S: Schur complement (when nB < n)
    """
    # Convert to CSR and get dimensions
    A = ensure_csr(A, finite=True)
    n = A.shape[0]

    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be square")

    if nB is None:
        nB = n

    if nB < 0 or nB > n:
        raise ValueError(f"nB must be between 0 and n={n}, got {nB}")

    # Parse droptol
    if isinstance(droptol, (list, tuple)):
        if len(droptol) >= 3:
            drolb, drolef, drols = droptol[0], droptol[1], droptol[2]
        elif len(droptol) == 2:
            drolb, drolef, drols = droptol[0], droptol[1], droptol[0]
        else:
            drolb = drolef = drols = droptol[0]
    else:
        drolb = drolef = drols = droptol

    # Parse lfil
    if isinstance(lfil, (list, tuple)):
        if len(lfil) >= 3:
            lfilb, lfilef, lfils = lfil[0], lfil[1], lfil[2]
        elif len(lfil) == 2:
            lfilb, lfilef, lfils = lfil[0], lfil[1], lfil[0]
        else:
            lfilb = lfilef = lfils = lfil[0]
    else:
        lfilb = lfilef = lfils = lfil

    # Determine dtype
    dtype = get_dtype(A, dtype)

    # Convert A to the desired dtype
    if A.dtype != dtype:
        A = A.astype(dtype)

    if (
        _backend._use_compiled(dtype)
        and _all_int(lfilb, lfilef, lfils)
        and _all_real(drolb, drolef, drols)
    ):
        indptr, indices, data = _backend._csr_args(A)
        arrays = _backend._core.ilut(
            indptr, indices, data, n, int(nB),
            float(drolb), float(drolef), float(drols),
            index(lfilb), index(lfilef), index(lfils), bool(modified),
            bool(drop_fill),
        )
        return _result_from_arrays(arrays, n, nB, dtype)

    nS = n - nB

    # Get CSR data
    A_indptr = A.indptr
    A_indices = A.indices
    A_data = A.data

    # Estimate sizes
    nnz = A.nnz
    expand_fact = 1.25

    L_size = max(nB * lfilb + nS * lfilef, nnz, 1)
    U_size = L_size
    S_size = max(nS * (lfils + 1), 1) if nS > 0 else 1

    # Allocate arrays for L
    L_indptr = np.zeros(n + 1, dtype=np.int64)
    L_indices = np.zeros(L_size, dtype=np.int64)
    L_data = np.zeros(L_size, dtype=dtype)

    # Allocate arrays for U
    U_indptr = np.zeros(n + 1, dtype=np.int64)
    U_indices = np.zeros(U_size, dtype=np.int64)
    U_data = np.zeros(U_size, dtype=dtype)

    # Allocate arrays for S
    S_indptr = np.zeros(nS + 1, dtype=np.int64)
    S_indices = np.zeros(S_size, dtype=np.int64)
    S_data = np.zeros(S_size, dtype=dtype)

    # Diagonal (stored as inverse)
    D = np.zeros(n, dtype=dtype)

    # Working arrays
    iw = -np.ones(n, dtype=np.int64)
    w = np.zeros(n, dtype=dtype)

    # Store U data for elimination
    U_values = [{} for _ in range(n)]
    upper_row_sums = np.zeros(nB, dtype=dtype) if modified else None

    L_ptr = 0
    U_ptr = 0
    S_ptr = 0

    # ===== B part factorization (rows 0 to nB-1) =====
    for i in range(nB):
        row_start = A_indptr[i]
        row_end = A_indptr[i + 1]

        dd = np.zeros(1, dtype=dtype)[0]
        lenl = 0
        lenu = 0

        # Compute row norm for dropping
        row_norm = norm(A_data[row_start:row_end]) if row_end > row_start else 0.0
        skip = np.zeros(1, dtype=dtype)[0]

        # Copy row entries to working arrays
        iL = np.zeros(n, dtype=np.int64)
        iU = np.zeros(n, dtype=np.int64)

        for k in range(row_start, row_end):
            col = A_indices[k]
            val = A_data[k]

            if col < i:
                iw[col] = lenl
                iL[lenl] = col
                w[col] = val
                lenl += 1
            elif col > i:
                iw[col] = lenu
                iU[lenu] = col
                w[col] = val
                lenu += 1
            else:
                dd = val

        # Use heap to process L entries in column order
        l_heap = list(iL[:lenl])
        heapq.heapify(l_heap)
        processed = set()

        # Elimination: process L entries in column order using heap
        while l_heap:
            jpiv = heapq.heappop(l_heap)
            if jpiv in processed:
                continue
            processed.add(jpiv)

            dpiv = w[jpiv] * D[jpiv]
            w[jpiv] = dpiv

            # Loop through U[jpiv, :]
            for ucol, uval in U_values[jpiv].items():
                if iw[ucol] >= 0:
                    # Already in pattern
                    w[ucol] -= uval * dpiv
                elif ucol == i:
                    dd -= uval * dpiv
                elif ucol < i:
                    # Fill-in in L
                    if drop_fill and abs(-uval * dpiv) < drolb * row_norm:
                        if modified:
                            skip = skip + -uval * dpiv * D[ucol] * upper_row_sums[ucol]
                        continue
                    iw[ucol] = lenl
                    iL[lenl] = ucol
                    w[ucol] = -uval * dpiv
                    lenl += 1
                    heapq.heappush(l_heap, ucol)
                else:
                    # Fill-in in U (ucol > i)
                    if drop_fill and abs(-uval * dpiv) < (drolb if ucol < nB else drolef) * row_norm:
                        if modified:
                            skip = skip + -uval * dpiv
                        continue
                    iw[ucol] = lenu
                    iU[lenu] = ucol
                    w[ucol] = -uval * dpiv
                    lenu += 1

        lower = iL[:lenl]
        upper = iU[:lenu]
        l_entries = _keep_entries(lower, w, drolb * row_norm, lfilb)
        u_entries = _keep_entries(upper[upper < nB], w, drolb * row_norm, lfilb)
        u_entries += _keep_entries(upper[upper >= nB], w, drolef * row_norm, lfilef)
        if modified:
            dd += _discarded_sum(lower, l_entries, w, upper_row_sums)
            dd += _discarded_sum(upper, u_entries, w)
            if drop_fill:
                dd = dd + skip
        D[i] = _inverse_pivot(dd, A_data[row_start:row_end], floor_only=True)[0]
        if modified:
            upper_row_sums[i] = 1 / D[i] + sum(val for _, val, _ in u_entries)

        # Store L entries
        final_lenl = len(l_entries)
        if final_lenl > 0:
            if L_ptr + final_lenl > L_size:
                while L_ptr + final_lenl > L_size:
                    L_size = int(L_size * expand_fact + 1)
                L_indices = np.resize(L_indices, L_size)
                L_data = np.resize(L_data, L_size)

            for idx, (col, val, _) in enumerate(l_entries):
                L_indices[L_ptr + idx] = col
                L_data[L_ptr + idx] = val
        L_ptr += final_lenl
        L_indptr[i + 1] = L_ptr

        # Store U entries
        final_lenu = len(u_entries)
        if final_lenu > 0:
            if U_ptr + final_lenu > U_size:
                while U_ptr + final_lenu > U_size:
                    U_size = int(U_size * expand_fact + 1)
                U_indices = np.resize(U_indices, U_size)
                U_data = np.resize(U_data, U_size)

            for idx, (col, val, _) in enumerate(u_entries):
                U_indices[U_ptr + idx] = col
                U_data[U_ptr + idx] = val
                U_values[i][col] = val
        U_ptr += final_lenu
        U_indptr[i + 1] = U_ptr

        # Reset working arrays
        for j in range(lenl):
            col = iL[j]
            iw[col] = -1
            w[col] = np.zeros(1, dtype=dtype)[0]
        for j in range(lenu):
            col = iU[j]
            iw[col] = -1
            w[col] = np.zeros(1, dtype=dtype)[0]

    # ===== S part factorization (rows nB to n-1) =====
    for i in range(nB, n):
        row_start = A_indptr[i]
        row_end = A_indptr[i + 1]

        dd = np.zeros(1, dtype=dtype)[0]
        lenl = 0  # E part (cols < nB)
        lenu = 0  # S part off-diagonals

        # Compute row norm for dropping
        row_norm = norm(A_data[row_start:row_end]) if row_end > row_start else 0.0
        skip = np.zeros(1, dtype=dtype)[0]

        iL = np.zeros(n, dtype=np.int64)
        iU = np.zeros(n, dtype=np.int64)

        # Copy row entries to working arrays
        for k in range(row_start, row_end):
            col = A_indices[k]
            val = A_data[k]

            if col < nB:
                # E part (goes into L)
                iw[col] = lenl
                iL[lenl] = col
                w[col] = val
                lenl += 1
            elif col != i:
                # S part (off-diagonal)
                iw[col] = lenu
                iU[lenu] = col
                w[col] = val
                lenu += 1
            else:
                # Diagonal of S
                dd = val

        # Use heap to process L entries in column order
        l_heap = list(iL[:lenl])
        heapq.heapify(l_heap)
        processed = set()

        # Elimination
        while l_heap:
            jpiv = heapq.heappop(l_heap)
            if jpiv in processed:
                continue
            processed.add(jpiv)

            dpiv = w[jpiv] * D[jpiv]
            w[jpiv] = dpiv

            for ucol, uval in U_values[jpiv].items():
                if iw[ucol] >= 0:
                    w[ucol] -= uval * dpiv
                elif ucol == i:
                    dd -= uval * dpiv
                elif ucol < nB:
                    # Fill-in in E part
                    if drop_fill and abs(-uval * dpiv) < drolef * row_norm:
                        if modified:
                            skip = skip + -uval * dpiv * D[ucol] * upper_row_sums[ucol]
                        continue
                    iw[ucol] = lenl
                    iL[lenl] = ucol
                    w[ucol] = -uval * dpiv
                    lenl += 1
                    heapq.heappush(l_heap, ucol)
                elif ucol != i:
                    # Fill-in in S part
                    if drop_fill and abs(-uval * dpiv) < drols * row_norm:
                        if modified:
                            skip = skip + -uval * dpiv
                        continue
                    iw[ucol] = lenu
                    iU[lenu] = ucol
                    w[ucol] = -uval * dpiv
                    lenu += 1

        lower = iL[:lenl]
        upper = iU[:lenu]
        l_entries = _keep_entries(lower, w, drolef * row_norm, lfilef)
        s_entries = _keep_entries(upper, w, drols * row_norm, lfils)
        if modified:
            dd += _discarded_sum(lower, l_entries, w, upper_row_sums)
            dd += _discarded_sum(upper, s_entries, w)
            if drop_fill:
                dd = dd + skip

        final_lenl = len(l_entries)
        if final_lenl > 0:
            if L_ptr + final_lenl > L_size:
                while L_ptr + final_lenl > L_size:
                    L_size = int(L_size * expand_fact + 1)
                L_indices = np.resize(L_indices, L_size)
                L_data = np.resize(L_data, L_size)

            for idx, (col, val, _) in enumerate(l_entries):
                L_indices[L_ptr + idx] = col
                L_data[L_ptr + idx] = val
        L_ptr += final_lenl
        L_indptr[i + 1] = L_ptr

        # Store S entries (diagonal + off-diagonal)
        si = i - nB

        final_lenu = len(s_entries)
        if S_ptr + final_lenu + 1 > S_size:
            while S_ptr + final_lenu + 1 > S_size:
                S_size = int(S_size * expand_fact + 1)
            S_indices = np.resize(S_indices, S_size)
            S_data = np.resize(S_data, S_size)

        # Store diagonal of S
        S_indices[S_ptr] = si
        S_data[S_ptr] = dd
        S_ptr += 1

        # Store off-diagonal of S
        for idx, (col, val, _) in enumerate(s_entries):
            S_indices[S_ptr + idx] = col - nB
            S_data[S_ptr + idx] = val
        S_ptr += final_lenu

        S_indptr[si + 1] = S_ptr

        # Reset working arrays
        for j in range(lenl):
            col = iL[j]
            iw[col] = -1
            w[col] = np.zeros(1, dtype=dtype)[0]
        for j in range(lenu):
            col = iU[j]
            iw[col] = -1
            w[col] = np.zeros(1, dtype=dtype)[0]

    # Set U_indptr for S part rows (no U entries for rows >= nB)
    if nB < n:
        U_indptr[nB + 1 :] = U_ptr

    # Trim arrays
    L_indices = L_indices[:L_ptr]
    L_data = L_data[:L_ptr]
    U_indices = U_indices[:U_ptr]
    U_data = U_data[:U_ptr]
    S_indices = S_indices[:S_ptr]
    S_data = S_data[:S_ptr]

    # Create sparse matrices
    L = csr_matrix((L_data, L_indices, L_indptr), shape=(n, n), dtype=dtype)
    U = csr_matrix((U_data, U_indices, U_indptr), shape=(n, n), dtype=dtype)

    # Create E, F, S if partial factorization
    if nB < n:
        S = csr_matrix((S_data, S_indices, S_indptr), shape=(nS, nS), dtype=dtype)

        # E is the lower-left part of L (rows nB:n, cols 0:nB)
        E = L[nB:, :nB].tocsr()

        # F is the upper-right part of U (rows 0:nB, cols nB:n)
        F = U[:nB, nB:].tocsr()
    else:
        E = None
        F = None
        S = None

    return ILUResult(L, D, U, E=E, F=F, S=S, n=n, nB=nB)
