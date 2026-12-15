"""
Crout ILU (ILUC) with threshold dropping.

Li, Saad and Chow, "Crout versions of ILU for general sparse matrices",
SIAM J. Sci. Comput. 25 (2003).
"""

from __future__ import annotations

from operator import index
from typing import Optional, Union

import numpy as np
import numpy.typing as npt
from scipy.linalg import norm
from scipy.sparse import csr_matrix, spmatrix

from schurilu import backend as _backend
from schurilu.preconditioners._base import (
    ILUResult,
    _inverse_pivot,
    _pivot_floor,
    _result_from_arrays,
)
from schurilu.preconditioners.ilut import _keep_entries
from schurilu.utils._helpers import ensure_csr, get_dtype


def iluc(
    A: Union[spmatrix, npt.ArrayLike],
    droptol: float = 1e-2,
    lfil: Optional[int] = None,
    drop: str = "matlab",
    dtype: Optional[npt.DTypeLike] = None,
) -> ILUResult:
    """
    Compute the Crout ILU factorization (ILUC).

    Step k computes row k of U and column k of L. An off-diagonal entry of
    row k of U is dropped when ``|u_kj| < droptol * ||A[k, :]||``, and an
    entry of column k of L when ``|u_kk * l_ik| < droptol * ||A[:, k]||``.
    These are the rules of Octave's ``ilu(A, struct('type', 'crout'))``.

    Parameters
    ----------
    A : sparse matrix
        Square input matrix.
    droptol : float, optional
        Drop tolerance (default 1e-2).
    lfil : int, optional
        Keep at most ``lfil`` largest entries in each row of U and each
        column of L. Default None: no limit.
    drop : {"matlab", "itsol"}, optional
        "itsol" uses ITSOL 2's ilutc rule instead: drop ``|u_kj| <= 0.9 * droptol * |u_kk|``
        and ``|l_ik| <= 0.9 * droptol``.
    dtype : numpy dtype, optional
        Data type for computation. Default is A's dtype.

    Returns
    -------
    result : ILUResult
        L, D and U factors (full factorization, nB = n).
    """
    A = ensure_csr(A, finite=True)
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be square")
    if droptol < 0:
        raise ValueError("droptol must be non-negative")
    limit = n if lfil is None else index(lfil)
    if limit < 0:
        raise ValueError("lfil must be non-negative")
    if drop not in ("matlab", "itsol"):
        raise ValueError("drop must be 'matlab' or 'itsol'")
    itsol = drop == "itsol"

    dtype = get_dtype(A, dtype)
    if A.dtype != dtype:
        A = A.astype(dtype)

    if _backend._use_compiled(dtype):
        indptr, indices, data = _backend._csr_args(A)
        arrays = _backend._core.iluc(
            indptr, indices, data, n, float(droptol), int(limit), itsol)
        return _result_from_arrays(arrays, n, n, dtype)

    Ap, Aj, Aa = A.indptr, A.indices, A.data
    C = A.tocsc()
    C.sort_indices()
    Cp, Ci, Ca = C.indptr, C.indices, C.data

    # U by rows (columns > i) and L by columns (rows > i), both sorted.
    U_cols = [None] * n
    U_vals = [None] * n
    L_rows = [None] * n
    L_vals = [None] * n
    U_next = np.zeros(n, dtype=np.int64)
    L_next = np.zeros(n, dtype=np.int64)
    # Rows i whose next U entry is in column k, and columns i whose next
    # L entry is in row k.
    U_wait = [[] for _ in range(n)]
    L_wait = [[] for _ in range(n)]
    D = np.zeros(n, dtype=dtype)

    wu = np.zeros(n, dtype=dtype)
    wl = np.zeros(n, dtype=dtype)
    mu = np.zeros(n, dtype=bool)
    ml = np.zeros(n, dtype=bool)

    for k in range(n):
        rs, re = Ap[k], Ap[k + 1]
        cs, ce = Cp[k], Cp[k + 1]
        row_norm = norm(Aa[rs:re]) if re > rs else 0.0
        col_norm = norm(Ca[cs:ce]) if ce > cs else 0.0

        # z = A[k, k:], w = A[k+1:, k]
        dd = dtype.type(0)
        upat = []
        for p in range(rs, re):
            j = Aj[p]
            if j == k:
                dd = Aa[p]
            elif j > k:
                wu[j] = Aa[p]
                mu[j] = True
                upat.append(j)
        lpat = []
        for p in range(cs, ce):
            r = Ci[p]
            if r > k:
                wl[r] = Ca[p]
                ml[r] = True
                lpat.append(r)

        # z -= L[k, i] * U[i, k:] for i < k, in increasing i
        lrow = sorted(L_wait[k])
        for i in lrow:
            lki = L_vals[i][L_next[i]]
            cols, vals = U_cols[i], U_vals[i]
            for q in range(U_next[i], len(cols)):
                j = cols[q]
                if j == k:
                    dd -= vals[q] * lki
                elif mu[j]:
                    wu[j] -= vals[q] * lki
                else:
                    wu[j] = -(vals[q] * lki)
                    mu[j] = True
                    upat.append(j)

        # w -= L[k+1:, i] * U[i, k] for i < k, in increasing i
        ucol = sorted(U_wait[k])
        for i in ucol:
            uik = U_vals[i][U_next[i]]
            rows, vals = L_rows[i], L_vals[i]
            q = L_next[i]
            if q < len(rows) and rows[q] == k:
                q += 1
            for q in range(q, len(rows)):
                r = rows[q]
                if ml[r]:
                    wl[r] -= vals[q] * uik
                else:
                    wl[r] = -(vals[q] * uik)
                    ml[r] = True
                    lpat.append(r)

        if itsol:
            floor = _pivot_floor(Aa[rs:re])
            tol = 0.9 * (max(abs(dd), floor) * droptol)
            u_entries = _keep_entries(upat, wu, tol, limit, strict=True)
            l_entries = _keep_entries(lpat, wl, tol, limit, strict=True)
        else:
            u_entries = _keep_entries(upat, wu, droptol * row_norm, limit)
            l_entries = _keep_entries(lpat, wl, droptol * col_norm, limit)
        D[k] = _inverse_pivot(dd, Aa[rs:re], floor_only=True)[0]
        dk = D[k]

        U_cols[k] = np.array([c for c, _, _ in u_entries], dtype=np.int64)
        U_vals[k] = np.array([v for _, v, _ in u_entries], dtype=dtype)
        L_rows[k] = np.array([r for r, _, _ in l_entries], dtype=np.int64)
        L_vals[k] = np.array([v * dk for _, v, _ in l_entries], dtype=dtype)

        for j in upat:
            mu[j] = False
        for r in lpat:
            ml[r] = False

        # Move the pointers past column/row k.
        for i in lrow:
            L_next[i] += 1
            if L_next[i] < len(L_rows[i]):
                L_wait[L_rows[i][L_next[i]]].append(i)
        for i in ucol:
            U_next[i] += 1
            if U_next[i] < len(U_cols[i]):
                U_wait[U_cols[i][U_next[i]]].append(i)
        if len(L_rows[k]):
            L_wait[L_rows[k][0]].append(k)
        if len(U_cols[k]):
            U_wait[U_cols[k][0]].append(k)

    U = _rows_to_csr(U_cols, U_vals, n, dtype)
    L = _rows_to_csr(L_rows, L_vals, n, dtype).T.tocsr()
    L.sort_indices()
    return ILUResult(L, D, U, n=n, nB=n)


def _rows_to_csr(cols, vals, n, dtype):
    lengths = np.array([len(c) for c in cols], dtype=np.int64)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    if indptr[-1]:
        indices = np.concatenate(cols).astype(np.int64)
        data = np.concatenate(vals).astype(dtype)
    else:
        indices = np.zeros(0, dtype=np.int64)
        data = np.zeros(0, dtype=dtype)
    return csr_matrix((data, indices, indptr), shape=(n, n), dtype=dtype)
