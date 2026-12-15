"""
ddPQ ordering: nonsymmetric row and column permutations that put a
diagonally dominant block first (Saad, "Multilevel ILU with reorderings
for diagonal dominance", SISC 2005; the PQ routine of the ARMS codes).
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import issparse, csr_matrix, spmatrix

from schurilu import backend as _backend


def ddpq(
    A: Union[spmatrix, npt.ArrayLike], tol: float = 0.1, *, scan: str = "matlab",
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """
    ddPQ ordering.

    Rows are ranked by ``max_j |a_ij| / ||A[i, :]||_1`` divided by the
    row's number of nonzeros; rows whose ratio is below ``tol`` times the
    largest ratio are not candidates. Each candidate row, best first, offers
    its largest entry as a pivot; the pivot is accepted when that entry still
    dominates the entries in columns already chosen, and the row's other
    columns are then kept out of the B block when they are too large
    relative to what is left. Follows PQ.m of Saad's MATLAB ARMS code.

    Parameters
    ----------
    A : sparse matrix
        Square matrix.
    tol : float, optional
        Candidate threshold, 0 <= tol <= 1 (default 0.1).

    scan : {"matlab", "c"}, optional
        Visit columns in sorted order ("matlab", the default), or swap
        the first maximum into the first position before screening ("c").
        Both modes return new-to-old permutations.

    Returns
    -------
    p, q : ndarray of int64
        Row and column orderings (new to old): ``A[p][:, q]`` has the
        selected pivots on the diagonal of its leading block.
    nB : int
        Size of the leading block.
    """
    A = csr_matrix(A) if not issparse(A) else A.tocsr()
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {A.shape}")
    A = A.copy()
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    if A.dtype.kind in "fc" and not np.isfinite(A.data).all():
        raise ValueError("Matrix A contains NaN or Inf entries")
    if not isinstance(scan, str) or scan not in ("matlab", "c"):
        raise ValueError("scan must be 'matlab' or 'c'")
    if not np.isfinite(tol) or not 0 <= tol <= 1:
        raise ValueError("tol must be finite and in [0, 1]")
    indptr = A.indptr.astype(np.int64)
    indices = A.indices.astype(np.int64)
    if np.iscomplexobj(A.data):
        # hypot, as MATLAB/Octave's abs (NumPy's complex abs can differ in the last bit)
        mag = np.hypot(A.data.real, A.data.imag).astype(np.float64)
    else:
        mag = np.abs(A.data.astype(np.float64, copy=False))

    if _backend._resolve(backend) == "cpp":
        P, Q, nB = _backend._core.ddpq(indptr, indices, mag, n, float(tol), scan == "c")
    else:
        P, Q, nB = _ddpq_python(indptr, indices, mag, n, float(tol), scan == "c")
    p = np.empty(n, dtype=np.int64)
    q = np.empty(n, dtype=np.int64)
    p[P] = np.arange(n)
    q[Q] = np.arange(n)
    return p, q, int(nB)


def _ddpq_python(indptr, indices, mag, n, tol, scan_c=False):
    # Candidate rows and their best entries.
    weight = np.zeros(n)
    jbest = np.full(n, -1, dtype=np.int64)
    wmax = 0.0
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        if s == e:
            continue
        tmax = 0.0
        jmax = -1
        rsum = 0.0
        for k in range(s, e):
            t = mag[k]
            rsum += t
            if t > tmax:
                tmax = t
                jmax = indices[k]
        t = tmax / rsum
        weight[i] = t
        jbest[i] = jmax
        if t > wmax:
            wmax = t
    cand = [i for i in range(n) if jbest[i] >= 0 and weight[i] >= wmax * tol]
    score = np.array([weight[i] / (indptr[i + 1] - indptr[i]) for i in cand], dtype=np.float64)
    order = np.argsort(-score, kind="stable")

    # -1: free, -2: kept out of B, >= 0: position in B.
    P = np.full(n, -1, dtype=np.int64)
    Q = np.full(n, -1, dtype=np.int64)
    nB = 0
    for c in order:
        ii = cand[c]
        jj = jbest[ii]
        if Q[jj] != -1:
            continue
        s, e = indptr[ii], indptr[ii + 1]
        rn = 0.0
        pivot_pos = s
        for k in range(s, e):
            if mag[k] > rn:
                rn = mag[k]
                pivot_pos = k
        rnz = e - s - 1
        for pos in range(s, e):
            k = pos
            if scan_c:
                if pos == s:
                    k = pivot_pos
                elif pos == pivot_pos:
                    k = s
            col = indices[k]
            if Q[col] >= 0:
                rn -= mag[k]
                rnz -= 1
            elif Q[col] == -2:
                rnz -= 1
        if rn < 0.0:
            continue
        P[ii] = nB
        Q[jj] = nB
        nB += 1
        for pos in range(s, e):
            k = pos
            if scan_c:
                if pos == s:
                    k = pivot_pos
                elif pos == pivot_pos:
                    k = s
            col = indices[k]
            if Q[col] == -1:
                if rnz * mag[k] > rn:
                    Q[col] = -2
                else:
                    rn -= mag[k]
                rnz -= 1

    m = nB
    for i in range(n):
        if P[i] < 0:
            P[i] = m
            m += 1
    m = nB
    for j in range(n):
        if Q[j] < 0:
            Q[j] = m
            m += 1
    return P, Q, nB
