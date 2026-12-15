from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import spmatrix

from schurilu import backend as _backend
from schurilu.utils._helpers import ensure_csr


def ddpq(
    A: Union[spmatrix, npt.ArrayLike], tol: float = 0.1, *, scan: str = "matlab",
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """Return new-to-old row and column permutations and the leading block size."""
    A = ensure_csr(A, finite=True)
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {A.shape}")
    A = A.copy()
    A.eliminate_zeros()
    if not isinstance(scan, str) or scan not in ("matlab", "c"):
        raise ValueError("scan must be 'matlab' or 'c'")
    if not np.isfinite(tol) or not 0 <= tol <= 1:
        raise ValueError("tol must be finite and in [0, 1]")
    indptr = A.indptr.astype(np.int64)
    indices = A.indices.astype(np.int64)
    values = A.data.astype(np.result_type(A.dtype, np.float64), copy=False)
    bound = np.finfo(float).max / (2 * max(n, 1))
    large = (np.abs(values.real) > bound) | (np.abs(values.imag) > bound)
    if large.any():
        values = values.copy()
        for i in np.unique(np.searchsorted(indptr, np.flatnonzero(large), side="right") - 1):
            values[indptr[i]:indptr[i+1]] *= np.finfo(float).tiny
    mag = np.hypot(values.real, values.imag) if np.iscomplexobj(values) else np.abs(values)
    mag = np.asarray(mag, dtype=np.float64)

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
