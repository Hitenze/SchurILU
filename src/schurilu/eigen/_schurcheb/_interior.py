# SPDX-License-Identifier: LGPL-2.1-only
"""Low interior modes that the Schur complement cannot represent.

SchurCheb extends interface vectors by ``-(B - sigma MB)^{-1} (F - sigma MF) z``.
Two kinds of eigenvectors are out of its reach or badly approximated:

* a vector that vanishes on the interface, for example on a part of the graph
  that is not connected to it. No interface vector extends to it.
* a vector close to an eigenvector of the interior pencil ``(B, MB)`` whose
  eigenvalue lies in or near ``[a, b]``. ``S(sigma)`` has a pole there and
  interpolation in ``sigma`` converges slowly.

Adding the interior eigenvectors below ``b`` to the search space covers both.
By eigenvalue interlacing, the ``j``-th interior eigenvalue is at least the
``j``-th eigenvalue of ``(A, M)``. The ``neig`` smallest interior modes are
therefore enough for the ``neig`` smallest eigenpairs. This is the exact
part of the space used in component mode synthesis.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

_DENSE = 600


def negative_eigenvalues(C: sp.spmatrix) -> Optional[int]:
    """Number of negative eigenvalues of a symmetric matrix by Sylvester's law.

    ``None`` means that the unpivoted factorization failed or was inaccurate.
    """
    n = C.shape[0]
    if n == 0:
        return 0
    try:
        lu = splu(C.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options=dict(SymmetricMode=True))
    except RuntimeError:          # exactly zero pivot
        return None
    if not np.array_equal(lu.perm_r, lu.perm_c):
        return None
    pivots = lu.U.diagonal()
    x = np.random.default_rng(0).standard_normal(n)
    y = lu.solve(x)
    residual = np.linalg.norm(C @ y - x)
    # Growth in an indefinite elimination without pivoting shows up here.
    if not residual <= 1e-8 * (abs(C).sum(axis=0).max() * np.linalg.norm(y)):
        return None
    return int(np.count_nonzero(pivots < 0))


def _count(B, M, top: float, scale: float) -> Tuple[Optional[int], float]:
    """Eigenvalues below ``top``, moving it up a little off a zero pivot."""
    for step in (0., 1e-13, 1e-12, 1e-11, 1e-10):
        point = top + step * scale
        found = negative_eigenvalues(B - point * M)
        if found is not None:
            return found, point
    return None, top


def _dense_pairs(B, M, top: float, limit: int):
    Md = M.toarray()
    w, X = sla.eigh(B.toarray(), None if np.array_equal(Md, np.eye(len(Md))) else Md)
    keep = np.flatnonzero(w <= top)[:limit]
    return w[keep], X[:, keep]


def _sparse_pairs(B, M, top: float, limit: int, width: float):
    from schurilu.eigen._evsl.solver import evsl

    scale = max(abs(top), width)
    count, top = _count(B, M, top, scale)
    if count == 0:
        return np.zeros(0), np.zeros((B.shape[0], 0))
    # Bracket the low end, then shrink the range if it holds many more modes
    # than the search space can use.
    step, low = max(width, abs(top) * 1e-3), top
    for _ in range(80):
        low -= step
        step *= 2
        below, low = _count(B, M, low, 0.)
        if below == 0:
            break
    if count is not None:
        left, right, best = low, top, count
        for _ in range(40):
            if best <= limit + max(limit // 2, 8):
                break
            mid = .5 * (left + right)
            found, mid = _count(B, M, mid, scale)
            if found is None or not left < mid < right:
                break
            if found < limit:
                left = mid
            else:
                right, best = mid, found
        top, count = right, best
    identity = (M != sp.identity(M.shape[0], format="csr")).nnz == 0
    best_pairs = None
    for method, slices in (("RLanN", 1), ("RLanN", 2), ("PSI", 1)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = evsl(B, None if identity else M, low, top, method, slices)
        if best_pairs is None or len(out) > len(best_pairs):
            best_pairs = out
        if count is None or len(out) >= count:
            break
    assert best_pairs is not None and best_pairs.eigenvectors is not None
    if count is not None and len(best_pairs) < count:
        warnings.warn(f"found {len(best_pairs)} of {count} interior eigenvalues below {top:g}; "
                      "SchurCheb may miss eigenvalues, try more subdomains",
                      RuntimeWarning, stacklevel=2)
    return best_pairs.eigenvalues[:limit], best_pairs.eigenvectors[:, :limit]


def interior_modes(B, MB, coupled: np.ndarray, top: float, width: float, limit: int,
                   factor_large: bool = True) -> Tuple[np.ndarray, sp.csc_matrix]:
    """The ``limit`` lowest eigenpairs of ``(B, MB)`` with eigenvalue at most ``top``.

    ``coupled`` marks the rows with an interface neighbour. Connected parts of
    more than 600 rows need sparse factorizations. ``factor_large=False``
    skips those with an interface neighbour, for callers that avoid the fill.
    """
    n = B.shape[0]
    B, MB = B.tocsr(), MB.tocsr()
    none = np.zeros(0), sp.csc_matrix((n, 0))
    if n == 0:
        return none
    graph = abs(B) + abs(MB)
    ncomp, comp = connected_components(graph, directed=False)
    attached = np.zeros(ncomp, dtype=bool)
    attached[comp[coupled]] = True
    size = np.bincount(comp, minlength=ncomp)
    active = np.ones(ncomp, dtype=bool) if factor_large else ~attached | (size <= _DENSE)
    rows_used = np.flatnonzero(active[comp])
    if negative_eigenvalues((B - top * MB)[rows_used][:, rows_used]) == 0:
        # Positive definite below top: the usual case for a good partition.
        return none
    values: List[np.ndarray] = []
    rows: List[np.ndarray] = []
    data: List[np.ndarray] = []
    # Isolated rows need no eigensolver.
    single = np.flatnonzero(active[comp] & (size[comp] == 1))
    if single.size:
        m = MB.diagonal()[single]
        w = B.diagonal()[single] / m
        low = w <= top
        values.extend(w[low, None])
        rows.extend(single[low, None])
        data.extend((1. / np.sqrt(m[low]))[:, None])
    order = np.argsort(comp, kind="stable")
    ends = np.cumsum(size)
    for c in np.flatnonzero(active & (size > 1)):
        idx = order[ends[c] - size[c]:ends[c]]
        Bj, Mj = B[idx][:, idx], MB[idx][:, idx]
        w, X = (_dense_pairs(Bj, Mj, top, limit) if idx.size <= _DENSE
                else _sparse_pairs(Bj, Mj, top, limit, width))
        for j in range(len(w)):
            values.append(w[j:j + 1])
            rows.append(idx)
            data.append(X[:, j])
    if not values:
        return none
    w = np.concatenate(values)
    pick = np.argsort(w, kind="stable")[:limit]
    ptr = np.r_[0, np.cumsum([rows[j].size for j in pick])]
    X = sp.csc_matrix((np.concatenate([data[j] for j in pick]),
                       np.concatenate([rows[j] for j in pick]), ptr), shape=(n, pick.size))
    return w[pick], X


def clear_of_poles(shifts: np.ndarray, poles: np.ndarray, width: float) -> np.ndarray:
    """Move Chebyshev nodes off the eigenvalues ``poles`` of the interior pencil.

    ``S(sigma)`` does not exist at a pole and loses digits next to it. The
    nodes only sample the interval, so a small move does no harm.
    """
    if not len(poles):
        return shifts
    room = 1e-3 * width / len(shifts)
    steps = np.array(sorted(range(-20, 21), key=lambda j: (abs(j), j))) * room
    moved = shifts.copy()
    for i, sigma in enumerate(shifts):
        trial = sigma + steps
        distance = np.min(np.abs(trial[:, None] - poles), axis=1)
        good = np.flatnonzero(distance >= room)
        moved[i] = trial[good[0] if good.size else np.argmax(distance)]
    return moved


def coupled_rows(*blocks: Any) -> np.ndarray:
    """Rows with a nonzero in any of the interior-interface blocks."""
    out: Any = False
    for F in blocks:
        out = out | (np.asarray(abs(F).sum(axis=1)).ravel() != 0)
    return out
