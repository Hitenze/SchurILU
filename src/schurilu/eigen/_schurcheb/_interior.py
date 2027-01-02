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
``j``-th eigenvalue of ``(A, M)``. The ``nev`` smallest interior modes are
therefore enough for the ``nev`` smallest eigenpairs. This is the exact
part of the space used in component mode synthesis.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .._near import near

_DENSE = 600


def _negative_pivots(C: sp.spmatrix) -> Optional[np.ndarray]:
    """The rows with a negative pivot, as many as C has negative eigenvalues by Sylvester's law.

    ``None`` means that the unpivoted factorization failed or was inaccurate.
    """
    n = C.shape[0]
    C = C.astype(float)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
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
    return np.flatnonzero(pivots[lu.perm_c] < 0)


def negative_eigenvalues(C: sp.spmatrix) -> Optional[int]:
    rows = _negative_pivots(C)
    return None if rows is None else len(rows)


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
    return w[keep], X[:, keep], True


def _sparse_pairs(B, M, top: float, limit: int, width: float):
    """Shift-invert at a point below the spectrum, where the nearest eigenvalues are the lowest.

    Returns the values, the vectors and whether all have converged.
    """
    n = B.shape[0]
    scale = max(abs(top), width)
    count, top = _count(B, M, top, scale)
    if count == 0:
        return np.zeros(0), np.zeros((n, 0)), True
    wanted = min(limit, n if count is None else count)
    if 2 * wanted > n:
        return _dense_pairs(B, M, top, limit)
    step, low = max(width, abs(top) * 1e-3), top
    for _ in range(80):
        low -= step
        step *= 2
        below, low = _count(B, M, low, 0.)
        if below == 0:
            break
    identity = (M != sp.identity(M.shape[0], format="csr")).nnz == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        found = near(B, wanted, low, M=None if identity else M)
        if not found.info["converged"]:
            # The shift can be too far from the spectrum.
            high = top
            for _ in range(20):
                middle = .5 * low + .5 * high
                below = negative_eigenvalues(B - middle * M)
                if below is None:
                    break
                low, high = (low, middle) if below else (middle, high)
            found = near(B, wanted, low, M=None if identity else M)
    assert found.eigenvectors is not None
    order = np.argsort(found.eigenvalues)
    order = order[found.eigenvalues[order] <= top]
    return found.eigenvalues[order], found.eigenvectors[:, order], found.info["converged"]


def interior_modes(B, MB, top: float, width: float,
                   limit: int) -> Tuple[np.ndarray, sp.csc_matrix, bool]:
    """The ``limit`` lowest eigenpairs of ``(B, MB)`` with eigenvalue at most ``top``.

    The last result is false if some have not converged. Connected parts of more than 600 rows
    need sparse factorizations.
    """
    n = B.shape[0]
    B, MB = B.tocsr(), MB.tocsr()
    none = np.zeros(0), sp.csc_matrix((n, 0)), True
    if n == 0:
        return none
    graph = abs(B) + abs(MB)
    ncomp, comp = connected_components(graph, directed=False)
    size = np.bincount(comp, minlength=ncomp)
    negative = _negative_pivots(B - top * MB)
    if negative is not None and not len(negative):
        # Positive definite below top: the usual case for a good partition.
        return none
    low_parts = np.ones(ncomp, dtype=bool)
    if negative is not None:    # the factorization has no fill between the parts
        low_parts[:] = False
        low_parts[comp[negative]] = True
    complete = True
    values: List[np.ndarray] = []
    rows: List[np.ndarray] = []
    data: List[np.ndarray] = []
    # Isolated rows need no eigensolver.
    single = np.flatnonzero(size[comp] == 1)
    if single.size:
        m = MB.diagonal()[single]
        w = B.diagonal()[single] / m
        low = w <= top
        values.extend(w[low, None])
        rows.extend(single[low, None])
        data.extend((1. / np.sqrt(m[low]))[:, None])
    order = np.argsort(comp, kind="stable")
    ends = np.cumsum(size)
    for c in np.flatnonzero((size > 1) & low_parts):
        idx = order[ends[c] - size[c]:ends[c]]
        Bj, Mj = B[idx][:, idx], MB[idx][:, idx]
        w, X, found = (_dense_pairs(Bj, Mj, top, limit) if idx.size <= _DENSE
                       else _sparse_pairs(Bj, Mj, top, limit, width))
        complete &= found
        for j in range(len(w)):
            values.append(w[j:j + 1])
            rows.append(idx)
            data.append(X[:, j])
    if not values:
        return none[:2] + (complete,)
    w = np.concatenate(values)
    pick = np.argsort(w, kind="stable")[:limit]
    ptr = np.r_[0, np.cumsum([rows[j].size for j in pick])]
    X = sp.csc_matrix((np.concatenate([data[j] for j in pick]),
                       np.concatenate([rows[j] for j in pick]), ptr), shape=(n, pick.size))
    return w[pick], X, complete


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
