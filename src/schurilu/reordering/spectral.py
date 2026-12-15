from __future__ import annotations

import warnings
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, diags, issparse, spmatrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigsh

from schurilu._params import check_int
from schurilu.utils._helpers import ensure_csr


def _square_csr(A):
    A = ensure_csr(A, finite=True)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    return A


def unweighted_laplacian(
    A: Union[spmatrix, npt.ArrayLike]
) -> Tuple[csr_matrix, csr_matrix, csr_matrix]:
    """Return the graph Laplacian, adjacency matrix and degree matrix."""
    pattern = _square_csr(A) != 0
    sym = pattern.maximum(pattern.T).tocoo()
    off = sym.row != sym.col
    W = csr_matrix((np.ones(np.count_nonzero(off)), (sym.row[off], sym.col[off])),
                   shape=sym.shape)

    degrees = np.array(W.sum(axis=1)).flatten()
    D = diags(degrees, 0, format="csr")

    L = D - W

    return L, W, D


def connected_components(A: Union[spmatrix, npt.ArrayLike]) -> List[List[int]]:
    """Return components in breadth-first order, starting at the smallest unused vertex."""
    pattern = _square_csr(A) != 0
    n = pattern.shape[0]
    A_csr = pattern.maximum(pattern.T).tocsr()
    A_csr.sort_indices()
    if n == 0:
        return []

    seen = np.zeros(n, dtype=bool)
    components = []
    for start in range(n):
        if seen[start]:
            continue
        if start == 0:
            nodes = breadth_first_order(A_csr, start, directed=True, return_predecessors=False)
            if len(nodes) == n:
                return [nodes.tolist()]
            seen[nodes] = True
            components.append(nodes.tolist())
            continue
        seen[start] = True
        queue = [start]
        for i in queue:
            for j in A_csr.indices[A_csr.indptr[i]:A_csr.indptr[i + 1]]:
                if not seen[j]:
                    seen[j] = True
                    queue.append(int(j))
        components.append(queue)
    return components


_PLAIN_LANCZOS_RESTARTS = 30


def _fiedler_vector(L: spmatrix, n: int) -> npt.NDArray[Any]:
    if n <= 1:
        return np.ones(n)

    if n <= 32:
        L_dense = L.toarray() if issparse(L) else L
        eigenvalues, eigenvectors = np.linalg.eigh(L_dense)
        idx = np.argsort(eigenvalues)[1]
        v = eigenvectors[:, idx]
    else:
        v0 = np.random.default_rng(0).random(n)
        k = min(2, n - 1)
        ncv = min(max(2 * k + 1, 20), n)
        try:
            eigenvalues, eigenvectors = eigsh(L, k=k, which="SM", ncv=ncv, v0=v0,
                                              maxiter=_PLAIN_LANCZOS_RESTARTS)
        except ArpackNoConvergence:
            Lf = csr_matrix(L, dtype=np.float64)
            sigma = -1e-6 * (float(abs(Lf.diagonal()).max()) or 1.0)
            try:
                eigenvalues, eigenvectors = eigsh(Lf, k=k, sigma=sigma, which="LM",
                                                  ncv=ncv, v0=v0)
            except (ArpackNoConvergence, ArpackError, RuntimeError) as exc:
                warnings.warn(
                    f"Fiedler vector did not converge ({exc}); using a seeded "
                    "random split vector instead",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return v0 - v0.mean()
        except ArpackError as exc:
            warnings.warn(
                f"Fiedler vector did not converge ({exc}); using a seeded "
                "random split vector instead",
                RuntimeWarning,
                stacklevel=2,
            )
            return v0 - v0.mean()
        idx = np.argsort(eigenvalues)
        v = eigenvectors[:, idx[1]] if len(idx) >= 2 else eigenvectors[:, idx[0]]

    return v


def _upper_part(v, count):
    magnitude = np.abs(v)
    peak = magnitude.max()
    if v[np.argmax(magnitude >= peak / 2)] < 0:
        v = -v
    delta = v - np.partition(v, -count)[-count]
    tol = v.size * np.finfo(v.dtype).eps * peak
    upper = delta > tol
    ties = np.flatnonzero(np.abs(delta) <= tol)
    upper[ties[:count - np.count_nonzero(upper)]] = True
    return upper


def _spectral_bisection(
    W: spmatrix, nodes: Optional[npt.ArrayLike] = None, parts: int = 2
) -> Tuple[List[int], List[int]]:
    if nodes is None:
        nodes = np.arange(W.shape[0])

    nodes_arr = np.asarray(nodes)
    n = len(nodes_arr)
    if n <= 1:
        return list(nodes_arr), []

    W_sub = W[nodes_arr, :][:, nodes_arr]

    L_sub, _, _ = unweighted_laplacian(W_sub)

    comps = connected_components(W_sub)

    part0_local: List[int] = []
    part1_local = []

    left_parts = parts // 2
    seen = 0
    for comp in comps:
        seen += len(comp)
        count = (seen * left_parts + parts // 2) // parts - len(part0_local)
        if count == 0:
            part1_local.extend(comp)
            continue
        if count == len(comp):
            part0_local.extend(comp)
            continue

        comp_arr = np.asarray(comp)
        L_comp = L_sub[comp_arr, :][:, comp_arr]
        v = _fiedler_vector(L_comp, len(comp))

        upper = _upper_part(v, count)
        part0_local.extend(comp_arr[upper].tolist())
        part1_local.extend(comp_arr[~upper].tolist())

    part0 = nodes_arr[np.asarray(part0_local, dtype=np.int64)].tolist()
    part1 = nodes_arr[np.asarray(part1_local, dtype=np.int64)].tolist()

    return part0, part1


def spectral_kway(A: Union[spmatrix, npt.ArrayLike], k: int) -> npt.NDArray[np.int32]:
    """Partition the graph by recursive spectral bisection."""
    k = check_int(k, "k", minimum=1)
    A = _square_csr(A)
    n = A.shape[0]
    if k >= n:
        return np.arange(n, dtype=np.int32)
    if k == 1:
        return np.zeros(n, dtype=np.int32)

    _, W, _ = unweighted_laplacian(A)
    partition = np.empty(n, dtype=np.int32)

    def split(nodes, first, parts):
        if parts == 1:
            partition[nodes] = first
            return
        left, right = _spectral_bisection(W, nodes, parts)
        half = parts // 2
        split(left, first, half)
        split(right, first + half, parts - half)

    split(np.arange(n), 0, k)
    return partition


def multilevel_partition(
    A: Union[spmatrix, npt.ArrayLike],
    nlev: int = 2,
    k: int = 4,
    minsep: int = 16,
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
    """Return the permutation, level boundaries and number of levels."""
    nlev = check_int(nlev, "nlev", minimum=1)
    k = check_int(k, "k", minimum=2)
    minsep = max(check_int(minsep, "minsep"), k)
    A = _square_csr(A)
    n = A.shape[0]
    p = np.empty(n, dtype=np.int64)
    remaining = np.arange(n)
    lev_ptr = [0]

    while len(lev_ptr) < nlev and len(remaining) > minsep:
        B = A[remaining, :][:, remaining]
        partition = spectral_kway(B, k)

        rows, cols = B.nonzero()
        cut = partition[rows] != partition[cols]
        is_separator = np.zeros(len(remaining), dtype=bool)
        is_separator[rows[cut]] = True
        is_separator[cols[cut]] = True
        if is_separator.all() or not is_separator.any():
            break

        interior = remaining[~is_separator]
        end = lev_ptr[-1] + len(interior)
        p[lev_ptr[-1]:end] = interior
        lev_ptr.append(end)
        remaining = remaining[is_separator]

    p[lev_ptr[-1]:] = remaining
    lev_ptr.append(n)
    return p, np.array(lev_ptr, dtype=np.int64), len(lev_ptr) - 1
