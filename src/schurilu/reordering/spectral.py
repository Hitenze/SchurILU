"""
Spectral graph partitioning for multilevel domain decomposition.

This module provides Fiedler vector-based spectral partitioning for
creating multilevel orderings suitable for GeMSLR preconditioners.
"""

from __future__ import annotations

import warnings

from typing import List, Tuple, Optional, Union, Any
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, diags, issparse, spmatrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.sparse.csgraph import connected_components as _cc_labels
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigsh

from schurilu.preconditioners._params import check_int
from schurilu.utils._helpers import ensure_csr


def _square_csr(A):
    A = ensure_csr(A, finite=True)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    return A


def unweighted_laplacian(
    A: Union[spmatrix, npt.ArrayLike]
) -> Tuple[csr_matrix, csr_matrix, csr_matrix]:
    """
    Create unweighted graph Laplacian from sparse matrix.

    Constructs L = D - W where W is the unweighted adjacency matrix
    derived from |A| + |A^T| with diagonal removed.

    Parameters
    ----------
    A : sparse matrix
        Input matrix (pattern used to define graph).

    Returns
    -------
    L : csr_matrix
        Graph Laplacian matrix.
    W : csr_matrix
        Unweighted adjacency matrix (symmetric, no self-loops).
    D : csr_matrix
        Degree matrix (diagonal).
    """
    # Build the symmetric pattern directly. This avoids cancellations,
    # overflow and complex arithmetic, even for oppositely signed edges.
    pattern = _square_csr(A) != 0
    sym = pattern.maximum(pattern.T).tocoo()
    off = sym.row != sym.col
    W = csr_matrix((np.ones(np.count_nonzero(off)), (sym.row[off], sym.col[off])),
                   shape=sym.shape)

    # Degree matrix
    degrees = np.array(W.sum(axis=1)).flatten()
    D = diags(degrees, 0, format="csr")

    # Laplacian
    L = D - W

    return L, W, D


def connected_components(A: Union[spmatrix, npt.ArrayLike]) -> List[List[int]]:
    """
    Find connected components in the graph defined by matrix A.

    Parameters
    ----------
    A : sparse matrix
        Input matrix (pattern defines graph connectivity).

    Returns
    -------
    components : list of lists
        Each element is a list of node indices in that component.
    """
    pattern = _square_csr(A) != 0
    n = pattern.shape[0]
    A_csr = pattern.maximum(pattern.T).tocsr()
    A_csr.sort_indices()
    if n == 0:
        return []

    # Components in the order of their smallest node, each listed in the
    # breadth-first order of the former pure-Python loop (FIFO from the
    # smallest node, neighbours in column order). scipy does both in C.
    ncomp, labels = _cc_labels(A_csr, directed=False)
    sizes = np.bincount(labels, minlength=ncomp)
    starts = np.full(ncomp, n, dtype=np.int64)
    np.minimum.at(starts, labels, np.arange(n))
    order = np.argsort(starts, kind="stable")
    components = []
    for c in order:
        start = int(starts[c])
        if sizes[c] == 1:
            components.append([start])
        else:
            nodes = breadth_first_order(A_csr, start, directed=False,
                                        return_predecessors=False)
            components.append(nodes.tolist())
    return components


# Restarts allowed to plain Lanczos before switching to shift-invert. About
# 18 matrix-vector products each, so at most about 540 in all.
_PLAIN_LANCZOS_RESTARTS = 30


def _fiedler_vector(L: spmatrix, n: int) -> npt.NDArray[Any]:
    """
    Compute Fiedler vector (eigenvector of 2nd smallest eigenvalue).

    Parameters
    ----------
    L : sparse matrix
        Graph Laplacian.
    n : int
        Size of matrix.

    Returns
    -------
    v : ndarray
        Fiedler vector.
    """
    if n <= 1:
        return np.ones(n)

    if n <= 32:
        # Small matrix: use dense eigenvalue solver
        L_dense = L.toarray() if issparse(L) else L
        eigenvalues, eigenvectors = np.linalg.eigh(L_dense)
        # Second smallest eigenvalue (first is ~0 for connected graph)
        idx = np.argsort(eigenvalues)[1]
        v = eigenvectors[:, idx]
    else:
        # Large matrix: sparse Lanczos. A fixed start vector (re-seeded,
        # uniform in [0, 1), as parGeMSLR draws its start vectors) keeps the
        # result reproducible.
        v0 = np.random.default_rng(0).random(n)
        k = min(2, n - 1)
        ncv = min(max(2 * k + 1, 20), n)
        try:
            # First the former call, plain Lanczos for the smallest
            # eigenvalues, but with a capped number of restarts. It is quick
            # on graphs with a large spectral gap, and when it converges the
            # vector (and so the partition) is exactly what it was before.
            eigenvalues, eigenvectors = eigsh(L, k=k, which="SM", ncv=ncv, v0=v0,
                                              maxiter=_PLAIN_LANCZOS_RESTARTS)
        except ArpackNoConvergence:
            # On meshes the gap is tiny and plain Lanczos stalled (on a
            # 128x128 grid it ran into ARPACK's limit of 10n restarts and fell
            # back to a random split). Shift-invert about a small negative
            # shift makes 0 and the Fiedler value the largest eigenvalues of
            # (L - sigma I)^{-1}; it converges in a few steps for the price
            # of one sparse LU of L.
            Lf = csr_matrix(L, dtype=np.float64)
            sigma = -1e-6 * (float(abs(Lf.diagonal()).max()) or 1.0)
            try:
                eigenvalues, eigenvectors = eigsh(Lf, k=k, sigma=sigma, which="LM",
                                                  ncv=ncv, v0=v0)
            except (ArpackNoConvergence, ArpackError, RuntimeError) as exc:
                # RuntimeError covers a failed sparse factorization. Fall
                # back to the (seeded) start vector, so the split stays
                # reproducible, and say so instead of hiding the failure.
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
        # Get eigenvector for 2nd smallest
        idx = np.argsort(eigenvalues)
        v = eigenvectors[:, idx[1]] if len(idx) >= 2 else eigenvectors[:, idx[0]]

    return v


def _spectral_bisection(
    W: spmatrix, nodes: Optional[npt.ArrayLike] = None, parts: int = 2
) -> Tuple[List[int], List[int]]:
    """
    Perform spectral bisection on a graph.

    Parameters
    ----------
    W : sparse matrix
        Adjacency matrix.
    nodes : array-like, optional
        Node indices (if working on subgraph).
    parts : int
        Allocate the left subtree enough vertices for ``parts // 2`` leaves.

    Returns
    -------
    part0, part1 : lists
        Node indices in each partition.
    """
    if nodes is None:
        nodes = np.arange(W.shape[0])

    nodes_arr = np.asarray(nodes)
    n = len(nodes_arr)
    if n <= 1:
        return list(nodes_arr), []

    # Extract subgraph
    W_sub = W[nodes_arr, :][:, nodes_arr]

    # Build Laplacian for subgraph
    L_sub, _, _ = unweighted_laplacian(W_sub)

    # Handle disconnected components
    comps = connected_components(W_sub)

    part0_local = []
    part1_local = []

    # Divide in proportion to the number of final parts on each side.
    # Round cumulative counts so disconnected components, including
    # isolated vertices, do not accumulate rounding errors.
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

        # A stable rank split preserves the traversal order at tied
        # Fiedler entries and gives an exact number of vertices per side.
        upper = np.zeros(len(comp), dtype=bool)
        upper[np.argsort(-v, kind="stable")[:count]] = True
        part0_local.extend(comp_arr[upper].tolist())
        part1_local.extend(comp_arr[~upper].tolist())

    # Map back to original node indices
    part0 = nodes_arr[np.asarray(part0_local, dtype=np.int64)].tolist()
    part1 = nodes_arr[np.asarray(part1_local, dtype=np.int64)].tolist()

    return part0, part1


def spectral_kway(A: Union[spmatrix, npt.ArrayLike], k: int) -> npt.NDArray[np.int32]:
    """
    Partition graph into k parts using recursive spectral bisection.

    Parameters
    ----------
    A : sparse matrix
        Input matrix (pattern defines graph).
    k : int
        Number of parts (any positive integer).

    Returns
    -------
    partition : ndarray
        Array of length n with partition labels (0 to k-1).
    """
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
    """
    Create multilevel domain decomposition ordering.

    At each level:
    1. Partition the remaining nodes into k parts
    2. Identify interior nodes (no edges to other partitions)
    3. Identify separator nodes (have edges to other partitions)
    4. Interior nodes go to current level, separator forms next level

    Parameters
    ----------
    A : sparse matrix
        Input matrix.
    nlev : int, optional
        Target number of levels. Default is 2.
    k : int, optional
        Number of partitions per level (any integer >= 2). Default is 4.
    minsep : int, optional
        Minimum separator size to continue partitioning. Default is 16.

    Returns
    -------
    p : ndarray
        Permutation array.
    lev_ptr : ndarray
        Level pointers. lev_ptr[i] is start of level i, lev_ptr[nlev] = n.
    nlev : int
        Actual number of levels (may be less than requested).
    """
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

        # Both endpoints of a cut edge belong to the separator, including
        # when the original matrix stores just one direction of the edge.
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
