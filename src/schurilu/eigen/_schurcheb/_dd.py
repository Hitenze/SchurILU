# SPDX-License-Identifier: LGPL-2.1-only
"""Domain decomposition into interior (block diagonal) and interface unknowns.

The graph of ``|A| + |M|`` is split into ``ndom`` parts.  A vertex is an
interface vertex when it has a neighbour in another part; all the others are
interior vertices of their part.  Unknowns are ordered part by part (interior
vertices only) and the interface vertices come last, so that

    P A P^T = [[B, F], [F^T, C]]

with ``B`` block diagonal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp


@dataclass
class DomainDecomposition:
    perm: np.ndarray        # new index -> old index
    dom_ptr: np.ndarray     # interior block j is rows dom_ptr[j]:dom_ptr[j+1]
    n_interior: int

    @property
    def ndom(self) -> int:
        return len(self.dom_ptr) - 1

    @property
    def n_interface(self) -> int:
        return len(self.perm) - self.n_interior


def _pattern(A: sp.csr_matrix, M: Optional[sp.csr_matrix]) -> sp.csr_matrix:
    G = abs(A)
    if M is not None:
        G = G + abs(M)
    G = (G + G.T).tocsr()
    G.setdiag(0)
    G.eliminate_zeros()
    return G


def _labels(G: sp.csr_matrix, ndom: int, method: str, seed: int) -> np.ndarray:
    from schurilu.reordering import kway_partition, spectral_kway
    from schurilu.reordering.kway import kway_available

    if method == "auto":
        method = "kway" if kway_available() else "spectral"
    if method == "kway":
        return np.asarray(kway_partition(G, ndom, method="kway", seed=seed), dtype=np.int64)
    return np.asarray(spectral_kway(G, ndom), dtype=np.int64)


def decompose(A: sp.csr_matrix, M: Optional[sp.csr_matrix], ndom: int,
              partition: Union[str, Tuple[Any, Any]] = "auto", seed: int = 0,
              outside: Optional[np.ndarray] = None) -> DomainDecomposition:
    """Split the unknowns of this process. ``outside`` marks those coupled to other processes."""
    if not isinstance(partition, str):
        return _user_partition(A, M, partition)
    labels, interface = split_graph(_pattern(A, M), ndom, partition, seed, outside)
    order = []
    dom_ptr = [0]
    for d in np.unique(labels):
        idx = np.flatnonzero((labels == d) & ~interface)
        if idx.size == 0:
            continue
        order.append(idx)
        dom_ptr.append(dom_ptr[-1] + idx.size)
    n_int = dom_ptr[-1]
    order.append(np.flatnonzero(interface))
    perm = np.concatenate(order).astype(np.int64)
    return DomainDecomposition(perm, np.asarray(dom_ptr, dtype=np.int64), n_int)


def split_graph(G: sp.csr_matrix, ndom: int, partition: str, seed: int,
                outside: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Part of every vertex and a mask of the interface, which holds those in ``outside``.

    Small or dense graphs can lose all their interior vertices to the
    interface. Use fewer parts then.
    """
    n = G.shape[0]
    coo = G.tocoo()
    ndom = max(1, min(ndom, n))
    while True:
        labels = np.zeros(n, dtype=np.int64) if ndom == 1 else _labels(G, ndom, partition, seed)
        interface = np.zeros(n, dtype=bool)
        interface[coo.row[labels[coo.row] != labels[coo.col]]] = True
        if outside is not None:
            interface |= outside
        if n > 1 and not interface.any():
            interface[anchor(labels)] = True
        if not interface.all() or ndom <= 1:
            return labels, interface
        ndom //= 2


def anchor(labels: np.ndarray) -> int:
    """An unknown to use as the interface when no edge is cut.

    The parts are unions of connected components, or there is one part. The
    interior modes supply everything that this unknown does not reach.
    """
    _, part, size = np.unique(labels, return_inverse=True, return_counts=True)
    return int(np.flatnonzero(part.ravel() == np.argmax(size))[-1])


def _user_partition(A, M, partition) -> DomainDecomposition:
    try:
        perm, dom_ptr = partition
    except (TypeError, ValueError):
        raise ValueError("partition must be a string or a pair (perm, dom_ptr)") from None
    n = A.shape[0]
    given = np.asarray(perm), np.asarray(dom_ptr)
    perm, dom_ptr = (x.astype(np.int64) for x in given)
    if not (np.array_equal(perm, given[0]) and np.array_equal(dom_ptr, given[1])):
        raise ValueError("perm and dom_ptr must hold integers")
    if perm.shape != (n,) or not np.array_equal(np.sort(perm), np.arange(n)):
        raise ValueError("perm must be a permutation of range(n)")
    if dom_ptr.ndim != 1 or dom_ptr.size < 2 or dom_ptr[0] != 0 or np.any(np.diff(dom_ptr) <= 0):
        raise ValueError("dom_ptr must start at 0 and be strictly increasing")
    n_int = int(dom_ptr[-1])
    if not 0 < n_int < n:
        raise ValueError("dom_ptr[-1] must be the number of interior unknowns, 0 < n_int < n")
    G = _pattern(A, M)[perm][:, perm][:n_int, :n_int].tocoo()
    dom = np.repeat(np.arange(dom_ptr.size - 1), np.diff(dom_ptr))
    if np.any(dom[G.row] != dom[G.col]):
        raise ValueError("the interior block of the given partition is not block diagonal")
    return DomainDecomposition(perm, dom_ptr, n_int)
