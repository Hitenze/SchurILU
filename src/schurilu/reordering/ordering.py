"""
Fill-reducing orderings.

Each function returns a permutation ``perm`` (int64) with ``perm[k]`` the old
index of row ``k``, so the reordered matrix is ``A[perm][:, perm]`` (see
:func:`permute`). Orderings use the pattern of ``A + A^T``; values are ignored.

RCM uses a pseudo-peripheral start in C++ and SciPy's traversal in Python.
Both AMD and nested dissection have a Python reference implementation.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, issparse, spmatrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

from schurilu import backend as _backend
from schurilu._operators import permutation
from schurilu.reordering import _graph


def _square_csr(A: Union[spmatrix, npt.ArrayLike]) -> csr_matrix:
    A = csr_matrix(A) if not issparse(A) else A.tocsr()
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {A.shape}")
    return A


def rcm(A: Union[spmatrix, npt.ArrayLike], *, backend: Optional[str] = None) -> npt.NDArray[np.int64]:
    """Reverse Cuthill-McKee ordering of the pattern of ``A + A^T``."""
    A = _square_csr(A)
    if _backend._resolve(backend) == "cpp":
        p, j, _ = _backend._csr_args(A)
        return _backend._core.order_rcm(p, j, A.shape[0])
    if A.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    S = A.copy()
    S.data = np.ones_like(S.data, dtype=bool)
    S = (S + S.T).tocsr()
    return np.asarray(reverse_cuthill_mckee(S, symmetric_mode=True), dtype=np.int64)


def amd(
    A: Union[spmatrix, npt.ArrayLike], dense: float = 10.0, *, backend: Optional[str] = None,
) -> npt.NDArray[np.int64]:
    """
    Approximate minimum degree ordering of the pattern of ``A + A^T``.

    Parameters
    ----------
    A : sparse matrix or array_like
        Square matrix.
    dense : float
        Rows with more than ``max(16, dense * sqrt(n))`` off-diagonal entries
        are treated as dense and ordered last.
    """
    A = _square_csr(A)
    dense = float(dense)
    if not np.isfinite(dense):
        raise ValueError("dense must be finite")
    dense = min(max(dense, 0.), A.shape[0])
    if _backend._resolve(backend) == "python":
        return np.asarray(_graph.minimum_degree(_graph.graph(A), dense), dtype=np.int64)
    indptr, indices, _ = _backend._csr_args(A)
    return _backend._core.order_amd(indptr, indices, A.shape[0], dense)


def nested_dissection(
    A: Union[spmatrix, npt.ArrayLike], leaf_size: int = 256, *, backend: Optional[str] = None,
) -> npt.NDArray[np.int64]:
    """
    Nested dissection ordering of the pattern of ``A + A^T``.

    The graph is split recursively by level-structure vertex separators
    (George and Liu); pieces with at most ``leaf_size`` vertices are ordered
    with AMD. Separators are ordered after the two parts they split.
    """
    A = _square_csr(A)
    if int(leaf_size) < 1:
        raise ValueError("leaf_size must be positive")
    if _backend._resolve(backend) == "python":
        return np.asarray(_graph.dissect(_graph.graph(A), int(leaf_size)), dtype=np.int64)
    indptr, indices, _ = _backend._csr_args(A)
    return _backend._core.order_nd(indptr, indices, A.shape[0], int(leaf_size))


_METHODS = {
    "rcm": rcm,
    "amd": amd,
    "nd": nested_dissection,
    "nested_dissection": nested_dissection,
}


def reorder(A: Union[spmatrix, npt.ArrayLike], method: str = "amd", **kwargs: Any) -> npt.NDArray[np.int64]:
    """Ordering by name: ``"rcm"``, ``"amd"`` or ``"nd"``."""
    try:
        f = _METHODS[str(method).lower()]
    except KeyError:
        raise ValueError(f"unknown ordering {method!r}; use 'rcm', 'amd' or 'nd'") from None
    return f(A, **kwargs)


def _blocks(A, p, q, levels, backend=None):
    """Yield the reordered matrix followed by each level's B, F, E, C blocks."""
    if _backend._resolve(backend) == "cpp":
        ptr, col, _ = _backend._csr_args(A)
        blocks = _backend._core.reorder_blocks(ptr, col, p, q, levels)

        def unpack(i, width):
            rp, cj, data = blocks[i]
            return csr_matrix((A.data[data], cj, rp), shape=(len(rp) - 1, width))

        yield unpack(0, len(p))
        for i, (start, end) in enumerate(zip(levels, levels[1:-1])):
            k, n = end - start, len(p) - end
            j = 1 + 4 * i
            yield unpack(j, k), unpack(j + 1, n), unpack(j + 2, k), unpack(j + 3, n)
        return

    matrix = A[p][:, q].tocsr()
    yield matrix
    for start, end in zip(levels, levels[1:-1]):
        yield (matrix[start:end, start:end], matrix[start:end, end:],
               matrix[end:, start:end], matrix[end:, end:])


def permute(
    A: Union[spmatrix, npt.ArrayLike], perm: npt.ArrayLike, q=None, *, backend: Optional[str] = None,
) -> csr_matrix:
    """Return A[perm][:, q] in CSR format. Use perm for both axes if q is omitted."""
    A = _square_csr(A)
    p = permutation(perm, A.shape[0], "perm")
    q = p if q is None else permutation(q, A.shape[0], "q")
    return next(_blocks(A, p, q, np.empty(0, dtype=np.int64), backend))
