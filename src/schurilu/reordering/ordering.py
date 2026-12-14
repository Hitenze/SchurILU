"""
Fill-reducing orderings.

Each function returns a permutation ``perm`` (int64) with ``perm[k]`` the old
index of row ``k``, so the reordered matrix is ``A[perm][:, perm]`` (see
:func:`permute`). Orderings use the pattern of ``A + A^T``; values are ignored.

- :func:`rcm`: reverse Cuthill-McKee, from ``scipy.sparse.csgraph``. Reduces
  bandwidth; usually the cheapest to compute.
- :func:`amd`: approximate minimum degree. Usually the least fill for 2D
  problems and for irregular matrices.
- :func:`nested_dissection`: nested dissection with AMD on small pieces.
  Usually the least fill for 3D problems.

``amd`` and ``nested_dissection`` run in the compiled extension and raise
``ImportError`` when it is not installed.
"""

from __future__ import annotations

from typing import Any, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, issparse, spmatrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

from schurilu import backend as _backend


def _square_csr(A: Union[spmatrix, npt.ArrayLike]) -> csr_matrix:
    A = csr_matrix(A) if not issparse(A) else A.tocsr()
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square, got shape {A.shape}")
    return A


def _core():
    if _backend._core is None:
        raise ImportError(
            "this ordering needs schurilu's compiled extension, which is not "
            "installed; install a schurilu wheel, or use rcm() instead"
        )
    return _backend._core


def rcm(A: Union[spmatrix, npt.ArrayLike]) -> npt.NDArray[np.int64]:
    """Reverse Cuthill-McKee ordering of the pattern of ``A + A^T``."""
    A = _square_csr(A)
    if A.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    S = A.copy()
    S.data = np.ones_like(S.data, dtype=np.int8)
    S = (S + S.T).tocsr()
    return np.asarray(reverse_cuthill_mckee(S, symmetric_mode=True), dtype=np.int64)


def amd(A: Union[spmatrix, npt.ArrayLike], dense: float = 10.0) -> npt.NDArray[np.int64]:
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
    indptr, indices, _ = _backend._csr_args(A)
    return _core().order_amd(indptr, indices, A.shape[0], float(dense))


def nested_dissection(
    A: Union[spmatrix, npt.ArrayLike], leaf_size: int = 256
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
    indptr, indices, _ = _backend._csr_args(A)
    return _core().order_nd(indptr, indices, A.shape[0], int(leaf_size))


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


def permute(A: Union[spmatrix, npt.ArrayLike], perm: npt.ArrayLike) -> csr_matrix:
    """Symmetric permutation ``A[perm][:, perm]`` as a CSR matrix."""
    A = _square_csr(A)
    perm = np.asarray(perm, dtype=np.int64)
    if perm.shape != (A.shape[0],) or not np.array_equal(np.sort(perm), np.arange(A.shape[0])):
        raise ValueError("perm must be a permutation of range(n)")
    return A[perm][:, perm].tocsr()
