"""
Multilevel k-way graph partitioning (METIS-style) for the GeMSLR orderings.

The partitioner is written in C++ (``schurilu._core``) following Karypis and
Kumar's multilevel scheme: heavy-edge matching to coarsen the graph,
recursive bisection on the coarsest graph, then greedy k-way refinement on the
way back up. It works on the pattern of ``A + A^T`` without the diagonal, with
unit vertex and edge weights. Explicitly stored zeros count as edges.

Each run uses a private random number generator initialized with ``seed``.
"""

from __future__ import annotations

import warnings
from typing import Any, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import spmatrix

from schurilu import backend as _backend
from schurilu.preconditioners._params import check_int, check_real
from schurilu.utils._helpers import ensure_csr

__all__ = ["kway_partition", "multilevel_partition_kway", "partition_edge_cut", "kway_available"]

_METHODS = {"kway": 0, "recursive": 1}


def kway_available() -> bool:
    """Return True if the compiled k-way partitioner can be used."""
    core = _backend._core
    return hasattr(core, "kway_partition") and hasattr(core, "multilevel_kway")


def _square_csr(A: Any):
    A = ensure_csr(A, finite=True)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    return A


def _pattern(A: Any) -> Tuple[npt.NDArray[Any], npt.NDArray[Any], int]:
    A = _square_csr(A)
    indptr, indices, _ = _backend._csr_args(A)
    return indptr, indices, A.shape[0]


def _method_code(method: str, k: int) -> int:
    key = str(method).strip().lower()
    if key == "auto":
        # parGeMSLR uses recursive bisection for fewer than 8 parts and the
        # direct k-way scheme otherwise; METIS gives the same advice.
        key = "recursive" if k < 8 else "kway"
    if key not in _METHODS:
        raise ValueError(f"method must be 'kway', 'recursive' or 'auto', got {method!r}")
    return _METHODS[key]


def _common_options(ufactor: float, niter: int, ncuts: int, seed: int) -> Tuple[float, int, int, int]:
    ufactor = check_real(ufactor, "ufactor")
    niter = check_int(niter, "niter", 1)
    ncuts = check_int(ncuts, "ncuts", 1)
    seed = check_int(seed, "seed")
    if seed >= 2**64:
        raise ValueError("seed must be < 2**64")
    return ufactor, niter, ncuts, seed


def kway_partition(
    A: Union[spmatrix, npt.ArrayLike],
    k: int,
    *,
    method: str = "auto",
    ufactor: float = 30.0,
    niter: int = 10,
    ncuts: int = 1,
    seed: int = 0,
    contig: bool = False,
) -> npt.NDArray[np.int64]:
    """
    Partition the graph of ``A`` into ``k`` parts, minimizing the edge cut.

    Parameters
    ----------
    A : sparse matrix or array, shape (n, n)
        Only the pattern is used, symmetrized as ``A + A^T`` without the
        diagonal. Explicit zeros count as edges.
    k : int
        Number of parts (any integer >= 1; need not be a power of two).
    method : {'auto', 'kway', 'recursive'}
        'kway' is multilevel k-way partitioning and 'recursive' is
        multilevel recursive bisection. 'auto' picks 'recursive' for k < 8.
    ufactor : float
        Allowed imbalance in thousandths: every part weighs at most
        ``(1 + ufactor/1000) * n / k``. For 'recursive' the bound applies to
        each bisection. Default 30, as in METIS's k-way routine.
    niter : int
        Refinement passes per level.
    ncuts : int
        Number of independent multilevel runs; the best is returned.
    seed : int
        Seed of the internal random number generator.
    contig : bool
        Try to make every part connected (k-way method only). Parts can still
        be disconnected when the graph itself is.

    Returns
    -------
    part : ndarray of int64, shape (n,)
        Part of each vertex, in ``0 .. k-1``. Some parts may be empty when
        ``k`` exceeds the number of vertices.
    """
    if not kway_available():
        raise RuntimeError(
            "the k-way partitioner needs the compiled extension (schurilu._core), "
            "which is not available in this installation"
        )
    k = check_int(k, "k", 1)
    ufactor, niter, ncuts, seed = _common_options(ufactor, niter, ncuts, seed)
    indptr, indices, n = _pattern(A)
    part = _backend._core.kway_partition(
        indptr, indices, n, k, _method_code(method, k), ufactor, niter, ncuts, seed, bool(contig)
    )
    return np.asarray(part, dtype=np.int64)


def partition_edge_cut(A: Union[spmatrix, npt.ArrayLike], part: npt.ArrayLike) -> int:
    """Number of edges of the graph of ``A + A^T`` (no diagonal) cut by ``part``."""
    P = _square_csr(A).copy()
    P.data = np.ones_like(P.data, dtype=np.int8)
    S = (P + P.T).tocoo()
    part = np.asarray(part)
    if part.shape != (P.shape[0],):
        raise ValueError(f"part must have one label per vertex, got shape {part.shape}")
    mask = (S.row < S.col) & (part[S.row] != part[S.col])
    return int(np.count_nonzero(mask))


def multilevel_partition_kway(
    A: Union[spmatrix, npt.ArrayLike],
    nlev: int = 2,
    k: int = 4,
    minsep: int = 16,
    *,
    method: str = "auto",
    ufactor: float = 30.0,
    niter: int = 10,
    ncuts: int = 1,
    seed: int = 0,
    contig: bool = False,
    return_domains: bool = False,
) -> Any:
    """
    Multilevel domain-decomposition ordering for GeMSLR using k-way partitioning.

    Drop-in alternative to :func:`schurilu.reordering.multilevel_partition`
    with the same inputs and outputs. At each level the remaining vertices are
    partitioned into ``k`` parts; vertices with a neighbour in another part
    (both ends of every cut edge) go on to the next level, the others form the
    current level, grouped part by part. The last level holds what is left.

    If the extension is absent this helper warns and uses spectral
    partitioning, unless domain pointers have been requested.

    Parameters
    ----------
    A : sparse matrix
        Input matrix (pattern of ``A + A^T`` without the diagonal is used).
    nlev : int
        Target number of levels (>= 1).
    k : int
        Number of parts per level (>= 2).
    minsep : int
        Stop when no more than ``max(minsep, k)`` vertices are left.
    method, ufactor, niter, ncuts, seed, contig
        Passed to the partitioner, see :func:`kway_partition`. ``seed`` is
        varied per level internally.
    return_domains : bool
        Also return ``dom_ptr``: for the levels except the last, part ``j`` of
        level ``l`` is ``p[dom_ptr[l*k + j] : dom_ptr[l*k + j + 1]]``.

    Returns
    -------
    p : ndarray of int64
        Permutation (new -> old), use ``A[p][:, p]``.
    lev_ptr : ndarray of int64
        Level ``l`` is ``p[lev_ptr[l]:lev_ptr[l+1]]``; ``lev_ptr[-1] == n``.
    nlev : int
        Actual number of levels.
    dom_ptr : ndarray of int64
        Only when ``return_domains`` is True.
    """
    nlev = check_int(nlev, "nlev", 1)
    k = check_int(k, "k", 2)
    minsep = check_int(minsep, "minsep")
    ufactor, niter, ncuts, seed = _common_options(ufactor, niter, ncuts, seed)
    code = _method_code(method, k)
    if not kway_available():
        if return_domains:
            raise RuntimeError("return_domains needs the compiled k-way partitioner")
        warnings.warn(
            "compiled k-way partitioner not available, falling back to the spectral "
            "multilevel_partition",
            RuntimeWarning,
            stacklevel=2,
        )
        from schurilu.reordering.spectral import multilevel_partition

        return multilevel_partition(A, nlev=nlev, k=k, minsep=minsep)
    indptr, indices, n = _pattern(A)
    p, lev_ptr, dom_ptr = _backend._core.multilevel_kway(
        indptr, indices, n, nlev, k, minsep, code, ufactor, niter, ncuts, seed, bool(contig)
    )
    p = np.asarray(p, dtype=np.int64)
    lev_ptr = np.asarray(lev_ptr, dtype=np.int64)
    if return_domains:
        return p, lev_ptr, len(lev_ptr) - 1, np.asarray(dom_ptr, dtype=np.int64)
    return p, lev_ptr, len(lev_ptr) - 1
