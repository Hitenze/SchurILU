from __future__ import annotations

import warnings
from typing import Any, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.sparse import spmatrix

from schurilu import backend as _backend
from schurilu._params import check_int, check_real
from schurilu.utils._helpers import ensure_csr

__all__ = ["kway_partition", "multilevel_partition_kway", "partition_edge_cut", "kway_available"]

_METHODS = {"kway": 0, "recursive": 1}


def kway_available() -> bool:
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
    """Partition the undirected graph into k parts and return vertex labels."""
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
    """Count undirected edges between distinct parts."""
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
    """Return a multilevel ordering using k-way graph partitioning."""
    nlev = check_int(nlev, "nlev", 1)
    k = check_int(k, "k", 2)
    minsep = check_int(minsep, "minsep")
    ufactor, niter, ncuts, seed = _common_options(ufactor, niter, ncuts, seed)
    code = _method_code(method, k)
    if not kway_available():
        if return_domains:
            raise RuntimeError("return_domains needs the compiled k-way partitioner")
        warnings.warn(
            "C++ partitioner unavailable, using spectral partitioning",
            RuntimeWarning,
            stacklevel=2,
        )
        from schurilu.reordering.spectral import multilevel_partition

        return multilevel_partition(A, nlev=nlev, k=k, minsep=minsep)
    indptr, indices, n = _pattern(A)
    runtime = _backend._runtime()
    if runtime is not None:
        # Inside schurilu.parallel: same partition, built with the runtime's threads.
        p, lev_ptr, dom_ptr = runtime.multilevel_kway(
            np.ascontiguousarray(indptr, dtype=np.int64), np.ascontiguousarray(indices, dtype=np.int64),
            n, nlev, k, minsep, code, ufactor, niter, ncuts, seed, bool(contig)
        )
    else:
        p, lev_ptr, dom_ptr = _backend._core.multilevel_kway(
            indptr, indices, n, nlev, k, minsep, code, ufactor, niter, ncuts, seed, bool(contig)
        )
    p = np.asarray(p, dtype=np.int64)
    lev_ptr = np.asarray(lev_ptr, dtype=np.int64)
    if return_domains:
        return p, lev_ptr, len(lev_ptr) - 1, np.asarray(dom_ptr, dtype=np.int64)
    return p, lev_ptr, len(lev_ptr) - 1
