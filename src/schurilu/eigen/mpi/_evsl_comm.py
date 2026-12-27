# SPDX-License-Identifier: LGPL-2.1-only
"""MPI building blocks of the parallel EVSL driver.

Two-level layout (Li, Xi, Erlandson, Saad, EVSL, SISC 41 (2019), section 2.6):
the processes of ``comm`` are split into ``ngroups`` groups, each group owns
some spectrum slices, and inside a group the matrix rows are split into
contiguous blocks, one per process.

* :class:`Layout` -- groups, the group communicator and the slice ownership;
* :class:`RowDist` -- the contiguous row blocks of one communicator;
* :class:`DistCSR` -- the row block of a sparse matrix with a "local columns"
  part and a "ghost columns" part; ``A @ X`` exchanges only the ghost entries
  with the neighbouring processes (nonblocking point to point messages,
  overlapped with the local product);
* collectives on row-distributed blocks: inner products, norms, gathers.

Every helper works for a group of one process, where it reduces to plain
NumPy/SciPy.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from schurilu._operators import scale_power2
from schurilu.eigen._evsl._ops import SQUARES
from schurilu.eigen._kernels import csr_matvec
from schurilu.eigen._params import component_maximum
from schurilu.eigen.mpi._row_type import row_type


def _mpi():
    from mpi4py import MPI
    return MPI


# -- process layout ---------------------------------------------------------------
class Layout:
    """Groups of processes and the slices each group solves.

    Group ``g`` holds the world ranks ``r`` with ``r * ngroups // size == g``
    (contiguous, sizes differ by at most one) and solves the slices
    ``i`` with ``i * ngroups // nslices == g`` (contiguous, counts differ by at
    most one).
    """

    def __init__(self, comm: Any, ngroups: int, nslices: int) -> None:
        MPI = _mpi()
        self.world = comm
        self.size = comm.Get_size()
        self.rank = comm.Get_rank()
        self.ngroups = ngroups
        self.nslices = nslices
        self.group_of_rank = np.array([r * ngroups // self.size for r in range(self.size)])
        self.group_id = int(self.group_of_rank[self.rank])
        self.group = comm.Split(self.group_id, self.rank)
        self.grank = self.group.Get_rank()
        self.gsize = self.group.Get_size()
        self.group_sizes = np.bincount(self.group_of_rank, minlength=ngroups)
        # world rank of each group's first process
        self.leader_of_group = np.array([int(np.flatnonzero(self.group_of_rank == g)[0])
                                         for g in range(ngroups)])
        self.slice_group = np.array([i * ngroups // nslices for i in range(nslices)])
        self.my_slices = [int(i) for i in np.flatnonzero(self.slice_group == self.group_id)]
        self._MPI = MPI

    @property
    def is_leader(self) -> bool:
        return self.grank == 0

    def free(self) -> None:
        self.group.Free()


# -- row distribution -------------------------------------------------------------
class RowDist:
    """Contiguous row blocks of ``n`` rows over the processes of ``comm``."""

    def __init__(self, comm: Any, n: int) -> None:
        self.comm = comm
        self.n = n
        p = comm.Get_size()
        self.offsets = np.array([(n * r) // p for r in range(p + 1)], dtype=np.int64)
        r = comm.Get_rank()
        self.lo, self.hi = int(self.offsets[r]), int(self.offsets[r + 1])
        self.nloc = self.hi - self.lo
        self.counts = np.diff(self.offsets)

    @property
    def rows(self) -> slice:
        return slice(self.lo, self.hi)

    def local(self, X: np.ndarray) -> np.ndarray:
        """Rows of a full vector or block owned here (a contiguous copy)."""
        return np.ascontiguousarray(X[self.lo:self.hi])

    def gather(self, Xloc: np.ndarray) -> np.ndarray:
        """Full vector/block from the local rows, on every process."""
        if self.comm.Get_size() == 1:
            return np.array(Xloc, copy=True)
        Xloc = np.ascontiguousarray(Xloc, dtype=np.float64)
        tail = Xloc.shape[1:]
        k = int(np.prod(tail)) if tail else 1
        out = np.empty((self.n,) + tail, dtype=np.float64)
        if k:
            with row_type(k) as kind:
                self.comm.Allgatherv([Xloc, self.nloc, kind],
                                     [out, (self.counts, self.offsets[:-1]), kind])
        return out

    def gather_root(self, Xloc: np.ndarray, root: int = 0) -> Optional[np.ndarray]:
        Xloc = np.ascontiguousarray(Xloc, dtype=np.float64)
        if self.comm.Get_size() == 1:
            return np.array(Xloc, copy=True)
        tail = Xloc.shape[1:]
        k = int(np.prod(tail)) if tail else 1
        out = np.empty((self.n,) + tail, dtype=np.float64) if self.comm.Get_rank() == root else None
        if k:
            with row_type(k) as kind:
                rb = None if out is None else [out, (self.counts, self.offsets[:-1]), kind]
                self.comm.Gatherv([Xloc, self.nloc, kind], rb, root=root)
        return out

    def scatter_root(self, X: Optional[np.ndarray], tail: Tuple[int, ...], root: int = 0) -> np.ndarray:
        if self.comm.Get_size() == 1:
            return np.ascontiguousarray(X, dtype=np.float64)
        k = int(np.prod(tail)) if tail else 1
        out = np.empty((self.nloc,) + tuple(tail), dtype=np.float64)
        if k:
            with row_type(k) as kind:
                sb = None
                if self.comm.Get_rank() == root:
                    sb = [np.ascontiguousarray(X, dtype=np.float64),
                          (self.counts, self.offsets[:-1]), kind]
                self.comm.Scatterv(sb, [out, self.nloc, kind], root=root)
        return out


# -- collectives on distributed blocks -----------------------------------------------
def allsum(comm: Any, x: Any) -> np.ndarray:
    """Sum of a scalar or array over ``comm`` (same result on every process)."""
    return _allreduce(comm, x, "SUM")


def allmax(comm: Any, x: Any) -> np.ndarray:
    return _allreduce(comm, x, "MAX")


def _allreduce(comm: Any, x: Any, op: str) -> np.ndarray:
    buf = np.array(x, dtype=np.float64, copy=True)
    if comm.Get_size() == 1:
        return buf
    shape = buf.shape
    buf = np.ascontiguousarray(buf.reshape(-1))
    comm.Allreduce(_mpi().IN_PLACE, buf, op=getattr(_mpi(), op))
    return buf.reshape(shape)


def quiet_wait(comm: Any, first: float = 5e-5, longest: float = 2e-3) -> None:
    """Barrier whose waiting processes sleep instead of spinning.

    MPI libraries busy-poll inside blocking calls, so a process that waits
    for another one (a group member while its first process solves alone, a
    group that finished its slices early, everybody while rank 0 merges)
    keeps a core at 100%.  Called right before such a long wait, this lets
    the waiting processes poll a nonblocking barrier with growing sleeps, so
    the processes still working get the machine.  Collective: every process
    of ``comm`` must call it.
    """
    if comm.Get_size() == 1:
        return
    import time

    req = comm.Ibarrier()
    pause = first
    while not req.Test():
        time.sleep(pause)
        pause = min(2.0 * pause, longest)


def gdot(comm: Any, X: np.ndarray, Y: np.ndarray) -> Any:
    """``X.T @ Y`` of row-distributed vectors or blocks."""
    r = allsum(comm, X.T @ Y)
    return float(r) if r.ndim == 0 else r


def gcolnorms(comm: Any, X: np.ndarray) -> np.ndarray:
    """2-norms of the columns of a row-distributed block."""
    with np.errstate(over="ignore", invalid="ignore"):
        squares = allsum(comm, np.einsum("ij,ij->j", X, X))
    if np.all((SQUARES[0] < squares) & (squares < SQUARES[1])):
        return np.sqrt(squares)
    peaks = allmax(comm, component_maximum(X, axis=0))
    e = np.frexp(np.where(np.isfinite(peaks), peaks, 0.))[1]
    Y = scale_power2(X, -e)
    return np.ldexp(np.sqrt(allsum(comm, np.einsum("ij,ij->j", Y, Y))), e)


def bcast_array(comm: Any, x: Optional[np.ndarray], root: int = 0) -> np.ndarray:
    """Broadcast a NumPy array (shape and data) from ``root``."""
    if comm.Get_size() == 1:
        assert x is not None
        return x
    meta = comm.bcast(None if comm.Get_rank() != root or x is None else (x.shape, x.dtype.str),
                      root=root)
    if comm.Get_rank() != root:
        x = np.empty(meta[0], dtype=np.dtype(meta[1]))
    else:
        x = np.ascontiguousarray(x)
    comm.Bcast(x, root=root)
    return x


def root_call(comm: Any, work: Callable[[], Any]) -> Any:
    """Run local work on rank 0 and agree on failure before the next collective."""
    if comm.Get_size() == 1:
        return work()
    result = error = None
    if comm.Get_rank() == 0:
        try:
            result = work()
        except Exception as exc:
            error = exc
    message = comm.bcast(None if error is None else str(error), root=0)
    if error is not None:
        raise error
    if message is not None:
        raise RuntimeError(f"rank 0 failed: {message}")
    return result


def root_eigh(comm: Any, G: Optional[np.ndarray], H: Optional[np.ndarray] = None,
              tridiag: Optional[Tuple[np.ndarray, np.ndarray]] = None,
              eigvals_only: bool = False) -> Any:
    """Small dense symmetric eigenproblem solved on rank 0 and broadcast.

    Every process of the group must take the same branches afterwards, so the
    result has to be bitwise the same everywhere; solving once and sending it
    guarantees that whatever the LAPACK build does.
    """
    import scipy.linalg as sla

    def solve() -> Any:
        if tridiag is not None:
            if eigvals_only:
                return (sla.eigh_tridiagonal(tridiag[0], tridiag[1], eigvals_only=True),)
            return sla.eigh_tridiagonal(tridiag[0], tridiag[1])
        assert G is not None
        if H is None:
            return np.linalg.eigh(G)
        try:
            return sla.eigh(G, H)
        except np.linalg.LinAlgError:
            if np.iscomplexobj(H) or np.iscomplexobj(G):
                # A non-positive projected mass invalidates the pencil.
                raise
            return np.linalg.eigh(G)

    out = root_call(comm, solve)
    if comm.Get_size() > 1:
        nout = 1 if eigvals_only else 2
        out = tuple(bcast_array(comm, out[i] if out is not None else None) for i in range(nout))
    return out[0] if eigvals_only else out


# -- distributed sparse matrix -------------------------------------------------------
class DistCSR:
    """Row block ``A[lo:hi, :]`` of a square sparse matrix on ``dist.comm``.

    ``local`` holds the columns ``lo:hi`` (owned entries of ``x``), ``ghost``
    the other nonzero columns; the ghost entries of ``x`` are received from
    their owners before ``ghost @ x_ghost`` is added.
    """

    TAG = 7341

    def __init__(self, A: sp.csr_matrix, dist: RowDist, backend: str) -> None:
        self.dist = dist
        self.comm = dist.comm
        self.n = dist.n
        self.backend = backend
        lo, hi = dist.lo, dist.hi
        Aloc = A[lo:hi].tocsr()
        Aloc.sort_indices()
        self.local = Aloc[:, lo:hi].tocsr()
        cols = Aloc.indices
        out = (cols < lo) | (cols >= hi)
        self.ghost_cols = np.unique(cols[out]).astype(np.int64)
        self.ghost = Aloc[:, self.ghost_cols].tocsr() if self.ghost_cols.size else None
        p = self.comm.Get_size()
        owner = np.searchsorted(dist.offsets, self.ghost_cols, side="right") - 1
        # receive plan: from each owner a contiguous run of ghost_cols
        self.recv: List[Tuple[int, int, int]] = []
        req_lists: List[np.ndarray] = [np.zeros(0, np.int64) for _ in range(p)]
        for q in np.unique(owner):
            idx = np.flatnonzero(owner == q)
            self.recv.append((int(q), int(idx[0]), int(idx[-1]) + 1))
            req_lists[int(q)] = self.ghost_cols[idx]
        # send plan: which of my rows each neighbour asked for
        asked = self.comm.alltoall(req_lists) if p > 1 else req_lists
        self.send: List[Tuple[int, np.ndarray]] = []
        for q in range(p):
            if q != self.comm.Get_rank() and asked[q].size:
                self.send.append((q, (asked[q] - lo).astype(np.int64)))
        self.shape = A.shape

    @property
    def nnz_local(self) -> int:
        return int(self.local.nnz + (self.ghost.nnz if self.ghost is not None else 0))

    def __matmul__(self, X: np.ndarray) -> np.ndarray:
        return self.matvec(X)

    def matvec(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float64)
        if self.comm.Get_size() == 1 or self.ghost is None and not self.send:
            return csr_matvec(self.local, X, self.backend)
        MPI = _mpi()
        tail = X.shape[1:]
        G = np.empty((self.ghost_cols.size,) + tail, dtype=np.float64)
        reqs = []
        bufs = []
        k = X.shape[1] if tail else 1
        if k:
            with row_type(k) as kind:
                for q, s, e in self.recv:
                    reqs.append(self.comm.Irecv([G[s:e], e - s, kind], source=q, tag=self.TAG))
                for q, idx in self.send:
                    b = np.ascontiguousarray(X[idx])
                    bufs.append(b)
                    reqs.append(self.comm.Isend([b, idx.size, kind], dest=q, tag=self.TAG))
        Y = csr_matvec(self.local, X, self.backend)
        MPI.Request.Waitall(reqs)
        if self.ghost is not None:
            Y = Y + csr_matvec(self.ghost, G, self.backend)
        return Y

    def diagonal(self) -> np.ndarray:
        return self.local.diagonal()
