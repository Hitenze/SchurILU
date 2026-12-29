# SPDX-License-Identifier: LGPL-2.1-only
"""Small MPI helpers on top of mpi4py (buffer interface, numpy arrays).

Everything here is collective over the communicator it is given.  mpi4py is
imported only when a function is called, so ``import schurilu.eigen`` never
needs it.

Reductions are done as ``Reduce`` to rank 0 followed by ``Bcast``: every rank
then holds the same bits, so decisions taken on reduced values (convergence
tests, rank dropping) are identical on all ranks and cannot make them diverge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import numpy as np

from schurilu.distributed._messages import bcast_buffer, error_text, row_type


def mpi():
    try:
        from mpi4py import MPI
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("schurilu.eigen.mpi needs mpi4py; "
                          "install it with `pip install schurilu[distributed]`") from exc
    return MPI


def get_comm(comm: Any = None):
    """``comm`` or ``MPI.COMM_WORLD`` when it is ``None``."""
    MPI = mpi()
    if comm is None:
        return MPI.COMM_WORLD
    if not isinstance(comm, MPI.Comm):
        raise TypeError("comm must be an mpi4py communicator or None")
    return comm


_GATHER_LIMIT = 1 << 16


def sum_all(comm, x) -> np.ndarray:
    """Sum of the arrays ``x`` over ``comm``; the same bits on every rank.

    Small arrays are all-gathered and added in rank order on every rank (one
    collective); large ones are reduced on rank 0 and broadcast.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    p = comm.size
    if p == 1:
        return x.copy()
    if x.size * p <= _GATHER_LIMIT:
        buf = np.empty((p,) + x.shape)
        comm.Allgather(x, buf)
        out = buf[0].copy()
        for r in range(1, p):
            out += buf[r]
        return out
    MPI = mpi()
    out = np.empty_like(x)
    comm.Reduce(x, out, op=MPI.SUM, root=0)
    bcast_buffer(comm, out)
    return out


def bcast_array(comm, x: Optional[np.ndarray], root: int = 0) -> np.ndarray:
    """Broadcast a float64 array of any shape from ``root``."""
    if comm.size == 1:
        return np.asarray(x)
    shape = comm.bcast(None if x is None else np.shape(x), root=root)
    buf = (np.ascontiguousarray(x, dtype=np.float64) if comm.rank == root
           else np.empty(shape, dtype=np.float64))
    bcast_buffer(comm, buf, root)
    return buf


def root_eigh(comm, solve):
    """Run ``solve()`` (returning ``(w, Y)``) on rank 0 and broadcast the result."""
    if comm.size == 1:
        return solve()
    w = Y = None
    err = None
    if comm.rank == 0:
        try:
            w, Y = solve()
        except Exception as exc:  # noqa: BLE001 - re-raised on all ranks below
            err = exc
    err = comm.bcast(None if err is None else repr(err), root=0)
    if err is not None:
        raise RuntimeError(f"dense eigensolver failed on rank 0: {err}")
    return bcast_array(comm, w), bcast_array(comm, Y)


def collect_error(comm, exc: Optional[BaseException]) -> Optional[BaseException]:
    """The exception to raise on this rank if any rank of ``comm`` has one, else ``None``.

    A failing rank gets its own exception back, the others a ``RuntimeError``
    carrying the first failing rank's message (the same type for
    ``ValueError``), so all ranks leave together instead of some of them
    waiting in a collective call.
    """
    if comm.size == 1:
        return exc
    msgs = comm.allgather(None if exc is None else (type(exc).__name__, error_text(exc)))
    bad = [(r, m) for r, m in enumerate(msgs) if m is not None]
    if not bad:
        return None
    if exc is not None:
        return exc
    r, (name, text) = bad[0]
    if name == "ValueError":
        return ValueError(text)
    return RuntimeError(f"rank {r} failed: {name}: {text}")


def agree(comm, exc: Optional[BaseException]) -> None:
    """Raise :func:`collect_error`'s exception, if any, on every rank."""
    err = collect_error(comm, exc)
    if err is not None:
        raise err


def split_range(n: int, parts: int) -> np.ndarray:
    """Pointers of ``parts`` contiguous near-equal pieces of ``range(n)``."""
    q, r = divmod(int(n), int(parts))
    sizes = np.full(parts, q, dtype=np.int64)
    sizes[:r] += 1
    return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)


@dataclass
class Grid:
    """``ncol`` columns of Chebyshev nodes times ``nrow`` subdomain groups.

    World rank ``r`` sits in column ``r // nrow`` and row (subdomain group)
    ``r % nrow``.  ``col`` joins the ``nrow`` ranks of one column (its rank is
    the group index), ``row`` joins the ``ncol`` ranks of one group (its rank is
    the column index), and ``all`` is the whole communicator renumbered
    group-major, rank ``group * ncol + column``.
    """

    world: Any
    ncol: int
    nrow: int
    column: int
    group: int
    col: Any
    row: Any
    all: Any

    @classmethod
    def create(cls, world, ncol: int) -> "Grid":
        p = world.size
        nrow = p // ncol
        me = world.rank
        column, group = me // nrow, me % nrow
        col = world.Split(color=column, key=group)
        row = world.Split(color=group, key=column)
        allc = world.Split(color=0, key=group * ncol + column)
        return cls(world, ncol, nrow, column, group, col, row, allc)

    def free(self) -> None:
        for c in (self.col, self.row, self.all):
            try:
                c.Free()
            except Exception:  # pragma: no cover
                pass


class Halo:
    """Exchange of rows of a distributed block between ranks of ``comm``.

    Each rank owns the global indices ``owned`` (its local rows, in order) and
    needs the global indices ``need`` (owned elsewhere).  ``owner[g]`` is the
    rank owning global index ``g`` and must be the same array on all ranks.
    ``exchange(X)`` returns the rows ``need`` of the distributed block whose
    local part is ``X`` (1-D or 2-D).
    """

    def __init__(self, comm, owned: np.ndarray, need: np.ndarray, owner: np.ndarray):
        self.comm = comm
        p = comm.size
        owned = np.asarray(owned, dtype=np.int64)
        need = np.asarray(need, dtype=np.int64)
        self.n_need = need.size
        where = owner[need] if need.size else np.zeros(0, dtype=np.int64)
        order = np.argsort(where, kind="stable")
        self._recv_order = order                       # received rows -> positions in need
        req = need[order]
        rcounts = np.bincount(where, minlength=p).astype(np.int64) if need.size else \
            np.zeros(p, dtype=np.int64)
        if p == 1:
            self._send_idx = np.zeros(0, dtype=np.int64)
            self._scounts = np.zeros(1, dtype=np.int64)
            self._rcounts = rcounts
            return
        MPI = mpi()
        scounts = np.empty(p, dtype=np.int64)
        comm.Alltoall(rcounts, scounts)
        rdispl = np.concatenate([[0], np.cumsum(rcounts)[:-1]])
        sdispl = np.concatenate([[0], np.cumsum(scounts)[:-1]])
        asked = np.empty(int(scounts.sum()), dtype=np.int64)
        comm.Alltoallv([req, (rcounts, rdispl), MPI.INT64_T],
                       [asked, (scounts, sdispl), MPI.INT64_T])
        pos = {int(g): k for k, g in enumerate(owned)}
        try:
            self._send_idx = np.array([pos[int(g)] for g in asked], dtype=np.int64)
        except KeyError as exc:
            raise RuntimeError(f"halo: index {exc} requested from a rank that does not own it") \
                from None
        self._scounts = scounts
        self._rcounts = rcounts

    def exchange(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        k = 1 if X.ndim == 1 else X.shape[1]
        shape = (self.n_need,) if X.ndim == 1 else (self.n_need, k)
        if self.comm.size == 1:
            return np.empty(shape)
        send = np.ascontiguousarray(X[self._send_idx]).ravel()
        recv = np.empty(self.n_need * k)
        if k == 0:
            return np.empty(shape)
        sc, rc = self._scounts, self._rcounts
        sd = np.concatenate([[0], np.cumsum(sc)[:-1]])
        rd = np.concatenate([[0], np.cumsum(rc)[:-1]])
        with row_type(k) as kind:
            self.comm.Alltoallv([send, (sc, sd), kind], [recv, (rc, rd), kind])
        recv = recv.reshape((self.n_need,) + ((k,) if X.ndim == 2 else ()))
        out = np.empty(shape)
        out[self._recv_order] = recv
        return out


def local_operators(mats, owned_cols: np.ndarray, owner: np.ndarray, comm):
    """Row blocks with their columns renumbered for one shared halo exchange.

    Each matrix in ``mats`` (or ``None``) has the same rows and global column
    indices; ``owned_cols`` are the global indices of this rank's own vector
    entries.  Returns ``(locals, halo)`` with
    ``A_loc @ concatenate([x_own, halo.exchange(x_own)]) == A_rows @ x_global``.
    """
    import scipy.sparse as sp

    mats = [None if A is None else sp.csr_matrix(A) for A in mats]
    owned_cols = np.asarray(owned_cols, dtype=np.int64)
    n = next(A.shape[1] for A in mats if A is not None)
    local = np.full(n, -1, dtype=np.int64)
    local[owned_cols] = np.arange(owned_cols.size)
    used = [A.indices for A in mats if A is not None]
    cols = np.unique(np.concatenate(used)) if used else np.zeros(0, dtype=np.int64)
    need = cols[local[cols] < 0]
    local[need] = owned_cols.size + np.arange(need.size)
    halo = Halo(comm, owned_cols, need, owner)
    out: List[Any] = []
    for A in mats:
        if A is None:
            out.append(None)
            continue
        # Renumbering puts halo columns last. Sorting permutes L.data, so
        # borrowing it from A would corrupt any subsequent use of A.
        L = sp.csr_matrix((A.data.copy(), local[A.indices], A.indptr),
                          shape=(A.shape[0], owned_cols.size + need.size))
        L.sort_indices()
        out.append(L)
    return out, halo


def allgather_rows(comm, rows: np.ndarray, X: np.ndarray, n: int) -> np.ndarray:
    """Assemble the full ``n x k`` block from row pieces ``X`` at global rows ``rows``."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    k = X.shape[1]
    if k == 0:  # same on every rank: nothing to exchange
        return np.empty((n, 0))
    if comm.size == 1:
        out = np.empty((n, k))
        out[rows] = X
        return out
    MPI = mpi()
    counts = np.array(comm.allgather(int(rows.size)), dtype=np.int64)
    displ = np.concatenate([[0], np.cumsum(counts)[:-1]])
    allrows = np.empty(int(counts.sum()), dtype=np.int64)
    comm.Allgatherv(np.ascontiguousarray(rows, dtype=np.int64),
                    [allrows, (counts, displ), MPI.INT64_T])
    buf = np.empty(int(counts.sum()) * k)
    with row_type(k) as kind:
        comm.Allgatherv([X.ravel(), rows.size, kind], [buf, (counts, displ), kind])
    out = np.empty((n, k))
    out[allrows] = buf.reshape(-1, k)
    return out


def alltoall_blocks(comm, pieces: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Send the 2-D block ``pieces[r]`` to rank ``r`` and return the block
    received from each rank. Shapes are exchanged first.
    """
    p = comm.size
    if p == 1:
        return [np.array(pieces[0], dtype=np.float64)]
    MPI = mpi()
    shapes = comm.alltoall([np.shape(x) for x in pieces])
    send = [np.ascontiguousarray(x, dtype=np.float64) for x in pieces]
    recv = [np.empty(s) for s in shapes]
    requests = []
    for start, blocks in ((comm.Irecv, recv), (comm.Isend, send)):
        for r in range(p):
            if blocks[r].size:
                with row_type(blocks[r].shape[1]) as kind:
                    requests.append(start([blocks[r], len(blocks[r]), kind], r, 0))
    MPI.Request.Waitall(requests)
    return recv
