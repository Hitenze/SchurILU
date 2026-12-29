# SPDX-License-Identifier: LGPL-2.1-only
"""Numeric row movement and graph-only partitioning for MPI SchurCheb."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from schurilu.distributed import RowOperator, _messages
from schurilu.distributed._messages import bcast_buffer
from schurilu.eigen._evsl._dos import _trlan_end
from schurilu.eigen._params import SYM_TOL
from schurilu.eigen.mpi._evsl_comm import root_call
from schurilu.eigen.mpi._row_pencil import RowPencil
from schurilu.eigen.mpi._schurcheb_comm import Halo, local_operators, mpi
from schurilu.utils import ensure_csr


def _matrix(X, name, layout):
    if not sp.issparse(X) and not isinstance(X, np.ndarray):
        raise TypeError(f"{name} must supply explicit local matrix rows")
    X = ensure_csr(X, finite=True)
    if layout.n == 0 or X.shape != (layout.nloc, layout.n):
        raise ValueError(f"{name} needs {layout.nloc} local rows and {layout.n} global columns")
    if X.dtype.kind == "c":
        if np.any(X.data.imag):
            raise TypeError(f"{name} must be real")
        X = X.real
    X = sp.csr_matrix(X, dtype=np.float64, copy=True)
    X.eliminate_zeros()
    return X


def _entries(layout, destination, row, col, values, shape):
    """Route sparse triples directly to their owners with typed MPI buffers."""
    MPI = mpi()
    comm = layout.comm
    order = np.argsort(destination, kind="stable")
    send = np.bincount(destination, minlength=layout.size).astype(np.int64)
    recv = np.empty_like(send)
    comm.Alltoall(send, recv)

    def buffers():
        if MPI.Get_version()[0] < 4 and max(send.sum(), recv.sum()) > np.iinfo(np.int32).max:
            raise OverflowError("SchurCheb redistribution exceeds MPI-3 counts")
        data = [np.ascontiguousarray(x[order], dtype=dt) for x, dt in
                ((row, np.int64), (col, np.int64), (values, np.float64))]
        result = [np.empty(recv.sum(), dtype=x.dtype) for x in data]
        return data, result

    outgoing, incoming = layout.checked("sparse exchange buffers", buffers)
    ds = np.cumsum(send) - send
    dr = np.cumsum(recv) - recv
    for src, dst, dtype in zip(outgoing, incoming, (MPI.INT64_T, MPI.INT64_T, MPI.DOUBLE)):
        comm.Alltoallv([src, send, ds, dtype], [dst, recv, dr, dtype])
    i, j, x = incoming
    return layout.checked("received CSR rows", sp.csr_matrix, (x, (i, j)), shape=shape)


def _symmetric(X, name, layout):
    entries = X.tocoo(copy=False)
    offsets = np.asarray(layout.offsets)
    target = np.searchsorted(offsets[1:], entries.col, side="right")
    XT = _entries(layout, target, entries.col - offsets[target],
                  entries.row.astype(np.int64) + layout.start, entries.data, X.shape)
    bound = layout.max(np.array([np.max(np.abs(X.data), initial=0.),
                                 np.max(np.abs((X - XT).data), initial=0.)]))
    if bound[1] > SYM_TOL * bound[0]:
        raise ValueError(f"{name} is not symmetric across row owners (max difference {bound[1]:g})")


def _spd(M, layout):
    """Check the diagonal and look for negative Ritz values without assembling M."""
    diagonal = M.diagonal(layout.start)
    if layout.max(int(np.any(diagonal <= 0))):
        raise ValueError("M must have a positive diagonal")
    d = 1 / np.sqrt(diagonal)
    rows = np.arange(layout.start, layout.stop, dtype=np.int64)
    owner = np.repeat(np.arange(layout.size), layout.counts)
    (local,), halo = local_operators([M], rows, owner, layout.comm)

    def scaled(x):
        y = d * x
        return d * (local @ np.concatenate([y, halo.exchange(y)]))

    pencil = RowPencil(RowOperator(layout, scaled), None, 0)
    lam = _trlan_end(pencil, "SA", 30, 10, 1e-4, np.random.default_rng(0))[0]
    if not np.isfinite(lam) or lam <= 1e-12:
        raise ValueError(f"M must be positive definite, smallest scaled Ritz value {lam:g}")


def _partition_graph(A, M, layout):
    # Both partitioners use the unweighted graph. The only global sparse
    # object contains no coefficients or diagonal entries.
    graph = A.copy()
    graph.data = np.ones(A.nnz, dtype=np.int8)
    if M is not None:
        graph = graph + sp.csr_matrix((np.ones(M.nnz, dtype=np.int8), M.indices, M.indptr),
                                      shape=M.shape)
    indices = _messages.gather(layout.comm, (np.diff(graph.indptr), graph.indices))

    def assemble():
        lengths, cols = zip(*indices)
        ptr = np.r_[0, np.cumsum(np.concatenate(lengths), dtype=np.int64)]
        ind = np.concatenate(cols)
        G = sp.csr_matrix((np.ones(len(ind), dtype=np.int8), ind, ptr), shape=(layout.n, layout.n))
        G.setdiag(0)
        G.eliminate_zeros()
        return G

    return root_call(layout.comm, assemble)


def checked_rows(A, M, layout):
    layout.require_same((layout.counts, M is not None), "SchurCheb row layout and mass presence")
    A = layout.checked("SchurCheb A", _matrix, A, "A", layout)
    _symmetric(A, "A", layout)
    if M is not None:
        M = layout.checked("SchurCheb M", _matrix, M, "M", layout)
        _symmetric(M, "M", layout)
        _spd(M, layout)
    return A, M, _partition_graph(A, M, layout)


def _broadcast_panel(X, grid, layout):
    """Replicate a group panel over node columns only."""
    if grid.ncol == 1:
        return X
    count, index_dtype = grid.row.bcast((X.nnz, X.indices.dtype.str) if not grid.column
                                        else None, root=0)

    def allocate():
        if not grid.column:
            return X.data, X.indices, X.indptr
        return np.empty(count), np.empty(count, index_dtype), np.empty(X.shape[0]+1, index_dtype)

    arrays = layout.checked("node panel buffers", allocate)
    for buf in arrays:
        bcast_buffer(grid.row, buf)
    return sp.csr_matrix(arrays, shape=X.shape, copy=False)


def group_panels(A, M, layout, lay, grid):
    """Rows in [group interior, group interface] order and global permuted columns."""
    g = grid.group
    ni, n = lay.n_interior, lay.n
    rows = np.r_[lay.grp_int[g]:lay.grp_int[g + 1],
                 ni + lay.grp_if[g]:ni + lay.grp_if[g + 1]]
    if layout is None:
        order = lay.perm[rows]
        return A[order][:, lay.perm].tocsr(), None if M is None else M[order][:, lay.perm].tocsr()

    inv = np.empty(n, dtype=np.int64)
    inv[lay.perm] = np.arange(n)
    counts = np.diff(lay.grp_int)
    groups = np.arange(grid.nrow)
    owner = np.r_[np.repeat(groups, counts), np.repeat(groups, np.diff(lay.grp_if))]

    def route(X):
        e = X.tocoo(copy=False)
        index = inv[layout.rows][e.row]
        dest = owner[index]
        target = np.where(index < ni, index - lay.grp_int[dest],
                          counts[dest] + index - ni - lay.grp_if[dest])
        # Processes 0:nrow form the first column of the node grid.
        panel = _entries(layout, dest, target, inv[e.col], e.data, (len(rows), n))
        return _broadcast_panel(panel, grid, layout)

    return route(A), None if M is None else route(M)


class ReturnRows:
    """One reusable exchange from grid ownership to original row ownership."""

    def __init__(self, layout, lay, rows, owner, comm):
        inv = np.empty(lay.n, dtype=np.int64)
        inv[lay.perm] = np.arange(lay.n)
        desired = inv[layout.rows]
        self.own = owner[desired] == comm.rank
        self.index = np.searchsorted(rows, desired[self.own])
        self.halo = Halo(comm, rows, desired[~self.own], owner)

    def apply(self, X):
        out = np.empty((len(self.own), X.shape[1]))
        out[self.own] = X[self.index]
        out[~self.own] = self.halo.exchange(X)
        return out
