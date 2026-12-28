# SPDX-License-Identifier: LGPL-2.1-only
"""Redistribute local EVSL rows between a parent layout and slice groups."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from schurilu.distributed import RowLayout
from schurilu.distributed._messages import TAG, row_type
from schurilu.eigen.mpi._evsl_comm import Layout, bcast_array
from schurilu.eigen.mpi._inputs import row_pencil, scatter_pencil
from schurilu.eigen.mpi._row_pencil import RowPencil


def _overlap(owner, intervals):
    """Lengths and local offsets of intersections with each remote rank."""
    left = np.maximum(owner.start, intervals[:, 0])
    right = np.minimum(owner.stop, intervals[:, 1])
    lengths = np.maximum(right - left, 0)
    offsets = np.where(lengths, left - owner.start, 0)
    return lengths, offsets


class _Exchange:
    """Exchange just the overlapping rows, including empty owners.

    Each group covers all n rows, while the parent covers them once. The
    start vector flows parent -> groups. Output flows groups -> parent, with
    a variable number of eigenvectors per group.
    """

    def __init__(self, parent, group, groups, dtype):
        self.parent, self.group, self.groups = parent, group, groups
        self.dtype = dtype
        src = np.array(list(zip(parent.offsets, parent.offsets[1:])), dtype=np.int64)
        dst = np.array(parent.comm.allgather((group.start, group.stop)), dtype=np.int64)
        self.pcount, self.poff = _overlap(parent, dst)
        self.gcount, self.goff = _overlap(group, src)

    def _exchange(self, buf, sendcounts, sendoff, nrecv, recvcounts, recvoff, widths=None):
        """Counts are rows, `buf` is a vector or block. `widths` gives the columns
        of each sender. Receive offsets and `nrecv` count values."""
        from mpi4py import MPI

        src, dst = self.parent.checked("slice row buffers", lambda: (
            np.ascontiguousarray(buf, dtype=self.dtype), np.empty(nrecv, dtype=self.dtype)))
        width = src.shape[1] if src.ndim == 2 else 1
        widths = np.ones(self.parent.size, dtype=np.int64) if widths is None else widths
        comm, requests = self.parent.comm, []
        for r in range(self.parent.size):
            if recvcounts[r] and widths[r]:
                piece = dst[recvoff[r]:recvoff[r] + recvcounts[r] * widths[r]]
                with row_type(int(widths[r]), dst.itemsize) as kind:
                    requests.append(comm.Irecv([piece, recvcounts[r], kind], r, TAG))
        for r in range(self.parent.size):
            if sendcounts[r] and width:
                piece = src[sendoff[r]:sendoff[r] + sendcounts[r]]
                with row_type(width, src.itemsize) as kind:
                    requests.append(comm.Isend([piece, sendcounts[r], kind], r, TAG))
        MPI.Request.Waitall(requests)
        return dst

    def start(self, v0):
        if v0 is None:
            return None
        return self._exchange(v0, self.pcount, self.poff, self.group.nloc,
                              self.gcount, self.goff)

    def vectors(self, X, records):
        widths = np.array([sum(len(r.eigenvalues) for r in recs) for recs in records],
                          dtype=np.int64)
        col = np.r_[0, np.cumsum(widths)]
        group_of_rank = self.groups.group_of_rank
        width = widths[group_of_rank]
        # Keep incoming blocks contiguous in group order. Individual slice
        # views then need no second redistribution or global vector gather.
        offsets = self.parent.nloc * col[group_of_rank] + self.poff * width
        data = self._exchange(X, self.gcount, self.goff, self.parent.nloc * col[-1],
                              self.pcount, offsets, width)
        out = []
        for g, recs in enumerate(records):
            lo, hi = self.parent.nloc * col[g:g+2]
            panel = data[lo:hi].reshape((self.parent.nloc, widths[g]))
            j = 0
            for rec in recs:
                k = len(rec.eigenvalues)
                out.append(panel[:, j:j+k])
                j += k
        return out


def _unpack(value):
    if isinstance(value, Mapping):
        allowed = {"A", "M", "bsolve", "solve_shift"}
        if "A" not in value or not set(value).issubset(allowed):
            raise ValueError("group_operator must supply A and optionally M, bsolve, solve_shift")
        return dict(value)
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("group_operator tuple must be (A, M)")
        return {"A": value[0], "M": value[1]}
    return {"A": value}


def _group_input(parent, group, sources, factory):
    if factory is not None:
        return parent.checked("group_operator", lambda: _unpack(factory(group)))
    values = {}
    for name, op in zip(("A", "M"), sources):
        if op is not None:
            values[name] = parent.checked(name + ".redistribute", op.redistribute, group)
    return values


def _group_pencil(parent, layout, inputs, rational, shift_tol):
    mass, shift = inputs.get("bsolve"), inputs.get("solve_shift")
    M = inputs.get("M")
    layout.require_same((M is not None, mass is not None, shift is not None), "group capabilities")
    if (M is not None) != parent.generalized:
        raise ValueError("group_operator must preserve the parent mass matrix presence")
    if not rational and shift is not None:
        raise ValueError("solve_shift requires a rational interval method")
    if parent.bsolve_mode == "user" and not rational and mass is None:
        raise ValueError("supply a group bsolve using group_operator")
    A, M = row_pencil(inputs["A"], M, layout, hermitian=parent.dtype.kind == "c")
    dp = RowPencil(A, M, parent.seed)
    if parent.generalized:
        dp.setup_mass(None, mass, None, parent.mass_tol, parent.mass_cap)
    if rational:
        dp.setup_shift(None, shift, shift_tol)
    return dp


def _leader_pencil(groups, parent, root):
    """Send each full CSR once per group, never to a non-leader."""
    import scipy.sparse as sp
    from mpi4py import MPI

    leaders = groups.world.Split(0 if groups.is_leader else MPI.UNDEFINED, groups.rank)
    if not groups.is_leader:
        return None

    def matrix(index):
        arrays = [bcast_array(leaders, getattr(root[index], name) if leaders.rank == 0 else None)
                  for name in ("data", "indices", "indptr")]
        return sp.csr_matrix(tuple(arrays), shape=(parent.n, parent.n), copy=False)

    try:
        return matrix(0), matrix(1) if parent.generalized else None
    finally:
        leaders.Free()


def _explicit_group(parent, layout, root, bsolve, rational, solve_shift, shift_tol):
    """Distribute rows within one group. Its leader owns LU and callbacks."""
    A, M = scatter_pencil(layout, root, parent.generalized)
    dp = RowPencil(A, M, parent.seed)
    dp.row_input = False
    if rational:
        dp.setup_shift(root, solve_shift, shift_tol)
    elif parent.generalized:
        mode = parent.bsolve_mode
        if mode == "user":
            if not layout.comm.bcast(callable(bsolve), root=0):
                raise ValueError("supply bsolve on every slice group leader")
            mode = bsolve
        dp.setup_mass(root, mode, None, parent.mass_tol, parent.mass_cap)
    return dp


def solve_groups(dp, sources, factory, count, algorithm, info, density, v0, verbose,
                 shift_tol, solve_slices, *, root, bsolve, solve_shift):
    """Run subgroup collectives, then propagate errors before the next parent phase."""
    owner = dp.layout
    groups = Layout(dp.comm, count, len(info["slices"]) - 1)
    try:
        group = owner.checked("slice group layout", RowLayout.from_global_size,
                              dp.n, groups.group)
        exchange = _Exchange(owner, group, groups, dp.dtype)
        x0 = exchange.start(v0)
        if dp.row_input:
            inputs = _group_input(owner, group, sources, factory)
        else:
            inputs = owner.checked("slice group leaders", _leader_pencil, groups, dp, root)
        rational = algorithm.method.startswith("R")

        def work():
            if dp.row_input:
                local = _group_pencil(dp, group, inputs, rational, shift_tol)
            else:
                local = _explicit_group(dp, group, inputs, bsolve, rational, solve_shift, shift_tol)
            recs, vecs = solve_slices(local, groups.my_slices, algorithm, info, density,
                                       x0, verbose)
            meta = dict(records=recs, matvecs=local.matvecs, solves=local.solves,
                        bsolve=local.bsolve_mode, **local.stats)
            if rational:
                meta["shift_solver"] = local.shift_solver.report()
            return meta, np.hstack(vecs)

        meta, X = owner.checked("slice group solve", work)
        result = [m for m in dp.comm.allgather(meta if groups.is_leader else None)
                  if m is not None]
        records = [m.pop("records") for m in result]
        vectors = exchange.vectors(X, records)
        dp.matvecs += sum(m["matvecs"] for m in result)
        dp.solves += sum(m["solves"] for m in result)
        info.update(group_sizes=groups.group_sizes.copy(), working_sizes=groups.group_sizes.copy(),
                    slice_groups=groups.slice_group.copy(), ngroups=count, group_info=result,
                    bsolve=[m["bsolve"] for m in result])
        if rational:
            shifts = [dict(rec, group=i) for i, m in enumerate(result)
                      for rec in m["shift_solver"]["shifts"]]
            application = "group_collective" if dp.row_input else "group_root"
            info["shift_solver"] = dict(result[0]["shift_solver"], shifts=shifts,
                                         application=application)
        return [r for recs in records for r in recs], vectors
    finally:
        groups.free()
