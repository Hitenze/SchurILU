"""Sparse row factors with reusable halo schedules and triangular substitutions."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve_triangular

from schurilu.distributed import _messages
from ._nystrom import _checked


class _Halo:
    """Global IDs in sorted order. Requests in each direction are unique."""

    def __init__(self, rows, ids):
        self.rows, self.ids = rows, ids
        if rows is None:
            return

        def request():
            parts = np.searchsorted(ids, rows.offsets)
            positions = [slice(i, j) for i, j in zip(parts[:-1], parts[1:])]
            return positions, [ids[s] - offset for s, offset in zip(positions, rows.offsets)]
        self.positions, requests = rows.checked("sparse halo requests", request)
        self.supply = _messages.alltoall(rows.comm, requests)

    def pull(self, B):
        rows = self.rows
        if rows is None:
            return B[self.ids]
        values = rows.checked("sparse halo pack", lambda: [B[s] for s in self.supply])
        packets = _messages.alltoall(rows.comm, values)
        return rows.checked("sparse halo unpack", np.concatenate, packets)

    def push(self, B):
        rows = self.rows
        if rows is None:
            return B
        chunks = rows.checked("transpose halo pack", lambda: [B[s] for s in self.positions])
        incoming = _messages.alltoall(rows.comm, chunks)

        def add():
            out = np.zeros((rows.nloc, B.shape[1]), dtype=B.dtype)
            for idx, part in zip(self.supply, incoming):
                out[idx] += part
            return out
        return rows.checked("transpose halo unpack", add)


class _Lower:
    """An embedded residual factor. Eliminated landmarks have unit rows."""

    def __init__(self, pattern, values, *, halo=None, derivative=False):
        self.rows = pattern.layout
        self.n = pattern.n
        self.start = pattern.start

        def sparse():
            idx = pattern.indices
            active = idx >= 0
            excluded = np.flatnonzero(pattern.counts == 0)
            active[excluded, -1] = True
            ids = idx.copy()
            ids[excluded, -1] = self.start + excluded
            data = values.copy()
            data[excluded, -1] = 0. if derivative else 1.
            columns, positions = np.unique(ids[active], return_inverse=True)
            ptr = np.r_[0, np.cumsum(np.sum(active, axis=1))]
            return columns, csr_matrix((data[active], positions, ptr), (len(idx), len(columns)))
        cols, self.G = _checked(self.rows, "triangular sparsity", sparse)
        self.halo = _Halo(self.rows, cols) if halo is None else halo
        self.nloc = self.G.shape[0]
        self.previous = len(cols) - self.nloc

    def local_csr(self):
        return csr_matrix((self.G.data.copy(), self.halo.ids[self.G.indices],
                           self.G.indptr.copy()), shape=(self.nloc, self.n))

    @property
    def factor_bytes(self):
        storage = (self.G.data, self.G.indices, self.G.indptr, self.halo.ids)
        return sum(x.nbytes for x in storage) + sum(
            a.nbytes for a in getattr(self.halo, "supply", ()))

    @property
    def diagonal(self):
        return self.G.data[self.G.indptr[1:]-1]

    def multiply(self, X, transpose=False):
        if transpose:
            product = _checked(self.rows, "inverse factor transpose", lambda: self.G.T @ X)
            return self.halo.push(product)
        rhs = self.halo.pull(X)
        return _checked(self.rows, "inverse factor", lambda: self.G @ rhs)

    def substitute(self, B, transpose=False):
        """Solve G X = B or G.T X = B by ordered row-owner substitutions."""
        if not B.shape[1]:
            return B.copy()
        rows, halo = self.rows, self.halo

        def setup():
            return (self.G[:, self.previous:], self.G[:, :self.previous],
                    np.zeros_like(B), np.zeros((self.previous, B.shape[1]), dtype=B.dtype))
        diagonal, lower, out, earlier = _checked(rows, "substitution workspace", setup)

        def solve(rhs):
            if not self.nloc:
                return rhs.copy()
            tri = diagonal.T.tocsr() if transpose else diagonal
            result = spsolve_triangular(tri, rhs, lower=not transpose)
            return np.asarray(result).reshape(rhs.shape)

        if rows is None:
            return solve(B)
        # In ascending order an owner sends only solved boundary values.
        # In descending order it sends contributions to earlier right-hand sides.
        order = reversed(range(rows.size)) if transpose else range(rows.size)
        for owner in order:
            def packets():
                if rows.rank != owner:
                    return None
                if transpose:
                    out[:] = solve(B - out)
                    terms = lower.T @ out
                    return [terms[s] if j < owner else None
                            for j, s in enumerate(halo.positions)]
                out[:] = solve(B - lower @ earlier)
                return [out[s] if j > owner else None for j, s in enumerate(halo.supply)]
            parts = rows.checked("triangular substitution", packets)
            values = _messages.scatter(rows.comm, parts, owner)
            if transpose and rows.rank < owner:
                out[halo.supply[owner]] += values
            if not transpose and rows.rank > owner:
                earlier[halo.positions[owner]] = values
        return out
