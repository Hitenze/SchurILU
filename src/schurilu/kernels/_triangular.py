"""Sparse row factors with triangular substitutions, over one or several processes."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve_triangular

import schurilu
from ._nystrom import _checked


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
        # Local columns, after those of earlier processes that the rows refer to.
        self.columns, self.G = _checked(self.rows, "triangular sparsity", sparse)
        self.nloc = self.G.shape[0]
        self.previous = len(self.columns) - self.nloc
        if self.rows is not None and halo is None:
            halo = schurilu.distributed._halo.Halo(self.rows, self.columns[:self.previous])
        self.halo = halo

    def local_csr(self):
        return csr_matrix((self.G.data.copy(), self.columns[self.G.indices],
                           self.G.indptr.copy()), shape=(self.nloc, self.n))

    @property
    def factor_bytes(self):
        storage = [self.G.data, self.G.indices, self.G.indptr, self.columns]
        if self.halo is not None:
            storage.append(self.halo.positions)
        return sum(x.nbytes for x in storage)

    @property
    def diagonal(self):
        return self.G.data[self.G.indptr[1:]-1]

    def multiply(self, X, transpose=False):
        rows, halo = self.rows, self.halo
        if rows is None:
            return (self.G.T if transpose else self.G) @ X
        if not X.shape[1]:
            return X.copy()
        width = X.shape[1] * X.itemsize
        halo.reserve(width)
        if not transpose:
            pending, failure = halo.send(X, width)
            _wait(pending)

            def product():
                if failure is not None:
                    raise failure
                return self.G @ np.concatenate((halo.view(X, ghost=True), X))
            return rows.checked("inverse factor", product)

        def contributions():
            Y = self.G.T @ X
            halo.view(X, ghost=True)[...] = Y[:self.previous]
            return Y[self.previous:]
        out = rows.checked("inverse factor transpose", contributions)
        _wait(halo.start(width, reverse=True))

        def add():
            for _, a, b in halo.sends:
                out[halo.positions[a:b]] += halo.view(X, ghost=False)[a:b]
            return out
        return rows.checked("inverse factor transpose", add)

    def substitute(self, B, transpose=False):
        """Solve G X = B or G.T X = B, one process after another."""
        if not B.shape[1]:
            return B.copy()
        rows, halo = self.rows, self.halo

        def solve(rhs):
            if not self.nloc:
                return rhs.copy()
            G = self.G if rows is None else self.G[:, self.previous:]
            result = spsolve_triangular(G.T.tocsr() if transpose else G, rhs, lower=not transpose)
            return np.asarray(result).reshape(rhs.shape)

        if rows is None:
            return solve(B)
        width = B.shape[1] * B.itemsize
        halo.reserve(width)
        ghost, send = halo.view(B, ghost=True), halo.view(B, ghost=False)

        def local():
            if transpose:
                rhs = B.copy()
                for _, a, b in halo.sends:
                    rhs[halo.positions[a:b]] -= send[a:b]
                out = solve(rhs)
                ghost[...] = self.G[:, :self.previous].T @ out
            else:
                out = solve(B - self.G[:, :self.previous] @ ghost)
                np.take(out, halo.positions, axis=0, out=send, mode="clip")
            return out

        # Rows refer to earlier processes only, so each waits for those before
        # it, or for those after it with the transpose. A process that fails
        # still sends, and all of them agree at the end.
        error = out = None
        with schurilu.distributed._messages.row_type(1, width) as kind:
            comm, tag = halo.comm, schurilu.distributed._messages.TAG
            before, after = (send, halo.sends), (ghost, halo.receives)
            if not transpose:
                before, after = after, before
            # Post all receives first. Waiting for them one by one could close a
            # cycle with the sends below.
            buffer, routes = before
            _wait([comm.Irecv([buffer[a:b], b - a, kind], r, tag) for r, a, b in routes])
            try:
                out = local()
            except Exception as exc:
                error = exc
                after[0][...] = 0.
            buffer, routes = after
            for r, a, b in routes:
                comm.Send([buffer[a:b], b - a, kind], r, tag)
        rows.agree(error, "triangular substitution")
        return out


def _wait(pending):
    schurilu.distributed._layout._mpi().Request.Waitall(pending)
