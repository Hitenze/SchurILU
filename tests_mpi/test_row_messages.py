# SPDX-License-Identifier: LGPL-2.1-only
"""Wide blocks travel in units of rows, so counts stay far below 2**31."""

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu.eigen.mpi._evsl_comm import DistCSR, RowDist
from schurilu.eigen.mpi._schurcheb_comm import Halo, allgather_rows, alltoall_blocks

COMM = MPI.COMM_WORLD
ROWS = 7


class Counted:
    """Communicator that rejects counts above the number of rows in play."""

    def __init__(self, comm, limit):
        self.comm, self.limit, self.used = comm, limit, 0

    def __getattr__(self, name):
        call = getattr(self.comm, name)
        if not name[0].isupper() or name.startswith("Get") or name == "Alltoall":
            return call

        def checked(*args, **kwargs):
            for buf in args:
                if isinstance(buf, np.ndarray):
                    assert buf.size <= self.limit
                elif isinstance(buf, list) and isinstance(buf[-1], MPI.Datatype):
                    counts = np.concatenate([np.ravel(c) for c in buf[1:-1]])
                    assert np.max(counts, initial=0) <= self.limit
                    self.used += 1
            return call(*args, **kwargs)
        return checked


@pytest.mark.parametrize("width", [0, 1, 50])
def test_wide_blocks(width):
    p, rank = COMM.size, COMM.rank
    n = ROWS * p
    comm = Counted(COMM, n)
    X = np.random.default_rng(3).standard_normal((n, width))
    mine = np.arange(rank, n, p)

    owner = np.arange(n) % p
    need = np.flatnonzero(owner != rank)[::-1]
    np.testing.assert_array_equal(Halo(comm, mine, need, owner).exchange(X[mine]), X[need])
    np.testing.assert_array_equal(allgather_rows(comm, mine, X[mine], n), X)

    # Block shapes differ from pair to pair, and some blocks are empty.
    def block(a, b):
        return np.full((a + 1, width * ((a + b) % 3)), a + 10. * b)
    for r, got in enumerate(alltoall_blocks(comm, [block(rank, r) for r in range(p)])):
        np.testing.assert_array_equal(got, block(r, rank))

    rows = RowDist(comm, n)
    np.testing.assert_array_equal(rows.gather(X[rows.rows]), X)
    root = rows.gather_root(X[rows.rows])
    assert (root is None) == (rank != 0)
    np.testing.assert_array_equal(rows.scatter_root(root, X.shape[1:]), X[rows.rows])

    A = sp.random(n, n, .5, random_state=1, format="csr")
    A = (A + A.T).tocsr()
    np.testing.assert_allclose(DistCSR(A, rows, "python") @ X[rows.rows], (A @ X)[rows.rows],
                               rtol=1e-13, atol=1e-13)
    assert (comm.used > 0) == (p > 1)
