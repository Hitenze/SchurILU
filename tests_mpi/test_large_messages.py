"""Large arrays leave the pickled collectives, whose byte counts are 32-bit.

The limit is lowered to a few kilobytes here.
"""

import pickle

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import eigen, kernels
from schurilu.distributed import RowLayout, RowOperator, _messages

COMM = MPI.COMM_WORLD
LIMIT = 4096


class Limited(MPI.Intracomm):
    """Pickled collectives fail above a limit, as they do at 2 GiB with MPI-3."""

    def _check(self, obj):
        size = len(pickle.dumps(obj))
        if size > 2 * LIMIT:
            raise OverflowError(f"{size} bytes in a pickled collective")

    def Split(self, *args, **kwargs):
        return Limited(super().Split(*args, **kwargs))

    def bcast(self, obj, root=0):
        self._check(obj)
        return super().bcast(obj, root)

    def gather(self, sendobj, root=0):
        self._check(sendobj)
        return super().gather(sendobj, root)

    def scatter(self, sendobj, root=0):
        self._check(sendobj)
        return super().scatter(sendobj, root)

    def allgather(self, sendobj):
        self._check(sendobj)
        return super().allgather(sendobj)

    def alltoall(self, sendobj):
        self._check(sendobj)
        return super().alltoall(sendobj)


@pytest.fixture
def comm(monkeypatch):
    monkeypatch.setattr(_messages, "PIECE", LIMIT)
    return Limited(COMM)


def item(a, b, size):
    x = np.random.default_rng([a, b]).standard_normal((size, 3))
    return {"x": x, "f": np.asfortranarray(x), "strided": x[::2], "empty": x[:0],
            "s": sp.csr_matrix(x), "t": ("name", None, a, b)}


def same(got, want):
    for key in ("x", "f", "strided", "empty"):
        np.testing.assert_array_equal(got[key], want[key])
        assert got[key].flags.writeable
    assert (got["s"] != want["s"]).nnz == 0
    assert got["t"] == want["t"]


@pytest.mark.parametrize("sizes", [(2, 2), (400, 400), (2, 400)])
def test_objects_of_any_size(comm, sizes):
    p, rank = comm.size, comm.rank

    def size(a, b):
        return sizes[(a + b) % 2]
    for b, got in enumerate(_messages.alltoall(comm, [item(rank, b, size(rank, b))
                                                      for b in range(p)])):
        same(got, item(b, rank, size(b, rank)))
    mine = item(rank, 0, size(rank, 0))
    for a, got in enumerate(_messages.allgather(comm, mine)):
        same(got, item(a, 0, size(a, 0)))
    for root in {0, p - 1}:
        got = _messages.gather(comm, mine, root)
        assert (got is None) == (rank != root)
        for a, x in enumerate(got or []):
            same(x, item(a, 0, size(a, 0)))
        parts = [item(9, b, size(9, b)) for b in range(p)] if rank == root else None
        same(_messages.scatter(comm, parts, root), item(9, rank, size(9, rank)))
        same(_messages.bcast(comm, item(8, root, sizes[1]) if rank == root else None, root),
             item(8, root, sizes[1]))
    assert _messages.bcast(comm, None) is None
    assert _messages.alltoall(comm, [None] * p) == [None] * p


def test_bcast_buffer(comm):
    want = np.arange(3000.).reshape(1000, 3)
    x = want.copy() if comm.rank == 0 else np.zeros_like(want)
    _messages.bcast_buffer(comm, x)
    np.testing.assert_array_equal(x, want)
    _messages.bcast_buffer(comm, np.zeros((0, 3)))


def problem(n=240):
    A = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n)).tocsr()
    return A, 2 - 2 * np.cos(np.pi * np.arange(1, n + 1) / (n + 1))


@pytest.mark.parametrize("nslices", [1, 3])
def test_interval_vectors(comm, nslices):
    A, w = problem()
    r = eigen.mpi.evsl(A if comm.rank == 0 else None, None, .5, 2.5, nslices=nslices, comm=comm)
    want = w[(w >= .5) & (w <= 2.5)]
    np.testing.assert_allclose(r.eigenvalues, want, atol=1e-10)
    assert r.eigenvectors.nbytes > 10 * LIMIT
    np.testing.assert_allclose(A @ r.eigenvectors, r.eigenvectors * r.eigenvalues, atol=1e-7)


@pytest.mark.parametrize("ngroups", [1, COMM.size])
def test_row_distributed_interval_vectors(comm, ngroups):
    A, w = problem()
    want = w[(w >= .5) & (w <= 2.5)]

    def local(group):
        rows = RowLayout.from_global_size(A.shape[0], group)
        return RowOperator.from_local_matrix(rows, A[rows.rows])
    r = eigen.mpi.evsl(local(comm), None, .5, 2.5, nslices=max(2, ngroups), ngroups=ngroups,
                       group_operator=(lambda layout: RowOperator.from_local_matrix(
                           layout, A[layout.rows])) if ngroups > 1 else None)
    np.testing.assert_allclose(r.eigenvalues, want, atol=1e-10)


def test_schurcheb(comm):
    A, w = problem()
    r = eigen.mpi.schurcheb(A, None, 0., .3, neig=60, comm=comm)
    np.testing.assert_allclose(r.eigenvalues, w[w <= .3], atol=1e-9)


def test_kernel_operators_and_solves(comm):
    n = 600
    X = np.random.default_rng(0).random((n, 2))
    B = np.random.default_rng(1).standard_normal((n, 40))
    rows = RowLayout.from_global_size(n, comm)
    serial = kernels.matrix(X, noise=.1)
    K = kernels.matrix(X[rows.rows], layout=rows, noise=.1)
    np.testing.assert_allclose(K @ B[rows.rows], (serial @ B)[rows.rows], atol=1e-10)
    for make, options in ((kernels.h2, {}), (kernels.hss, {}),
                          (kernels.nystrom, dict(landmarks=np.arange(0, n, 6))),
                          (kernels.afn, dict(landmarks=np.arange(0, n, 6), neighbors=8))):
        S, D = make(serial, **options), make(K, **options)
        np.testing.assert_allclose(D @ B[rows.rows], (S @ B)[rows.rows], atol=1e-9)
        if hasattr(D, "solve"):
            np.testing.assert_allclose(D.solve(B[rows.rows]), S.solve(B)[rows.rows], atol=1e-8)
