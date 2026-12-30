"""Large arrays leave the pickled collectives, whose byte counts are 32-bit.

The limit is lowered to a few kilobytes here.
"""

import pickle

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu.distributed import _messages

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


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
@pytest.mark.parametrize("stage", ["packing", "buffers", "contents"])
def test_memory_error_on_one_rank_ends_the_exchange_on_all(comm, monkeypatch, stage):
    p, rank = comm.size, comm.rank
    objects = [item(rank, b, 400) for b in range(p)]

    def full(*args):
        raise MemoryError("full")

    with monkeypatch.context() as patch:
        if rank == p - 1:
            name = {"packing": "_Packed", "buffers": "bytearray", "contents": "_unpack"}[stage]
            patch.setattr(_messages, name, full, raising=False)
        with pytest.raises(MemoryError, match=f"message {stage} failed on rank {p - 1}"):
            _messages.alltoall(comm, objects)
    for b, got in enumerate(_messages.alltoall(comm, objects)):
        same(got, item(b, rank, 400))
