"""Ensure that local kernel work stays local, even inside collective calls."""

import numpy as np
import pytest

pytest.importorskip("mpi4py")

from schurilu import kernels
from schurilu.distributed import RowLayout
from schurilu.kernels import _distributed


@pytest.mark.parametrize("exchange", ["ring", "allgather"])
def test_owned_block_reuses_symmetric_tiles(exchange):
    rows = RowLayout.from_local_size(5)
    calls = []

    def evaluate(x, y, **kwargs):
        calls.append((len(x), len(y)))
        return x @ y.T

    kind = kernels.CustomKernel(evaluate, symmetric=True)
    x = np.arange(rows.n, dtype=float)[:, None]
    b = np.hstack((x, 1. + x))
    k = kernels.matrix(x[rows.rows], kind=kind, noise=.125, layout=rows,
                       exchange=exchange, block_size=2)
    expected = (x @ (x.T @ b) + .125 * b)[rows.rows]
    # Three local tiles along each axis. Evaluate the lower triangle of
    # the owning block and the complete grid for each remote block.
    count = 6 + (rows.size - 1) * 9
    np.testing.assert_allclose(k @ b[rows.rows], expected)
    assert len(calls) == count
    calls.clear()
    cached = k.cached(max_bytes=rows.nloc * rows.n * k.dtype.itemsize)
    np.testing.assert_allclose(cached.T @ b[rows.rows], expected)
    assert len(calls) == count


def reject(*args, **kwargs):
    raise AssertionError("unexpected exchange of coordinates or RHS rows")


@pytest.mark.parametrize("exchange", ["ring", "allgather"])
@pytest.mark.parametrize("cross", [True, False])
def test_noise_action_avoids_packets(monkeypatch, exchange, cross):
    rows = RowLayout.from_global_size(2)
    cols = RowLayout.from_global_size(7) if cross else rows
    x, y = rows.random(5, 2), cols.random(6, 2) if cross else None
    noise = kernels.matrix(x, y, layout=rows, column_layout=cols if cross else None,
                           exchange=exchange).derivative("noise")
    monkeypatch.setattr(_distributed, "_ring", reject)
    monkeypatch.setattr(_distributed, "_fetch", reject)
    monkeypatch.setattr(RowLayout, "allgather", reject)
    cache = noise.cached(max_bytes=rows.nloc * cols.n * noise.dtype.itemsize)
    expected = np.zeros(noise.shape) if cross else np.eye(rows.n)
    np.testing.assert_array_equal(cache._cache, expected[rows.rows])
    for op in (noise, cache):
        b = (1. + 2.j) * cols.random(7, 3)
        c = rows.random(8)
        fwd, rev = op @ b, op.T @ c
        assert not np.shares_memory(fwd, b)
        np.testing.assert_array_equal(fwd, np.zeros((rows.nloc, 3)) if cross else b)
        np.testing.assert_array_equal(rev, np.zeros(cols.nloc) if cross else c)
        np.testing.assert_array_equal(op.diag(), np.full(rows.nloc, float(not cross)))
        ids = np.asarray([-1, 0, -1])
        block = expected[np.ix_(ids, ids)]
        np.testing.assert_array_equal(op.block(ids, ids), block)
        np.testing.assert_array_equal(op.block(ids, ids, include_noise=False), np.zeros((3, 3)))
        if not cross:
            np.testing.assert_array_equal(op.local_blocks(ids[None], include_noise=True),
                                          block[None])
            np.testing.assert_array_equal(op.local_blocks(ids[None]), np.zeros((1, 3, 3)))


def test_local_neighborhoods_and_one_remote_request(monkeypatch):
    rows = RowLayout.from_local_size(3)
    x = np.arange(rows.n, dtype=float)[:, None]
    k = kernels.matrix(x[rows.rows], layout=rows, noise=.4)
    ref = kernels.matrix(x, noise=.4)
    ids = np.array([[rows.start, rows.stop - 1, rows.start - rows.n]])
    with monkeypatch.context() as m:
        m.setattr(_distributed, "_fetch", reject)
        for op, target in [(k, ref), (k.derivative("x", axis=0), ref.derivative("x", axis=0))]:
            np.testing.assert_allclose(op.local_blocks(ids, include_noise=True),
                                       target.local_blocks(ids, include_noise=True))
    if rows.size > 1:
        if rows.rank == 0:
            ids[0, 1] = -1  # Peers still have to send, even with empty requests.
        else:
            ids = ids[:0]
        np.testing.assert_allclose(k.local_blocks(ids), ref.local_blocks(ids))
