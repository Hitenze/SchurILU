"""Row-distributed covariance, cross-covariance and derivative actions."""
import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import kernels
from schurilu.distributed import RowLayout

COMM = MPI.COMM_WORLD


@pytest.mark.parametrize("n,m", [(13, None), (2, None), (11, 7), (2, 3)])
@pytest.mark.parametrize("exchange", ["ring", "allgather"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_row_products(n, m, exchange, dtype):
    rows = RowLayout.from_global_size(n)
    cols = rows if m is None else RowLayout.from_global_size(m)
    rng = np.random.default_rng(48)
    X = rng.random((n, 2)).astype(dtype)
    X[-1] = X[0]
    Y = None if m is None else rng.random((m, 2)).astype(dtype)
    args = dict(kind="matern32", length_scale=.51, amplitude=2.,
                noise=.13 if Y is None else 0., block_size=3)
    ref = kernels.matrix(X, Y, **args)
    A = kernels.matrix(X[rows.rows], None if Y is None else Y[cols.rows], **args,
                       layout=rows if m is None else (rows, cols), exchange=exchange)
    assert A.shape == ref.shape and A.dtype == ref.dtype and A.cache_bytes == 0
    assert A.X.shape[0] == rows.nloc and A.Y.shape[0] == cols.nloc
    b = rng.normal(size=(cols.n, 3)) + 1j*rng.normal(size=(cols.n, 3))
    c = rng.normal(size=(n, 2)).astype(dtype)
    tol = 2e-5 if dtype == np.float32 else 2e-12
    for op, local in [(A, ref), (A.derivative("noise"), ref.derivative("noise")),
                      (A.derivative("length_scale"), ref.derivative("length_scale")),
                      (A.derivative("amplitude"), ref.derivative("amplitude"))]:
        dense = local.block(slice(None), slice(None))
        np.testing.assert_allclose(op.diag(), dense.diagonal()[rows.rows], atol=tol)
        i, j = [COMM.rank % n, -1, 0, -1], [-1, 0, 0]
        np.testing.assert_allclose(op.block(i, j), dense[np.ix_(i, j)], atol=tol)
        for z in [op, op.cached(max_bytes=rows.nloc * cols.n * A.dtype.itemsize)]:
            np.testing.assert_allclose(z @ b[cols.rows], (dense @ b)[rows.rows], atol=tol)
            np.testing.assert_allclose(z @ b[cols.rows, 0], (dense @ b[:, 0])[rows.rows], atol=tol)
            np.testing.assert_allclose(z.T @ c[rows.rows], (dense.T @ c)[cols.rows], atol=tol)
            assert (z @ b[cols.rows, :0]).shape == (rows.nloc, 0)
    assert A.with_params(length_scale=.23).length_scale == .23


def test_group_redistribution_and_ring_without_global_replica(monkeypatch):
    rows = RowLayout.from_global_size(17)
    points = np.arange(34.).reshape(17, 2) / 20.
    K = kernels.matrix(points[rows.rows], layout=rows, noise=.1, block_size=3)
    ref = kernels.matrix(points, noise=.1)
    def reject(*args):
        raise AssertionError("full vector gathered in ring mode")
    monkeypatch.setattr(RowLayout, "allgather", reject)
    B = np.arange(34.).reshape(17, 2)
    np.testing.assert_allclose(K @ B[rows.rows], (ref @ B)[rows.rows])
    group = COMM.Split(COMM.rank % 2, -COMM.rank)
    try:
        fresh = RowLayout.from_global_size(17, comm=group)
        A = K.redistribute(fresh)
        np.testing.assert_array_equal(A.X, points[fresh.rows])
        np.testing.assert_allclose(A @ B[fresh.rows], (ref @ B)[fresh.rows])
    finally:
        group.Free()


def test_collective_failures_and_recovery():
    rows = RowLayout.from_global_size(COMM.size*3)
    p = rows.random(1, 2)
    with pytest.raises(MemoryError):
        kernels.matrix(p, layout=rows).cached(max_bytes=0 if not COMM.rank else 1000000)
    with pytest.raises(TypeError):
        kernels.matrix(p, layout=rows).cached(max_bytes=None if not COMM.rank else 1000000)
    with pytest.raises(ValueError):
        kernels.matrix(p, layout=rows, noise=-1 if not COMM.rank else 0.)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="same"):
            kernels.matrix(p, layout=rows, noise=COMM.rank)
    A = kernels.matrix(p, layout=rows)
    with pytest.raises(IndexError):
        A.block([0 if COMM.rank else rows.n], [1])


def test_collective_parameter_update_failures():
    rows = RowLayout.from_global_size(3)
    K = kernels.matrix(rows.random(1, 2), layout=rows)
    b = rows.random(2)
    expected = K @ b
    for changes, error in [({"layout": rows}, TypeError), ({"X": K.X}, TypeError),
                           ({"kind": np.array(["matern", "matern32"])}, ValueError)]:
        with pytest.raises(error, match="rank 0"):
            K.with_params(**(changes if not rows.rank else {}))
    with pytest.raises(ValueError, match="derivative"):
        K.derivative(None)
    d = K.derivative("noise")
    with pytest.raises(ValueError, match="higher"):
        d.derivative("noise")
    np.testing.assert_allclose(K.with_params(noise=.25) @ b, expected + .25*b)
    np.testing.assert_array_equal(d.with_params(noise=.25) @ b, b)


@pytest.mark.parametrize("exchange", ["ring", "allgather"])
@pytest.mark.parametrize("remote", [False, True])
def test_tile_failure_and_recovery(monkeypatch, exchange, remote):
    if remote and COMM.size == 1:
        pytest.skip("no remote tile on one rank")
    rows = RowLayout.from_global_size(COMM.size*3)
    A = kernels.matrix(rows.random(1, 2), layout=rows, exchange=exchange)
    b = np.ones(rows.nloc)
    expected = A @ b
    # Patch the method on the class so the local parameter snapshot remains
    # read-only. An early failure must still forward all outstanding packets.
    owner, method = (A, "_pair") if remote else (A._local, "matmat")
    original = getattr(type(owner), method)

    def fail(self, *args, **kwargs):
        if self is owner and COMM.rank == 0:
            raise ValueError("tile failure")
        return original(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(type(owner), method, fail)
        with pytest.raises(ValueError, match="tile failure"):
            A @ b
    np.testing.assert_array_equal(A @ b, expected)
