"""Row-distributed covariance, cross-covariance and derivative actions."""
import gc
import pickle
import weakref
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import kernels
from schurilu.distributed import RowLayout
from schurilu.kernels import _distributed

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
                       layout=rows, column_layout=None if m is None else cols,
                       exchange=exchange)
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


def test_memory_is_freed_with_the_last_reference():
    rows = RowLayout.from_global_size(12)
    K = kernels.matrix(rows.random(1, 2), layout=rows)
    gc.disable()
    try:
        C = K.with_params(noise=.2).cached(max_bytes=10**6)
        C @ np.ones(rows.nloc)
        dead = weakref.ref(C)
        del C
        assert dead() is None
    finally:
        gc.enable()


def test_failures_do_not_keep_the_matrix_alive():
    rows = RowLayout.from_global_size(4*COMM.size)
    gc.collect()
    gc.disable()
    try:
        K = kernels.matrix(rows.random(3, 2), layout=rows).cached(max_bytes=10**6)
        gone = weakref.ref(K)
        with pytest.raises(ValueError):
            K @ np.full(rows.nloc, np.nan)
        with pytest.raises((IndexError, ValueError)):
            K.block([rows.n], [0])
        del K
        assert gone() is None
    finally:
        gc.enable()


def test_messages_do_not_meet_those_of_the_caller():
    rows = RowLayout.from_global_size(4*COMM.size)
    X = np.random.default_rng(3).random((rows.n, 2))
    K = kernels.matrix(X[rows.rows], layout=rows)
    A = kernels.matrix(X).block(slice(None), slice(None))
    buf = np.zeros(300)
    posted = COMM.Irecv(buf, source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG)
    np.testing.assert_allclose(K @ np.ones(rows.nloc), A.sum(axis=1)[rows.rows])
    np.testing.assert_allclose(K.block([-1, 0], slice(None)), A[[-1, 0]])
    COMM.Send(np.full(300, COMM.rank + 1.), dest=(COMM.rank + 1) % COMM.size, tag=0)
    posted.Wait()
    assert np.all(buf == (COMM.rank - 1) % COMM.size + 1)


@pytest.mark.parametrize("method", ["block", "diag", "local_blocks", "redistribute"])
def test_allocation_failures_reach_all_ranks(monkeypatch, method):
    rows = RowLayout.from_global_size(6)
    cols = RowLayout.from_global_size(5)
    K = kernels.matrix(rows.random(1, 2), layout=rows)
    Z = kernels.matrix(rows.random(1, 2), cols.random(2, 2), layout=rows, column_layout=cols)
    alone = RowLayout.from_global_size(6, comm=MPI.COMM_SELF)
    call = {"block": lambda: K.block(np.arange(6)[::-1], [0, 5]), "diag": Z.diag,
            "local_blocks": lambda: K.local_blocks(np.arange(6)[::-1].reshape(3, 2)),
            "redistribute": lambda: K.redistribute(alone)}[method]

    def values(result):
        return result.X if method == "redistribute" else result
    expected = values(call())

    class Failing:
        """NumPy whose n-th call runs out of memory."""
        def __init__(self, n):
            self.left = n if COMM.rank == 0 else -1

        def __getattr__(self, name):
            value = getattr(np, name)
            if isinstance(value, type) or not callable(value):
                return value

            def call(*args, **kwargs):
                self.left -= 1
                if self.left == -1 and COMM.rank == 0:
                    raise MemoryError("injected")
                return value(*args, **kwargs)
            return call

    for n in range(100):
        with monkeypatch.context() as m:
            fake = Failing(n)
            m.setattr(_distributed, "np", fake)
            failed = False
            try:
                result = call()
            except MemoryError:
                failed = True
        assert COMM.allgather(failed) == [failed]*COMM.size
        if not failed:
            break
        np.testing.assert_array_equal(values(call()), expected)
    assert 0 < n < 99
    np.testing.assert_array_equal(values(result), expected)


def test_column_layout():
    rows, cols = RowLayout.from_global_size(6), RowLayout.from_global_size(5)
    x, y = rows.random(1, 2), cols.random(2, 2)
    with pytest.raises(ValueError, match="missing"):
        kernels.matrix(x, layout=rows, column_layout=cols)
    with pytest.raises(TypeError, match="column_layout"):
        kernels.matrix(x, y, layout=rows, column_layout=5)
    with pytest.raises(ValueError, match="layout"):
        kernels.matrix(x, y, column_layout=cols)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="dtype"):
            kernels.matrix(x.astype(np.float32 if COMM.rank else np.float64), layout=rows)
        alone = RowLayout.from_global_size(5, comm=MPI.COMM_SELF)
        with pytest.raises(ValueError, match="communicator"):
            kernels.matrix(x, y, layout=rows, column_layout=alone)


def test_redistribute_needs_a_partition_of_the_ranks():
    comm = COMM
    L = RowLayout.from_global_size(12)
    K = kernels.matrix(L.random(1, 2), layout=L)
    group = comm.Split(comm.rank // 2)
    new = RowLayout.from_global_size(12, comm=group)
    if comm.rank == 0:    # the group of its neighbor still contains rank 0
        new = RowLayout.from_global_size(12, comm=MPI.COMM_SELF)
    if comm.size == 1:
        assert K.redistribute(new).shape == K.shape
    else:
        with pytest.raises(ValueError, match="split the processes"):
            K.redistribute(new)
    group.Free()


@pytest.mark.parametrize("clone", [deepcopy, lambda a: pickle.loads(pickle.dumps(a))])
def test_copies_stay_read_only(clone):
    L = RowLayout.from_global_size(9)
    K = clone(kernels.matrix(L.random(1, 2), layout=L, length_scale=[.4, .7]))
    assert K.X is K.Y and K.X is K._local.X
    for a in (K.X, K.length_scale):
        with pytest.raises(ValueError):
            a[:1] = 1.
    b = np.ones(L.nloc)
    np.testing.assert_allclose(K @ b, K.cached(max_bytes=10**6) @ b)
    assert not clone(K.cached(max_bytes=10**6))._cache.flags.writeable


@pytest.mark.parametrize("name, symmetric", [("x", False), ("length_scale", True)])
def test_adjoint_keeps_the_symmetry(name, symmetric):
    L = RowLayout.from_global_size(9)
    D = kernels.matrix(L.random(1, 2), layout=L).derivative(name, axis=0 if name == "x" else None)
    assert D.is_symmetric == D.T.is_symmetric == D.H.is_symmetric == D.T.T.is_symmetric == symmetric


@pytest.mark.skipif(COMM.size == 1, reason="needs two processes")
@pytest.mark.parametrize("change", [lambda K: K.cached(max_bytes=10**6), lambda K: K.derivative("noise"),
                                    lambda K: K.with_params(length_scale=.1),
                                    lambda K: K.with_params(length_scale=[.5, .4]),
                                    lambda K: K.with_params(exchange="allgather")])
def test_one_operator_on_all_processes(change):
    # These have other messages or other numbers, and used to wait forever.
    L = RowLayout.from_global_size(9)
    K = kernels.matrix(L.random(1, 2), layout=L, noise=.1)
    other = change(K)
    b = np.ones((L.nloc, 2))
    for a, c in [(K, other), (K.H, other.H)]:
        with pytest.raises(ValueError, match="same on all ranks"):
            (a if L.rank else c) @ b
    assert np.isfinite(K @ b + other @ b).all()


def test_cache_serves_blocks_and_diagonal(monkeypatch):
    L = RowLayout.from_global_size(9)
    K = kernels.matrix(L.random(1, 2), layout=L, noise=.1)
    C = K.cached(max_bytes=10**6)
    assert C.cached(max_bytes=10**6) is C
    if L.rank == 0 and L.nloc:
        with pytest.raises(MemoryError):
            C.cached(max_bytes=1)
    else:
        with pytest.raises((MemoryError, RuntimeError)):
            C.cached(max_bytes=10**6)
    rows, cols = np.arange(L.start, L.stop).repeat(2), [3, 0, 3]
    expected = [K.block(rows, cols), K.block(rows, cols, include_noise=False), K.block([8, 0], cols),
                K.diag()]
    got = [C.block(rows, cols), C.block(rows, cols, include_noise=False), C.block([8, 0], cols),
           C.diag()]
    for a, b in zip(got, expected):
        np.testing.assert_allclose(a, b)
    monkeypatch.setattr(C, "_pair", None)
    np.testing.assert_allclose(C.block(rows, cols), expected[0])


def test_repeated_points_are_fetched_once(monkeypatch):
    from schurilu.kernels import _distributed
    L = RowLayout.from_global_size(9)
    K = kernels.matrix(L.random(1, 2), layout=L)
    seen, fetch = [], _distributed._fetch
    monkeypatch.setattr(_distributed, "_fetch",
                        lambda rows, x, idx: seen.append(len(idx)) or fetch(rows, x, idx))
    np.testing.assert_allclose(K.block([8]*7, [0, 0]), np.full((7, 2), K.block([8], [0])))
    assert seen[:2] == [1, 1]
