import numpy as np
import pytest
pytest.importorskip("mpi4py")
from mpi4py import MPI
from schurilu import distributed as dist, kernels


@pytest.mark.parametrize("n,d", [(1,1), (23,2), (311,1)])
def test_ownership_order_and_transpose(n, d, monkeypatch):
    r = dist.RowLayout.from_global_size(n)
    rng = np.random.default_rng(34)
    X = rng.normal(size=(n, d))
    B = rng.normal(size=(n, 3))
    K = kernels.matrix(X[r.rows], layout=r, noise=.2)
    A = kernels.matrix(X, noise=.2)
    opts = dict(leaf_size=10, compression_tol=1.e-7)

    def refuse(*a):
        raise AssertionError("gathered full vector or points")
    monkeypatch.setattr(dist.RowLayout, "allgather", refuse)
    H = kernels.h2(K, **opts)
    T = kernels.h2(A, **opts)
    for op, ref in [(H, T), (H.derivative("x", axis=0), T.derivative("x", axis=0))]:
        for v in [B, B[:, 0], B+1j*B, B[:, :0]]:
            np.testing.assert_allclose(op @ v[r.rows], (ref @ v)[r.rows], atol=5.e-11)
            np.testing.assert_allclose(op.T @ v[r.rows], (ref.T @ v)[r.rows], atol=5.e-11)
        assert op.check_error() < 1.e-6
        stats = op.storage_stats()
        assert r.sum(stats["local_leaves"]) == stats["total_leaves"]
        assert r.sum(stats["last_received_bytes"]) == r.sum(stats["last_sent_bytes"])
        if n > 100 and r.size > 1:
            assert stats["last_received_bytes"] > 0
            assert stats["local_leaves"] < stats["total_leaves"]
        i = [0, r.rank % n, -1]
        j = ([0, -1] if not r.rank else list(range(n))[::3])
        np.testing.assert_allclose(op.block(i,j,include_noise=False),
                                   ref.block(i,j,include_noise=False), atol=1.e-11)
    assert "distributed" in H.capabilities


def test_subcomm_redistribution_and_budget():
    comm = MPI.COMM_WORLD
    r = dist.RowLayout.from_global_size(60)
    X = np.random.default_rng(131).random((60, 1))
    K = kernels.matrix(X[r.rows], layout=r, noise=.4)
    H = kernels.h2(K, leaf_size=5)
    group = comm.Split(r.rank % 2, -r.rank)
    try:
        s = dist.RowLayout.from_global_size(60, comm=group)
        U = H.redistribute(s)
        np.testing.assert_allclose(U @ X[s.rows], (kernels.matrix(X, noise=.4) @ X)[s.rows],
                                   rtol=1.e-5, atol=1.e-5)
    finally:
        group.Free()
    with pytest.raises(MemoryError):
        H.with_params(max_bytes=H.storage_stats()["local_bytes"]-1 if r.rank == 0 else None)
