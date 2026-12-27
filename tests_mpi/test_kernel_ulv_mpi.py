import numpy as np
import pytest
pytest.importorskip("mpi4py")
from schurilu import distributed as dist, kernels


@pytest.mark.parametrize("n,dim", [(1,1), (17, 2), (259, 1)])
def test_distributed_elimination(n, dim, monkeypatch):
    r = dist.RowLayout.from_global_size(n)
    rng = np.random.default_rng(19)
    X = rng.random(size=(n, dim))
    B = rng.normal(size=(n, 2))
    args = dict(leaf_size=12, compression_tol=1.e-7, sample_size=150)
    A = kernels.matrix(X, length_scale=.15, noise=.12, kind="matern52")
    K = kernels.matrix(X[r.rows], layout=r, length_scale=.15, noise=.12, kind="matern52")

    def refuse(*a):
        raise AssertionError("global gather in ULV")
    monkeypatch.setattr(dist.RowLayout, "allgather", refuse)
    full = kernels.hss(A, **args).factorize(shift=.02)
    H = kernels.hss(K, **args)
    P = H.factorize(shift=.02)
    stats = P.storage_stats()
    assert stats["total_eliminated"] == r.sum(stats["local_eliminated"]) == n
    np.testing.assert_allclose(P.logdet(), full.logdet(), atol=2.e-10)
    if r.size > 1 and n > 100:
        assert stats["local_bytes"] < stats["total_bytes"]
        assert stats["root_front"] < n//4
    for b in [B, B[:, 0], B[:, :1], B[:, :0], B*(1.+1j)]:
        y = P.solve(b[r.rows])
        np.testing.assert_allclose(y, full.solve(b)[r.rows], atol=2.e-10)
        np.testing.assert_allclose(P @ y, b[r.rows], atol=3.e-11)
        for inv in [False, True]:
            np.testing.assert_allclose(P.factor(b[r.rows], inverse_transpose=inv),
                                       full.factor(b, inverse_transpose=inv)[r.rows], atol=1.e-10)
    assert r.sum(P.storage_stats()["last_received_bytes"]) == r.sum(
        P.storage_stats()["last_sent_bytes"])
    pre = H.factorize()
    x, info = dist.pcg(K, B[r.rows], M=pre, method="pseudo", tol=1.e-9, maxiter=15)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(K @ x, B[r.rows], atol=3.e-8)


def test_collective_factorization_error():
    r = dist.RowLayout.from_global_size(44)
    H = kernels.hss(kernels.matrix(r.random(1, 2), amplitude=0., layout=r), leaf_size=8)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        H.factorize()
    with pytest.raises(MemoryError, match="max_front"):
        H.factorize(shift=.1, max_front_bytes=0 if r.rank == 0 else None)
    if r.size > 1:
        with pytest.raises(ValueError, match="same"):
            H.factorize(shift=float(r.rank+1))
    np.testing.assert_allclose(H.factorize(shift=.1).solve(H.X), 10.*H.X)


def test_collective_hierarchy_flag_errors():
    rows = dist.RowLayout.from_global_size(3)
    H = kernels.matrix(rows.random(1, 1), layout=rows, storage="hss", noise=.2)
    P = H.factorize()
    flag = np.array([False, True]) if rows.rank == 0 else False
    with pytest.raises(ValueError, match="rank 0"):
        H.block([0], [1], include_noise=flag)
    with pytest.raises(ValueError, match="rank 0"):
        P.factor(H.X, inverse_transpose=flag)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            P.factor(H.X, inverse_transpose=rows.rank == 0)
    np.testing.assert_allclose(H @ P.solve(H.X), H.X)


def test_duplicate_points_across_sibling_owners():
    rows = dist.RowLayout.from_global_size(3)
    X = np.array([[.2], [.2], [.4]])[rows.rows]
    H = kernels.matrix(X, layout=rows, storage="hss", length_scale=.27, leaf_size=2)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        H.factorize()
    P = H.factorize(shift=.01)
    b = np.eye(3)[rows.rows, 0]
    np.testing.assert_allclose(P @ P.solve(b), b, atol=1.e-12)
