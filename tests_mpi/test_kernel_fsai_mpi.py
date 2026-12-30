import numpy as np
import pytest
pytest.importorskip("mpi4py")

from schurilu import distributed as dist, kernels
from schurilu.kernels import _triangular


@pytest.mark.parametrize("n,k", [(2, 1), (7, 0), (17, 4), (17, 16)])
def test_sparse_exchange_and_substitution(n, k, monkeypatch):
    rows = dist.RowLayout.from_global_size(n)
    rng = np.random.default_rng(567)
    X = rng.normal(size=(n, 2))
    B = rng.normal(size=(n, 3))
    options = dict(noise=.4, amplitude=1.3, length_scale=.8)
    A = kernels.matrix(X, **options)
    K = kernels.matrix(X[rows.rows], layout=rows, **options)
    Q = kernels.fsai(A, neighbors=k, batch_size=3)

    def refuse(*args):
        raise AssertionError("full vector gather in sparse factor")
    monkeypatch.setattr(dist.RowLayout, "allgather", refuse)
    P = kernels.fsai(K, neighbors=k, batch_size=3)
    np.testing.assert_allclose(P.G_local.toarray(), Q.G_local.toarray()[rows.rows], atol=2.e-13)
    np.testing.assert_allclose(P.logdet(), Q.logdet(), atol=1.e-12)
    assert P.remote_columns == len(set(P.G_local.indices[P.G_local.indices < rows.start]))
    for b in [B, B[:, 0], B[:, :1], B*(2-1j), B[:, :0]]:
        for apply in [lambda p, x: p @ x, lambda p, x: p.solve(x), lambda p, x: p.factor(x),
                      lambda p, x: p.factor(x, inverse_transpose=True)]:
            np.testing.assert_allclose(apply(P, b[rows.rows]), apply(Q, b)[rows.rows], atol=2e-12)
    U, info = dist.pcg(K, B[rows.rows], M=P, tol=1.e-9, method="pseudo")
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(K @ U, B[rows.rows], atol=1.e-8)


def test_empty_middle_and_local_failure():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rows = dist.RowLayout.from_local_size(0 if comm.rank == 1 else 4)
    K = kernels.matrix(np.zeros((rows.nloc, 2)), layout=rows)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        kernels.fsai(K, 3, batch_size=1)
    with pytest.raises(ValueError, match="batch_size"):
        kernels.fsai(K, batch_size=0 if rows.rank == 0 else 3)
    P = kernels.fsai(K, 5, jitter=.5)
    B = rows.random(61, 2)
    np.testing.assert_allclose(P.solve(P @ B), B, atol=1.e-11)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            P.factor(B, inverse_transpose=rows.rank == 0)


def test_failures_reach_all_ranks(monkeypatch):
    rows = dist.RowLayout.from_local_size(4)
    K = kernels.matrix(rows.random(1, 2), layout=rows, noise=.1)
    P = kernels.fsai(K, 3)
    B = np.ones((rows.nloc, 2))
    real = _triangular.spsolve_triangular

    def no_room(*args, **kwargs):
        if rows.rank == rows.size - 1:
            raise MemoryError("no room")
        return real(*args, **kwargs)
    expected = P @ B
    with monkeypatch.context() as m:
        m.setattr(_triangular, "spsolve_triangular", no_room)
        for action in (P.factor, P.__matmul__):
            with pytest.raises(MemoryError):
                action(B)
    np.testing.assert_array_equal(P @ B, expected)
    np.testing.assert_allclose(P.solve(expected), B, atol=1e-12)
