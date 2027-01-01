import numpy as np
import pytest
pytest.importorskip("mpi4py")
from schurilu import distributed as dist, kernels


@pytest.mark.parametrize("n", [2, 19])
@pytest.mark.parametrize("mode", ["all", "some"])
def test_coupling_and_factor(n, mode, monkeypatch):
    r = dist.RowLayout.from_global_size(n)
    gen = np.random.default_rng(22)
    X = gen.normal(size=(n, 3))
    B = gen.normal(size=(n, 2))
    full = kernels.matrix(X, noise=.3)
    local = kernels.matrix(X[r.rows], layout=r, noise=.3)
    ids = gen.permutation(n)[:n if mode == "all" else max(1, n//4)]
    options = dict(landmarks=ids, neighbors=4, batch_size=2)
    Q = kernels.AFN(full, **options)

    def fail(*args):
        raise AssertionError("gathered a global vector")
    monkeypatch.setattr(dist.RowLayout, "allgather", fail)
    P = kernels.AFN(local, **options)
    np.testing.assert_allclose(P.G_local.toarray(), Q.G_local.toarray()[r.rows], atol=1.e-12)
    np.testing.assert_allclose(P.logdet(), Q.logdet(), atol=1.e-11)
    for b in [B, B[:, 0], B[:, :1], B[:, :0], B*(1.+2j)]:
        for f in [lambda p, x: p @ x, lambda p, x: p.solve(x),
                  lambda p, x: p.factor(x), lambda p, x: p.factor(x, inverse_transpose=True)]:
            np.testing.assert_allclose(f(P,b[r.rows]), f(Q,b)[r.rows], atol=1.e-11)
    x, info = dist.pcg(local, B[r.rows], M=P, method="pseudo", tol=1.e-10)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(local @ x, B[r.rows], atol=1.e-9)
    Q2 = kernels.AFN(local.with_params(noise=.45), pattern=P.pattern)
    np.testing.assert_allclose(Q2 @ Q2.solve(B[r.rows]), B[r.rows], atol=1.e-11)


def test_invalid_landmarks():
    r = dist.RowLayout.from_global_size(8)
    K = kernels.matrix(r.random(0, 2), layout=r, noise=.1)
    with pytest.raises(ValueError, match="landmarks"):
        kernels.AFN(K, landmarks=[0 if r.rank else 8])
    if r.size > 1:
        with pytest.raises(ValueError, match="same"):
            kernels.AFN(K, landmarks=[r.rank % 8])
