import numpy as np
import pytest

import schurilu as si
from schurilu import kernels


@pytest.mark.parametrize("n,k", [(1, 0), (5, 0), (43, 5), (22, 25)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("engine", ["scipy", "torch"])
def test_rows_and_actions(n, k, dtype, engine):
    if engine == "torch":
        pytest.importorskip("torch")
    rng = np.random.default_rng(17)
    X = rng.random((n, 2)).astype(dtype)
    K = kernels.matrix(X, engine=engine, kind="matern32", noise=.2, length_scale=.21)
    pattern = kernels.neighbor_pattern(K, k)
    P = kernels.fsai(K, pattern=pattern, jitter=.02, batch_size=7)
    assert P.pattern is pattern and P.factor_bytes > 0
    assert P.remote_columns == 0
    G = P.G_local.toarray()
    assert (np.diag(G) > 0.).all()
    H = K.block(slice(None), slice(None)) + .02*np.eye(n)
    tol = 3.e-5 if dtype == np.float32 else 1.e-11
    for i, row in enumerate(pattern.indices):
        ids = row[row >= 0]
        w = np.linalg.solve(H[np.ix_(ids, ids)], np.eye(len(ids))[:, -1])
        np.testing.assert_allclose(G[i, ids], w/np.sqrt(w[-1]), atol=tol)
    F = np.linalg.inv(G)
    np.testing.assert_allclose(P.logdet(), np.linalg.slogdet(F@F.T)[1], atol=tol)
    if k >= n-1:
        np.testing.assert_allclose(F @ F.T, H, atol=tol)
    for B in [X[:, 0], X[:, :1], X, X + 2j*X[::-1], X[:, :0]]:
        for actual, ref in [(P @ B, F @ (F.T @ B)), (P.solve(B), G.T @ (G @ B)),
                            (P.factor(B), F @ B), (P.factor(B, inverse_transpose=True), G.T @ B)]:
            assert actual.shape == B.shape and actual.dtype == B.dtype
            np.testing.assert_allclose(actual, ref, atol=tol)
    g = P.G_local
    g.data[:] = np.nan
    np.testing.assert_allclose(P.G_local.toarray(), G)


def test_pcg_and_reuse():
    X = np.linspace(0., 1., 101)[:, None]
    K = kernels.matrix(X, kind="matern32", length_scale=.13, noise=.05)
    P = kernels.fsai(K, neighbors=8)
    B = np.column_stack([X, np.sin(X[:, 0]), np.ones(len(X))])
    U, info = si.pcg(K, B, method="pseudo", M=P, tol=1.e-10)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(K @ U, B, atol=2.e-9)
    K2 = K.with_params(length_scale=.1, amplitude=1.2, noise=.1)
    again = kernels.fsai(K2, pattern=P.pattern)
    np.testing.assert_allclose(again.solve(B), kernels.fsai(K2, neighbors=8).solve(B))


def test_explicit_stabilization_and_bad_options():
    K = kernels.matrix(np.zeros((8, 2)))
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        kernels.fsai(K, neighbors=5)
    P = kernels.fsai(K, neighbors=5, jitter=.3)
    for args in [dict(jitter=-.1), dict(batch_size=0), dict(pattern=P.pattern, neighbors=4),
                 dict(pattern=kernels.neighbor_pattern(K, landmarks=[0]))]:
        with pytest.raises(ValueError):
            kernels.fsai(K, **args)
    with pytest.raises(ValueError):
        kernels.fsai(K.derivative("length_scale"))
    with pytest.raises(ValueError):
        P.solve(np.full(8, np.nan))


@pytest.mark.parametrize("x", [.1, .3, .5, .77, .8, 1.])
def test_singular_neighborhoods(x):
    # Rounding can leave a tiny positive pivot.
    k = kernels.matrix(np.array([[0.], [x], [x]]))
    with pytest.raises(np.linalg.LinAlgError):
        kernels.fsai(k, 2)
    with pytest.raises(np.linalg.LinAlgError):
        kernels.AFN(k, landmarks=[0, 1, 2])
    p = kernels.fsai(k.with_params(noise=1e-13), 2)
    b = np.ones(3)
    np.testing.assert_allclose(p @ p.solve(b), b, atol=1e-2)
