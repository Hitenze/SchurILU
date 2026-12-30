import numpy as np
import pytest

import schurilu as si
from schurilu import kernels


def explicit(P, H):
    n = len(H)
    s, t = P.landmarks, np.setdiff1d(np.arange(n), P.landmarks)
    D = H[np.ix_(s, s)]
    E = H[np.ix_(t, s)]
    correction = E @ np.linalg.solve(D, E.T)
    S = H[np.ix_(t, t)] - correction
    G = P.G_local.toarray()[np.ix_(t, t)]
    for j, i in enumerate(t):
        support = P.pattern.indices[i]
        k = np.searchsorted(t, support[support >= 0])
        R = S[np.ix_(k, k)]
        w = np.linalg.solve(R, np.eye(len(k))[:, -1])
        np.testing.assert_allclose(G[j, k], w/np.sqrt(w[-1]), atol=1.e-10)
    out = H.copy()
    if len(t):
        out[np.ix_(t, t)] = correction + np.linalg.inv(G.T @ G)
    return out


@pytest.mark.parametrize("k", [0, 3, 20])
@pytest.mark.parametrize("rank", [1, 5, 17])
@pytest.mark.parametrize("engine", ["scipy", "torch"])
def test_explicit_approximation(k, rank, engine):
    if engine == "torch":
        pytest.importorskip("torch")
    n = 17
    rng = np.random.default_rng(1)
    X = rng.random((n, 3))
    X[4] = X[6]
    K = kernels.matrix(X, kind="matern32", noise=.2, engine=engine, length_scale=.63)
    ids = rng.permutation(n)[:rank]
    P = kernels.afn(K, neighbors=k, landmarks=ids, batch_size=5, jitter=.03)
    np.testing.assert_array_equal(P.landmarks, ids)
    assert P.rank == P.effective_rank == rank
    assert P.factor_bytes >= P.rank**2 * 8
    H = K @ np.eye(n) + .03*np.eye(n)
    M = explicit(P, H)
    if k >= n-rank or rank == n:
        np.testing.assert_allclose(M, H, atol=1.e-12)
    C = P.factor(np.eye(n))
    np.testing.assert_allclose(C @ C.T, M, atol=1.e-12)
    np.testing.assert_allclose(P.logdet(), np.linalg.slogdet(M)[1], atol=1.e-12)
    for B in [X, X[:, 0], X[:, :1], X[:, :0], X + 1j*X[::-1]]:
        np.testing.assert_allclose(P @ B, M @ B, atol=1.e-12)
        np.testing.assert_allclose(P.solve(B), np.linalg.solve(M, B), atol=1.e-12)
        np.testing.assert_allclose(P.factor(B), C @ B, atol=1.e-12)
        np.testing.assert_allclose(P.factor(B, inverse_transpose=True),
                                   np.linalg.solve(C.T, B), atol=1.e-12)


def test_pcg_preconditioning_and_reuse():
    rng = np.random.default_rng(243)
    X = rng.random((205, 2))
    K = kernels.matrix(X, noise=.01, kind="matern32", length_scale=.14)
    P = kernels.afn(K, rank=16, seed=123, neighbors=12)
    b = rng.normal(size=205)
    histories = []
    for pre in (P, None):
        steps = []
        x, info = si.pcg(K, b, M=pre, callback=steps.append, tol=1.e-9)
        assert info == 0
        assert np.linalg.norm(K @ x - b) <= 1.1e-9*np.linalg.norm(b)
        histories.append(len(steps))
    assert histories[0] < histories[1]
    Q = K.with_params(noise=.3)
    R = kernels.afn(Q, pattern=P.pattern, batch_size=18)
    assert R.pattern is P.pattern
    np.testing.assert_allclose(R.solve(b), kernels.afn(
        Q, neighbors=12, landmarks=P.landmarks).solve(b), atol=1.e-12)


def test_bad_options():
    K = kernels.matrix(np.zeros((8, 2)))
    with pytest.raises(np.linalg.LinAlgError, match="landmark"):
        kernels.afn(K, rank=3)
    for kw in [dict(rank=0), dict(rank=9), dict(landmarks=[2, 2]), dict(landmarks=[8]),
               {}, dict(rank=3, landmarks=[1, 2]), dict(pattern=kernels.neighbor_pattern(K))]:
        with pytest.raises(ValueError):
            kernels.afn(K, **kw)
    P = kernels.afn(K, rank=3, jitter=.1)
    with pytest.raises(ValueError, match="pattern"):
        kernels.afn(K, landmarks=P.landmarks[::-1], pattern=P.pattern)
