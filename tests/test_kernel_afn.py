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
    P = kernels.AFN(K, neighbors=k, landmarks=ids, batch_size=5, jitter=.03)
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
    P = kernels.AFN(K, rank=16, seed=123, neighbors=12)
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
    R = kernels.AFN(Q, pattern=P.pattern, batch_size=18)
    assert R.pattern is P.pattern
    np.testing.assert_allclose(R.solve(b), kernels.AFN(
        Q, neighbors=12, landmarks=P.landmarks).solve(b), atol=1.e-12)


def test_bad_options():
    K = kernels.matrix(np.zeros((8, 2)))
    with pytest.raises(np.linalg.LinAlgError, match="landmark"):
        kernels.AFN(K, rank=3)
    for kw in [dict(rank=0), dict(rank=9), dict(landmarks=[2, 2]), dict(landmarks=[8]),
               {}, dict(rank=3, landmarks=[1, 2]), dict(pattern=kernels.neighbor_pattern(K))]:
        with pytest.raises(ValueError):
            kernels.AFN(K, **kw)
    P = kernels.AFN(K, rank=3, jitter=.1)
    with pytest.raises(ValueError, match="pattern"):
        kernels.AFN(K, landmarks=P.landmarks[::-1], pattern=P.pattern)


def test_copy_of_a_landmark_without_noise():
    # The Schur complement of the copy is a rounding error of either sign.
    for seed in range(100):
        X = np.random.default_rng(seed).random((40, 2))
        X[-1] = X[28]
        K = kernels.matrix(X, kind="matern32", length_scale=.3)
        ids = [0, 7, 14, 21, 28]
        with pytest.raises(np.linalg.LinAlgError, match="noise or jitter"):
            kernels.AFN(K, landmarks=ids, neighbors=8)
    P = kernels.AFN(K, landmarks=ids, neighbors=8, jitter=1e-10)
    b = np.random.default_rng(1).normal(size=40)
    np.testing.assert_allclose(P @ P.solve(b), b, atol=1e-4)
    # Unused places of the first points stay an identity, whatever the scale.
    Q = kernels.AFN(kernels.matrix(X[:-1], length_scale=.3, amplitude=1e9), landmarks=ids, neighbors=8)
    R = kernels.AFN(kernels.matrix(X[:-1], length_scale=.3), landmarks=ids, neighbors=8)
    np.testing.assert_allclose(1e18 * Q.solve(b[:-1]), R.solve(b[:-1]), rtol=1e-5)


def test_nystrom_when_the_landmarks_suffice():
    rng = np.random.default_rng(5)
    X, b = rng.random((500, 2)), rng.normal(size=500)
    for kind, length, low in [("gaussian", 1., True), ("matern32", 8., True),
                              ("gaussian", .05, False), ("matern32", .2, False)]:
        K = kernels.matrix(X, kind=kind, length_scale=length, noise=1e-2)
        P = kernels.afn(K, 60, seed=3)
        assert isinstance(P, kernels.Nystrom if low else kernels.AFN)
        fixed = kernels.AFN(K, 60, seed=3)
        np.testing.assert_array_equal(P.landmarks, fixed.landmarks)
        steps = []
        for M in (P, fixed):
            norms = []
            _, info = si.pcg(K, b, M=M, tol=1e-8, callback=norms.append)
            assert info == 0
            steps.append(len(norms))
        assert 2*steps[0] <= steps[1] if low else steps[0] == steps[1]
        for bad in (dict(neighbors=-1), dict(metric="x"), dict(batch_size=0), dict(jitter=-1.)):
            with pytest.raises(ValueError):
                kernels.afn(K, 60, **bad)
    K = kernels.matrix(X, length_scale=1., noise=0.)
    assert isinstance(kernels.afn(K, 60, jitter=.1), kernels.AFN)


def test_nystrom_is_judged_at_points_of_its_own():
    # 512 landmarks and the 512 sampled points came from the same random stream.
    x = np.random.default_rng(1).uniform(0., 2000., (1500, 1))
    k = kernels.matrix(x, noise=1e-3)
    assert isinstance(kernels.afn(k, 512), kernels.AFN)


def test_nystrom_keeps_the_jitter():
    # Two landmarks describe coincident points, but not with this jitter.
    k = kernels.matrix(np.zeros((50, 2)), noise=.1)
    assert isinstance(kernels.afn(k, 2, neighbors=4), kernels.Nystrom)
    p = kernels.afn(k, 2, jitter=1., neighbors=4)
    assert isinstance(p, kernels.AFN) and p.jitter == 1.
    k = kernels.matrix(np.random.default_rng(0).random((200, 2)), noise=.1)
    p = kernels.afn(k, 40, jitter=1e-6)
    assert isinstance(p, kernels.Nystrom) and p.jitter == 1e-6
