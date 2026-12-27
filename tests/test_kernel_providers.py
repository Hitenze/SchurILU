import sys
import numpy as np
import pytest
from schurilu import estimators as est, kernels


@pytest.mark.parametrize("engine", ["scipy", "torch"])
@pytest.mark.parametrize("storage", ["h2", "hss"])
def test_no_ptss_dependency(storage, engine, monkeypatch):
    if engine == "torch":
        pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "ptss", None)
    X = np.random.default_rng(15).normal(size=(101, 2))
    opts = dict(storage=storage, engine=engine, noise=.2, leaf_size=13, compression_tol=1.e-8)
    K = kernels.matrix(X, **opts)
    assert K.check_error() < 1.e-6
    assert K.engine == engine and K.storage == storage
    with pytest.raises(ValueError, match="self-covariance"):
        kernels.matrix(X, X, **opts)
    with pytest.raises(MemoryError):
        kernels.matrix(X, max_bytes=10, **opts)


def test_ulv_whitening_and_direct_factor_logdet():
    X = np.random.default_rng(74).uniform(size=(81, 1))
    H = kernels.matrix(X, noise=.3, storage="hss", compression_tol=1.e-8, leaf_size=8)
    P = H.factorize()
    result = est.logdet(H, P=P, probes=6, m=7)
    np.testing.assert_allclose(result.samples, P.logdet(), atol=1.e-10)
    A = kernels.matrix(X, **dict(noise=.3, storage="h2", leaf_size=8))
    # Removing the noise can expose roundoff or compression errors on a
    # nearly singular signal. Never silently regularize indefinite blocks.
    ids = np.random.default_rng(0).choice(len(X), 7, replace=False)
    W = A.block(ids, ids, include_noise=False)
    if np.linalg.eigvalsh(W)[0] < -1.e-11:
        with pytest.raises(ValueError, match="indefinite"):
            kernels.nystrom(A, landmarks=ids)
    Q = kernels.nystrom(A.source, landmarks=ids)
    R = kernels.nystrom(A, landmarks=ids, jitter=1.e-5)
    assert np.isfinite(Q.logdet()) and np.isfinite(R.logdet())


@pytest.mark.parametrize("storage", ["blocked", "cached", "h2", "hss"])
def test_kernel_snapshot_lifetime(storage):
    x = np.arange(12.)[:, None]
    opts = {"max_bytes": 2048} if storage == "cached" else {}
    K = kernels.matrix(x, noise=.3, storage=storage, **opts)
    before = K @ x
    for key in ["X", "noise", "amplitude", "dtype"]:
        with pytest.raises(AttributeError, match="with_params"):
            setattr(K, key, None)
        with pytest.raises(AttributeError, match="with_params"):
            delattr(K, key)
    np.testing.assert_allclose(K.with_params(noise=.5) @ x, before+.2*x)
    np.testing.assert_allclose(K @ x, before)
    if storage == "hss":
        assert not K.storage_stats()["local_cached_factor_bytes"]
        K.solve(x)
        stats = K.storage_stats()
        assert stats["total_cached_factor_bytes"] == stats["local_cached_factor_bytes"] > 0
        with pytest.raises(ValueError, match="eta"):
            K.with_params(eta=2.)
    if storage in ("h2", "hss"):
        with pytest.raises(TypeError, match="blocked"):
            kernels.h2(K)
