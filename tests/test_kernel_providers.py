import numpy as np
import pytest
from schurilu import kernels


@pytest.mark.parametrize("engine", ["scipy", "torch"])
@pytest.mark.parametrize("storage", ["h2", "hss"])
def test_compressed_engines(storage, engine):
    if engine == "torch":
        pytest.importorskip("torch")
    X = np.random.default_rng(15).normal(size=(101, 2))
    compress = getattr(kernels, storage)
    source = kernels.matrix(X, engine=engine, noise=.2)
    K = compress(source, leaf_size=13, compression_tol=1.e-8)
    assert K.check_error() < 1.e-6
    assert K.engine == engine and K.storage == storage
    with pytest.raises(ValueError, match="self-covariance"):
        compress(kernels.matrix(X, X, engine=engine))
    with pytest.raises(MemoryError):
        compress(source, max_bytes=10)


def test_nystrom_of_a_compressed_kernel():
    X = np.random.default_rng(74).uniform(size=(81, 1))
    A = kernels.h2(kernels.matrix(X, noise=.3), leaf_size=8)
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
    K = kernels.matrix(x, noise=.3)
    if storage == "cached":
        K = K.cached(max_bytes=2048)
    elif storage != "blocked":
        K = getattr(kernels, storage)(K)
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
