import numpy as np
import pytest
pytest.importorskip("mpi4py")

from schurilu import distributed as dist, kernels


@pytest.mark.parametrize("storage", ["h2", "hss"])
def test_compressed_rows(storage):
    r = dist.RowLayout.from_global_size(134)
    local = r.random(98, 2)
    compress = getattr(kernels, storage)
    source = kernels.matrix(local, layout=r, noise=.19)
    K = compress(source, leaf_size=14)
    assert K.layout == r and K.storage == storage
    assert K.check_error() < 1.e-4
    if r.size > 1:
        with pytest.raises(ValueError, match="same"):
            compress(source, leaf_size=14 + r.rank)


@pytest.mark.parametrize("storage", ["blocked", "h2", "hss"])
def test_distributed_parameter_snapshot(storage):
    r = dist.RowLayout.from_global_size(17)
    X = np.arange(17.)[r.rows, None]
    K = kernels.matrix(X, layout=r, noise=.1)
    if storage != "blocked":
        K = getattr(kernels, storage)(K)
    expected = K @ X
    with pytest.raises(AttributeError, match="with_params"):
        K.noise = .4
    np.testing.assert_allclose(K.with_params(noise=.4) @ X, expected+.3*X)
    if storage == "hss":
        K.solve(X)
        data = K.storage_stats()
        assert data["total_cached_factor_bytes"] == r.sum(data["local_cached_factor_bytes"]) > 0
