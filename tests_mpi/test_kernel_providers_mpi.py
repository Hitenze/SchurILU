import numpy as np
import pytest
pytest.importorskip("mpi4py")

from schurilu import distributed as dist, estimators as est, kernels


def test_direct_ptss_requires_local_inputs():
    rows = dist.RowLayout.from_global_size(7)
    x = rows.random(19, 2)
    with pytest.raises(ValueError, match="single process"):
        kernels.matrix(x, layout=rows, engine="ptss")
    with pytest.raises(ValueError, match="single process"):
        kernels.matrix(x, x, layout=(rows, rows), engine="ptss")
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            kernels.matrix(x, layout=rows, engine="ptss" if rows.rank else "scipy")


@pytest.mark.parametrize("storage", ["h2", "hss"])
def test_hierarchy_factory(storage):
    r = dist.RowLayout.from_global_size(134)
    local = r.random(98, 2)
    K = kernels.matrix(local, layout=r, storage=storage, noise=.19, leaf_size=14)
    assert K.layout == r and K.storage == storage
    assert K.check_error() < 1.e-4
    if storage == "hss":
        P = K.factorize()
        result = est.logdet(K, P=P, probes=3, m=4)
        np.testing.assert_allclose(result.samples, P.logdet(), atol=1.e-9)
    with pytest.raises(ValueError, match="process"):
        kernels.matrix(local, layout=r, storage=storage, engine="ptss")
    if r.size > 1:
        with pytest.raises(ValueError, match="same"):
            kernels.matrix(local, layout=r, storage=storage if not r.rank else "blocked")


@pytest.mark.parametrize("storage", ["blocked", "h2", "hss"])
def test_distributed_parameter_snapshot(storage):
    r = dist.RowLayout.from_global_size(17)
    X = np.arange(17.)[r.rows, None]
    K = kernels.matrix(X, layout=r, storage=storage, noise=.1)
    expected = K @ X
    with pytest.raises(AttributeError, match="with_params"):
        K.noise = .4
    np.testing.assert_allclose(K.with_params(noise=.4) @ X, expected+.3*X)
    if storage == "hss":
        K.solve(X)
        data = K.storage_stats()
        assert data["total_cached_factor_bytes"] == r.sum(data["local_cached_factor_bytes"]) > 0
