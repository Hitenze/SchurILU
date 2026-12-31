import numpy as np
import pytest
pytest.importorskip("mpi4py")
from schurilu import kernels
from schurilu.distributed import RowLayout


@pytest.mark.parametrize("n", [1, 2, 233])
@pytest.mark.parametrize("metric", ["euclidean", "scaled"])
def test_global_neighbor_ids(n, metric, monkeypatch):
    r = RowLayout.from_global_size(n)
    X = np.round(np.random.default_rng(2).normal(size=(n, 3)))
    opts = dict(length_scale=[.5, 1., 2.])
    A, K = kernels.matrix(X, **opts), kernels.matrix(X[r.rows], layout=r, **opts)
    args = dict(metric=metric, landmarks=np.arange(2, n, 19), neighbors=11)
    expected = kernels.neighbor_pattern(A, **args)

    def refuse(*a):
        raise AssertionError("global coordinate gather")
    monkeypatch.setattr(RowLayout, "allgather", refuse)
    actual = kernels.neighbor_pattern(K, **args)
    np.testing.assert_array_equal(actual.indices, expected.indices[r.rows])
    np.testing.assert_array_equal(actual.counts, expected.counts[r.rows])
    actual.check(K.with_params(noise=.2))


@pytest.mark.parametrize("excluded", [False, True])
def test_neighbor_order_with_remote_outlier(excluded):
    r = RowLayout.from_global_size(13)
    X = np.arange(r.n, dtype=float)[:, None] * 1.e-200
    X[-1] = 1.e200
    K = kernels.matrix(X[r.rows], layout=r)
    landmarks = [r.n - 1] if excluded else []
    pattern = kernels.neighbor_pattern(K, neighbors=1, landmarks=landmarks)
    expected = np.arange(r.start, min(r.stop, r.n - 1)) - 1
    np.testing.assert_array_equal(pattern.indices[:len(expected), 0], expected)


def test_scaled_metric_uses_a_common_origin():
    r = RowLayout.from_global_size(15)
    X = np.column_stack((2.**53 - 64 + np.arange(r.n), np.ones(r.n)))
    K = kernels.matrix(X[r.rows], layout=r, length_scale=[3., 4.])
    pattern = kernels.neighbor_pattern(K, neighbors=1, metric="scaled")
    np.testing.assert_array_equal(pattern.indices[:, 0], np.arange(r.start, r.stop) - 1)


def test_options_and_mismatched_layout():
    r = RowLayout.from_global_size(103)
    K = kernels.matrix(r.random(11, 2), layout=r)
    if r.size > 1:
        with pytest.raises(ValueError, match="same"):
            kernels.neighbor_pattern(K, neighbors=r.rank)
    with pytest.raises(ValueError, match="landmarks"):
        kernels.neighbor_pattern(K, landmarks=[0 if r.rank else -1])
    pat = kernels.neighbor_pattern(K)
    X = K.X.copy()
    if r.rank == 0:
        X[0, 0] += 1
    with pytest.raises(ValueError, match="coordinates"):
        pat.check(kernels.matrix(X, layout=r))
