"""Torch evaluation and graph boundaries for joint covariance blocks."""

import numpy as np
import pytest
import torch

from schurilu import kernels
from schurilu.kernels import _torch


@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_direct_joint_torch_tiles(monkeypatch, kind, dtype):
    X = np.random.default_rng(91).normal(size=(13, 2)).astype(dtype)
    X[1] = X[7]
    K = kernels.matrix(X, kind=kind, amplitude=1.3, length_scale=.82,
                       noise=.2, block_size=4, engine="torch")
    i, j = np.array([1, 7, 0, 1, 10])[::-1], np.array([7, -1, 7, 1])
    i.setflags(write=False)
    distance = _torch._distance2
    shapes = []

    def measured(*args):
        out = distance(*args)
        shapes.append(tuple(out.shape))
        return out

    with monkeypatch.context() as m:
        m.setattr(_torch, "_distance2", measured)
        value, partial = K.block_with_derivative(i, j)
    assert shapes == [(4, 4), (1, 4)]
    assert not np.shares_memory(value, partial)
    np.testing.assert_allclose(value, K.block(i, j), rtol=2.e-6)
    np.testing.assert_allclose(partial, K.derivative("length_scale").block(i, j), rtol=2.e-6)
    for op in (K.cached(max_bytes=X.itemsize*len(X)**2),
               kernels.matrix(X, X[:8], engine="torch", kind=kind)):
        v, d = op.block_with_derivative(i, j, include_noise=False)
        np.testing.assert_allclose(v, op.block(i, j, include_noise=False), rtol=2.e-6)
        np.testing.assert_allclose(d, op.derivative("length_scale").block(i, j), rtol=2.e-6)


@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
def test_joint_graph_reuses_tensor_parameters_and_leaves_tails_eager(monkeypatch, kind):
    graphs, calls = [], []

    def compile_stub(fn, **options):
        assert options == {"fullgraph": True, "dynamic": False}
        graphs.append(fn)

        def wrapped(x, y, length, factors):
            calls.append((x.size(-1), y.size(-1)))
            return fn(x, y, length, factors)
        return wrapped

    _torch._evaluator.cache_clear()
    monkeypatch.setattr(torch, "compile", compile_stub)
    try:
        X = np.arange(18.).reshape(-1, 2)/7
        K = kernels.matrix(X, engine="torch", compile=True, kind=kind, block_size=4)
        i, j = [0, -1, 0, 5, 3], slice(None)
        for op in (K, K.with_params(length_scale=.7, amplitude=1.2, noise=.1)):
            v, d = op.block_with_derivative(i, j)
            ref = op.with_params(engine="scipy")
            np.testing.assert_allclose(v, ref.block(i, j), atol=1.e-13)
            np.testing.assert_allclose(d, ref.derivative("length_scale").block(i, j), atol=1.e-13)
        assert len(graphs) == 1 and calls == [(4, 4)]*4
    finally:
        _torch._evaluator.cache_clear()


def test_centered_values_keep_uncentered_partials():
    X = np.zeros((3, 5), dtype=np.float32)
    X[:, 0] = [0., 1., 1.e12]
    K = kernels.matrix(X, engine="torch", direct=False, length_scale=.9)
    assert not K.direct
    i, j = [0, 1], [1, 2]
    value, partial = K.block_with_derivative(i, j)
    np.testing.assert_array_equal(value, K.block(i, j))
    np.testing.assert_array_equal(partial, K.derivative("length_scale").block(i, j))
    assert partial[0, 0] > 0.


def test_only_the_length_partial_receives_the_extra_exponent():
    # The physical coefficient alone overflows FP32, but every entry fits.
    X = np.array([[0.], [1.e-15]], dtype=np.float32)
    K = kernels.matrix(X, engine="torch", length_scale=1.e-10, amplitude=1.e18)
    both = slice(None)
    v, d = K.block_with_derivative(both, both)
    np.testing.assert_array_equal(v, K.block(both, both))
    np.testing.assert_array_equal(d, K.derivative("length_scale").block(both, both))
    assert np.isfinite(d).all() and d[0, 1] > 0.
