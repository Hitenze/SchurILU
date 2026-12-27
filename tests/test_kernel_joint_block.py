"""Value and derivative extraction, including fallback and storage semantics."""

import numpy as np
import pytest

from schurilu import kernels
from schurilu.kernels import _radial


def check_pair(K, i, j, name="length_scale", axis=None, noise=True):
    value, partial = K.block_with_derivative(i, j, name, axis=axis, include_noise=noise)
    D = K.derivative(name, axis=axis)
    assert "block_with_derivative" in K.capabilities
    assert "block_with_derivative" not in D.capabilities
    assert not np.shares_memory(value, partial)
    for block, op in [(value, K), (partial, D)]:
        assert block.dtype == K.dtype and block.flags.writeable
        ref = op.block(i, j, include_noise=noise)
        np.testing.assert_allclose(block, ref, rtol=8*np.finfo(K.dtype).eps, atol=0.)
        block.fill(-12.)
        np.testing.assert_array_equal(op.block(i, j, include_noise=noise), ref)


@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_joint_tile_reuses_distance_and_exponential(monkeypatch, kind, dtype):
    X = np.arange(18, dtype=dtype).reshape(-1, 2)/7
    X[5] = X[1]
    X.setflags(write=False)
    K = kernels.matrix(X, kind=kind, length_scale=.82, amplitude=1.35,
                       noise=.7, block_size=3)
    i, j = np.array([1, -1, 5, 1, 7]), np.array([1, 5, 1, 2])
    i.setflags(write=False)
    radius, exp = _radial._radius, np.exp
    distances, exponents = [], []

    def counted_radius(*args, **kwargs):
        out = radius(*args, **kwargs)
        distances.append(out.shape)
        return out

    def counted_exp(x, **kwargs):
        exponents.append(x.shape)
        return exp(x, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(_radial, "_radius", counted_radius)
        m.setattr(_radial.np, "exp", counted_exp)
        value, partial = K.block_with_derivative(i, j)
    assert distances == exponents == [(3, 3), (3, 1), (2, 3), (2, 1)]
    np.testing.assert_allclose(value, K.block(i, j))
    np.testing.assert_allclose(partial, K.derivative("length_scale").block(i, j))
    check_pair(K, i[:2], j[:3], noise=False)
    check_pair(K.cached(max_bytes=X.itemsize*len(X)**2), i, j)
    cross = kernels.matrix(X, X[:4], kind=kind, amplitude=1.35, block_size=3)
    check_pair(cross, slice(None, None, -1), [1, -1, 2, 1])


@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
def test_extreme_scales_and_zero_signal(kind):
    X = np.array([[0.], [1.], [1.e200]])
    K = kernels.matrix(X, kind=kind, length_scale=.7)
    check_pair(K, slice(None), slice(None))
    check_pair(K.with_params(amplitude=0., noise=.1), [2, 1], [0, 1])
    tiny = kernels.matrix(X[:2]*1.e-170, kind=kind, amplitude=1.e-170,
                          length_scale=1.e-170)
    check_pair(tiny, [1, 0], [0, 1])


def test_other_partials_empty_blocks_and_validation():
    X = np.arange(16.).reshape(-1, 2)
    i, j = [0, 1, -1, 1], np.arange(len(X)) % 2 == 1
    K = kernels.matrix(X, noise=.3, block_size=3)
    for op in [K, K.with_params(kind="matern", nu=1.8)]:
        check_pair(op, i, j)
        for name, axis in [("amplitude", None), ("x", 0), ("y", 1), ("xy", [1, 0])]:
            check_pair(op, i, j, name, axis)
        for noise in (True, False):
            check_pair(op, i, j, "noise", noise=noise)
    ard = K.with_params(length_scale=[.7, .9])
    check_pair(ard, 1, slice(None), axis=1)
    empty = np.empty(0, dtype=np.intp)
    for a, b in [(empty, j), (i, empty), (empty, empty)]:
        check_pair(K, a, b)
    with pytest.raises(ValueError, match="axis"):
        K.block_with_derivative(i, j, axis=0)
    with pytest.raises(TypeError, match="axis"):
        ard.block_with_derivative(i, j)
    with pytest.raises(IndexError):
        K.block_with_derivative(i, len(X))
    with pytest.raises(ValueError, match="unsupported"):
        K.derivative("noise").block_with_derivative(i, j)


def test_custom_callbacks_can_reuse_one_read_only_buffer():
    scratch = np.empty((4, 4))

    def linear(x, y, *, length_scale):
        block = scratch[:len(x), :len(y)]
        block[:] = (x @ y.T)/length_scale
        block.setflags(write=False)
        return block

    def derivative(x, y, *, length_scale):
        block = scratch[:len(x), :len(y)]
        block[:] = -(x @ y.T)/length_scale**2
        block.setflags(write=False)
        return block

    spec = kernels.CustomKernel(linear, symmetric=True, derivatives={"length_scale": derivative})
    K = kernels.matrix(np.arange(7.)[:, None], kind=spec, noise=.1,
                       length_scale=.6, block_size=4)
    check_pair(K, [3, 5, 1, 0, -1], [2, 1, 3])
    with pytest.raises(ValueError, match="unsupported"):
        K.block_with_derivative([], [], "x", axis=0)
