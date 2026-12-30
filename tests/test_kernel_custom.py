import pickle

import numpy as np
import pytest

from schurilu import kernels


def linear(x, y, *, length_scale):
    return (x / length_scale) @ (y / length_scale).T + 1.


def dx(x, y, *, length_scale, axis):
    return np.broadcast_to(y[:, axis] / length_scale**2, (len(x), len(y)))


def dxy(x, y, *, length_scale, axis):
    i, j = axis
    return np.full((len(x), len(y)), float(i == j) / length_scale**2, dtype=x.dtype)


def test_custom_kernel_blocks_partials_and_snapshots():
    x = np.arange(18.).reshape(9, 2)
    y = np.arange(10.).reshape(5, 2)
    derivatives = {"x": dx, "xy": dxy}
    spec = kernels.CustomKernel(linear, symmetric=True, smoothness=2, derivatives=derivatives)
    derivatives.clear()
    assert "x" in spec.derivatives
    spec = pickle.loads(pickle.dumps(spec))
    op = kernels.matrix(x, kind=spec, amplitude=2., noise=.25, length_scale=2., block_size=4)
    k = 4. + x @ x.T + .25*np.eye(len(x))
    np.testing.assert_allclose(op.diag(), k.diagonal())
    np.testing.assert_allclose(op @ np.eye(len(x)), k)
    np.testing.assert_allclose(op.derivative("amplitude") @ np.eye(len(x)), k-.25*np.eye(len(x)))
    np.testing.assert_array_equal(op.derivative("noise") @ np.eye(len(x)), np.eye(len(x)))
    assert op.is_symmetric and "length_scale" not in op.derivative_names
    partial = op.derivative("x", axis=0)
    assert not partial.is_symmetric
    ids = np.array([[1, 0, 1], [3, 4, 2]])
    expected = np.broadcast_to(x[:, 0], k.shape)
    np.testing.assert_allclose(partial.local_blocks(ids),
                               expected[ids[:, :, None], ids[:, None, :]])
    np.testing.assert_allclose(partial.T @ np.eye(len(x)), expected.T)
    np.testing.assert_allclose(op.derivative("xy", axis=(0, 1)).diag(), 0.)
    np.testing.assert_allclose(op.derivative("xy", axis=(0, 0)).diag(), 1.)
    c = kernels.matrix(x, y, kind=spec, length_scale=2., block_size=3)
    np.testing.assert_allclose(c.diag(), (1.+x @ y.T / 4.).diagonal())
    np.testing.assert_allclose(c.T @ np.eye(len(x)), 1. + y @ x.T / 4.)


def test_nonsymmetric_custom_callback_with_reused_output():
    scratch = np.empty((4, 4))

    def difference(x, y, *, length_scale):
        out = scratch[:len(x), :len(y)]
        out[:] = x[:, 0, None] - y[:, 0]
        return out

    spec = kernels.CustomKernel(difference, symmetric=False)
    x = np.arange(9.)
    op = kernels.matrix(x[:, None], kind=spec, block_size=4, amplitude=.5)
    assert not op.is_symmetric
    expected = .25*(x[:, None] - x)
    for k in (op, op.cached(max_bytes=expected.nbytes)):
        np.testing.assert_array_equal(k @ np.eye(len(x)), expected)
        np.testing.assert_array_equal(k.T @ np.eye(len(x)), expected.T)


@pytest.mark.parametrize("kw", [
    dict(symmetric="yes"), dict(symmetric=True, dtypes=[]),
    dict(symmetric=True, dtypes=[np.complex64]), dict(symmetric=True, name=""),
    dict(symmetric=True, engine="gpu"), dict(symmetric=True, derivatives={"noise": linear}),
    dict(symmetric=True, derivatives={"x": dx}), dict(symmetric=True, derivatives={"d": 1}),
])
def test_custom_metadata_checked(kw):
    with pytest.raises((ValueError, TypeError)):
        kernels.CustomKernel(linear, **kw)


def test_custom_callback_checked():
    x = np.ones((5, 2))
    spec = kernels.CustomKernel(linear, symmetric=True)
    with pytest.raises(ValueError, match="engine"):
        kernels.matrix(x, kind=spec, engine="torch")
    with pytest.raises(TypeError, match="support"):
        kernels.matrix(x, kind=spec, dtype=np.float32)
    with pytest.raises(ValueError, match="compile"):
        kernels.matrix(x, kind=spec, compile=True)
    for value, error in [(np.ones(5), ValueError), (np.ones((5, 5), np.float32), TypeError),
                         (np.full((5, 5), np.inf), ValueError)]:
        desc = kernels.CustomKernel(lambda *a, **kw: value, symmetric=True)
        with pytest.raises(error):
            kernels.matrix(x, kind=desc) @ np.ones(len(x))


def test_a_derivative_with_its_own_name_uses_every_tile():
    def value(X, Y, *, length_scale):
        return np.exp(-(X[:, :1] - Y[:, 0])**2)

    def slope(X, Y, *, length_scale):
        delta = X[:, :1] - Y[:, 0]
        return -2 * delta * np.exp(-delta**2)

    spec = kernels.CustomKernel(value, symmetric=True, derivatives={"dx0": slope})
    x = np.random.default_rng(1).normal(size=(30, 2))
    D = kernels.matrix(x, kind=spec, block_size=8).derivative("dx0")
    expected = slope(x, x, length_scale=1.)
    assert not D.is_symmetric
    for op in (D, D.cached(max_bytes=7200)):
        np.testing.assert_allclose(op @ np.eye(30), expected)
        np.testing.assert_allclose(op.T @ np.eye(30), expected.T)
