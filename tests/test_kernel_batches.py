"""Neighborhood batching and direct-distance numerical edge cases."""

import numpy as np
import pytest

from schurilu.kernels import _matrix, _radial, matrix


@pytest.mark.parametrize("kind,nu", [("gaussian", None), ("matern32", None),
                                     ("matern52", None), ("matern", 2.1)])
@pytest.mark.parametrize("d,ard", [(1, False), (2, True), (7, False), (7, True)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_neighborhoods_match_cartesian_blocks(kind, nu, d, ard, dtype):
    rng = np.random.default_rng(172)
    x = rng.normal(size=(13, d)).astype(dtype)
    x[5] = x[0]
    ids = rng.integers(-len(x), len(x), size=(11, 4))
    ids[:, 1] = ids[:, 0]
    ids[0, -2:] = 0, 5
    length = np.linspace(.65, 1.2, d) if ard else .91
    k = matrix(x, block_size=8, kind=kind, nu=nu, length_scale=length,
               amplitude=1.3, noise=.125)
    derivatives = [k.derivative("amplitude"), k.derivative("noise"),
                   k.derivative("length_scale", axis=0 if ard else None),
                   k.derivative("x", axis=d-1), k.derivative("xy", axis=(0, d-1))]
    tol = 2.e-5 if dtype == np.float32 else 5.e-13
    for operator in [k] + derivatives:
        for add in (True, False):
            dense = operator.block(slice(None), slice(None), include_noise=add)
            actual = operator.local_blocks(ids, include_noise=add)
            assert actual.dtype == dtype and actual.shape == (len(ids), 4, 4)
            np.testing.assert_allclose(actual, dense[ids[:, :, None], ids[:, None, :]],
                                       atol=tol, rtol=tol)


@pytest.mark.parametrize("kind", ["gaussian", "matern52"])
def test_standardized_euclidean_fallback(monkeypatch, kind):
    monkeypatch.setattr(_radial, "_WEIGHTED", False)
    rng = np.random.default_rng(602)
    x = rng.normal(size=(40, 12)) + 1.e10
    ell = np.linspace(.8, 3., 12)
    ids = rng.integers(0, len(x), size=(5, 28))
    distances = np.hypot.reduce((x[:, None] - x) / ell, axis=-1)
    if kind == "gaussian":
        expected = np.exp(-.5 * distances**2)
    else:
        t = np.sqrt(5.) * distances
        expected = (1 + t + t*t/3) * np.exp(-t)
    k = matrix(x, length_scale=ell, kind=kind)
    np.testing.assert_allclose(k @ np.eye(len(x)), expected, rtol=1.e-12)
    np.testing.assert_allclose(k.local_blocks(ids), expected[ids[:, :, None], ids[:, None, :]],
                               rtol=1.e-12)


def test_small_distance_directions_survive_underflow():
    # The unscaled square rounds to zero. A fast distance must still retain
    # the direction in the derivative of this high-amplitude kernel.
    x = np.array([[1.e-170, 1.], [0., 1.]])
    k = matrix(x, length_scale=[1.e-50, 1.], amplitude=1.e40)
    d = k.derivative("x", axis=0)
    expected = [[0., -1.e10], [1.e10, 0.]]
    np.testing.assert_allclose(d @ np.eye(2), expected)
    np.testing.assert_allclose(d.local_blocks([[0, 1]])[0], expected)
    scalar = matrix(x[:, :1], length_scale=1.e-50, amplitude=1.e100)
    dl = scalar.derivative("length_scale")
    np.testing.assert_allclose(dl @ np.eye(2), [[0., 1.e10], [1.e10, 0.]])


def test_batch_workspace_uses_the_tile_bound(monkeypatch):
    shape_log = []
    evaluate = _matrix.signal

    def record(x, y, *args, **options):
        assert x is y
        shape_log.append(x.shape)
        return evaluate(x, y, *args, **options)

    monkeypatch.setattr(_matrix, "signal", record)
    k = matrix(np.zeros((10, 3)), block_size=8)
    result = k.local_blocks(np.zeros((11, 4), dtype=int))
    np.testing.assert_array_equal(result, 1.)
    assert shape_log == [(4, 4, 3), (4, 4, 3), (3, 4, 3)]
