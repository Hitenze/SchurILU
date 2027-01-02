"""Independent checks of Gaussian process posterior system primitives."""

import numpy as np
import pytest

from schurilu import kernels
from schurilu.gp._common import options, predict_moments, solve


@pytest.mark.parametrize("rank", [None, 5])
def test_prediction_batches_and_bounds(rank):
    rng = np.random.default_rng(19)
    X = rng.random((19, 2))
    Xnew = rng.random((8, 2))
    Y = rng.standard_normal(19)
    scale = np.array([.3, .7])
    K = kernels.matrix(X, length_scale=scale, noise=.2, block_size=4)
    opts = options(K, rank, None, 1.e-10, 100, 0)
    P = opts.build(K)
    w, report = solve(K, Y, P, opts)
    assert report.iterations > 0 and max(report.relative_residuals) <= opts.tol
    mean, var, info = predict_moments(K, Xnew, [K], w[:, None], P, opts, 3)
    assert info["batches"] == 3 and info["solves"] == len(Xnew)
    assert info["max_relative_residual"] <= opts.tol

    def signal(Z):
        return np.exp(-.5*np.sum(((X[:, None] - Z[None, :])/scale)**2, axis=2))

    A = signal(X) + .2*np.eye(len(X))
    B = signal(Xnew)
    expected = B.T @ np.linalg.solve(A, Y)
    np.testing.assert_allclose(mean[:, 0], expected, atol=1.e-9)
    exact = 1. - (B * np.linalg.solve(A, B)).sum(axis=0)
    assert np.max(np.abs(var[:, 0] - exact)) <= info["variance_error_bound"] + 1.e-13
    _, observed, _ = predict_moments(K, Xnew, [K], w[:, None], P, opts, 1, include_noise=True)
    np.testing.assert_allclose(observed, var+.2, atol=1.e-10)
    quick, omitted, data = predict_moments(K, Xnew, [K], w[:, None], P, opts, 5, False)
    assert omitted is None and data["solves"] == 0
    np.testing.assert_allclose(mean, quick, atol=1.e-12)


def test_gp_inputs_and_stopping():
    X = np.arange(12.)[:, None]
    K = kernels.matrix(X, noise=.1)
    for invalid in [np.eye(12), kernels.matrix(X, X), K.derivative("noise")]:
        with pytest.raises(ValueError, match="self-covariance"):
            options(invalid, None, None, 1.e-6, 100, 0)
    with pytest.raises(ValueError, match="either"):
        options(K, 1, lambda K: None, 1.e-6, 100, 0)
    with pytest.raises(TypeError, match="inverse"):
        options(K, None, lambda K: None, 1.e-6, 100, 0).build(K)
    with pytest.raises(np.linalg.LinAlgError, match="GP PCG"):
        solve(K, X[:, 0], None, options(K, None, None, 1.e-10, 1, 0))
