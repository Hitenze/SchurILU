"""Physical kernel regression and posterior solves against dense references."""

import numpy as np
import pytest

from schurilu import estimators, kernels
from schurilu.gp.regression import GPRegressor, RegressionPrediction, fit_regressor, regression_loss


@pytest.mark.parametrize("rank", [None, 3])
def test_float32_kernel_with_default_score_tolerance(rank):
    X = np.linspace(-1., 1., 6, dtype=np.float32)[:, None]
    y = np.sin(X[:, 0]).astype(float)
    K = kernels.matrix(X, length_scale=.26, noise=.31)
    score = regression_loss(K, y, rank=rank, control_variate=rank is not None,
                            probes="basis", maxiter=48)
    assert score.info["max_relative_residual"] <= 1.e-8
    # Use the rounded covariance and derivatives actually represented by K.
    I = np.eye(len(y))
    A = K @ I
    alpha = np.linalg.solve(A, y)
    reference = []
    for name in score.parameters:
        D = K.derivative(name) @ I
        reference.append(.5*(np.trace(np.linalg.solve(A, D)) - alpha @ D @ alpha))
    np.testing.assert_allclose(score.gradient, reference, rtol=1.e-7, atol=1.e-8)


@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("rank", [None, 6])
def test_posterior_with_and_without_noise(kind, rank):
    rng = np.random.default_rng(42)
    X = rng.random((21, 2))
    Z = rng.random((7, 2))
    y = np.sin(4.*X[:, 1])
    scale = np.array([.31, .21])
    K = kernels.matrix(X, kind=kind, amplitude=1.4, length_scale=scale, noise=.1, block_size=5)
    model = fit_regressor(K, y, rank=rank, tol=1.e-11)
    assert isinstance(model, GPRegressor) and model.training is None and model.kernel is K
    assert model.info["relative_residuals"][0] <= 1.e-11
    pred = model.predict(Z, batch_size=3)
    assert isinstance(pred, RegressionPrediction) and pred.info["solves"] == len(Z)
    assert pred.info["batches"] == 3 and pred.info["max_relative_residual"] <= 1.e-11

    def signal(Z):
        r = np.linalg.norm((X[:, None]-Z[None, :])/scale, axis=2)
        if kind == "gaussian":
            return 1.4**2*np.exp(-.5*r**2)
        if kind == "matern32":
            t = np.sqrt(3.)*r
            return 1.4**2*(1.+t)*np.exp(-t)
        t = np.sqrt(5.)*r
        return 1.4**2*(1.+t+t**2/3.)*np.exp(-t)

    A, B = signal(X)+.1*np.eye(len(X)), signal(Z)
    coeff = np.linalg.solve(A, y)
    var = 1.4**2 - np.sum(B*np.linalg.solve(A, B), axis=0)
    np.testing.assert_allclose(model.coefficients, coeff, atol=1.e-9)
    np.testing.assert_allclose(pred.mean, B.T @ coeff, atol=1.e-9)
    np.testing.assert_allclose(pred.variance, var, atol=1.e-9)
    observed = model.predict(Z, include_noise=True)
    np.testing.assert_allclose(observed.variance, var+.1, atol=1.e-9)
    quick = model.predict(Z, variance=False)
    assert quick.variance is None and quick.info["solves"] == 0
    np.testing.assert_allclose(quick.mean, pred.mean, atol=1.e-12)


def test_multiple_outputs_share_prediction_covariance_and_sum_loss(monkeypatch):
    X = np.linspace(-1., 1., 9)[:, None]
    Y = np.column_stack([np.sin(X), np.cos(X), np.zeros(9)])
    Z = np.array([[.3], [.5], [.8]])
    K = kernels.matrix(X, length_scale=.4, noise=.1)
    model = fit_regressor(K, Y, tol=1.e-10)
    pred = model.predict(Z)
    assert pred.mean.shape == (len(Z), 3) and pred.variance.shape == (len(Z),)
    assert pred.info["solves"] == len(Z)
    np.testing.assert_array_equal(pred.mean[:, -1], 0.)
    calls = []
    logdet = estimators.logdet

    def count(*args, **kw):
        calls.append(1)
        return logdet(*args, **kw)

    monkeypatch.setattr(estimators, "logdet", count)
    all_scores = regression_loss(K, Y, probes="basis", tol=1.e-10)
    assert len(calls) == 1
    individual = []
    for j, y in enumerate(Y.T):
        one = fit_regressor(K, y, tol=1.e-10).predict(Z)
        np.testing.assert_allclose(pred.mean[:, j], one.mean, atol=1.e-11)
        np.testing.assert_allclose(pred.variance, one.variance, atol=1.e-11)
        individual.append(regression_loss(K, y, probes="basis", tol=1.e-10))
    np.testing.assert_allclose(all_scores.gradient, sum(item.gradient for item in individual))
    np.testing.assert_allclose(all_scores.loss, sum(item.loss for item in individual))
    assert fit_regressor(K, Y[:, :1]).predict(Z).mean.shape == (len(Z), 1)


@pytest.mark.parametrize("method", ["slq", "ptss"])
def test_optimized_kernel_and_final_rebuild(method):
    X = np.linspace(0., 1., 10)[:, None]
    y = np.sin(7.*X[:, 0])
    K = kernels.matrix(X, length_scale=.55, noise=.2)
    seen = []

    def factory(A):
        seen.append(A.length_scale)
        return kernels.nystrom(A, rank=4, seed=11)

    settings = dict(method=method, parameters="length_scale", bounds={"length_scale": (.1, 1.)},
                    max_steps=3, probes="basis", m=10, control_variate=True)
    if method == "ptss":
        settings.update(base=9)
    model = fit_regressor(K, y, preconditioner=factory, tol=1.e-11, optimize=settings)
    train = model.training
    assert train.final.loss < train.initial.loss and train.iterations <= 3
    assert len(seen) == len(train.history)+1
    assert K.length_scale == .55 and model.kernel.length_scale == seen[-1] == train.final.values[0]
    A = np.exp(-.5*((X-X.T)/seen[-1])**2) + .2*np.eye(len(X))
    weights = np.linalg.solve(A, y)
    np.testing.assert_allclose(model.coefficients, weights, atol=1.e-9)
    loss = .5*(np.linalg.slogdet(A)[1] + y@weights + len(y)*np.log(2.*np.pi))
    np.testing.assert_allclose(train.final.loss, loss, atol=1.e-8)


def test_noiseless_interpolation_and_no_implicit_cache(monkeypatch):
    X = np.linspace(-1., 1., 13)[:, None]
    y = np.sin(3.*X[:, 0])
    K = kernels.matrix(X, length_scale=.15, block_size=3)
    block = kernels.KernelOperator.block

    def bounded(self, rows, cols, **options):
        value = block(self, rows, cols, **options)
        assert value.shape[1] <= 4
        return value

    monkeypatch.setattr(kernels.KernelOperator, "block", bounded)
    model = fit_regressor(K, y, tol=1.e-11)
    pred = model.predict(X, batch_size=4)
    np.testing.assert_allclose(pred.mean, y, atol=1.e-9)
    np.testing.assert_allclose(pred.variance, 0., atol=1.e-9)
    assert pred.info["variance_error_bound"] is None and K.cache_bytes == 0


@pytest.mark.parametrize("datum", [np.ones(4), np.empty((5, 0)), np.zeros((5, 1, 1)),
                                   [0., 1., np.nan, 2., 3.], np.arange(5)+1.j])
def test_invalid_responses(datum):
    K = kernels.matrix(np.arange(5.)[:, None])
    with pytest.raises((ValueError, TypeError)):
        fit_regressor(K, datum)


def test_mean_only_prediction_rejects_overflow():
    linear = kernels.CustomKernel(lambda X, Y, **kw: X @ Y.T, symmetric=True)
    model = fit_regressor(kernels.matrix([[1.]], kind=linear, noise=.25), [1.e200])
    with np.errstate(over="ignore"), pytest.raises(FloatingPointError, match="nonfinite"):
        model.predict([[1.e150]], variance=False)


def test_convergence_and_prediction_options():
    X = np.linspace(-1., 1., 12)[:, None]
    K = kernels.matrix(X, length_scale=.3)
    with pytest.raises(np.linalg.LinAlgError, match="GP PCG"):
        fit_regressor(K, X[:, 0], maxiter=1)
    model = fit_regressor(K, X[:, 0])
    with pytest.raises(ValueError, match="include_noise"):
        model.predict(X, variance=False, include_noise=True)
    with pytest.raises(ValueError, match="batch_size"):
        model.predict(X, batch_size=0)
