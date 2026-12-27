"""Physical likelihood scores, stochastic streams and log-coordinate fitting."""

import numpy as np
import pytest

from schurilu import estimators, kernels
from schurilu.gp._common import options
from schurilu.gp._training import objective, train


def systems(K):
    return (K,)


def problem():
    rng = np.random.default_rng(137)
    X = rng.normal(size=(8, 2))
    y = np.cos(X[:, :1]*1.7)
    K = kernels.matrix(X, length_scale=[.65, .95], amplitude=1.1, noise=.22)
    return K, X, y


def dense_score(X, y, values):
    length, amp, noise = values[:2], values[2], values[3]
    d = (X[:, None] - X[None, :])/length
    A = amp**2*np.exp(-.5*np.sum(d*d, axis=2)) + noise*np.eye(len(X))
    return .5*(np.linalg.slogdet(A)[1]+len(X)*np.log(2.*np.pi)+(y*np.linalg.solve(A, y)).sum())


@pytest.mark.parametrize("method", ["slq", "ptss"])
@pytest.mark.parametrize("rank", [None, 4])
def test_basis_scores_match_physical_finite_differences(method, rank):
    K, X, y = problem()
    opts = options(K, rank, None, 1.e-11, 80, 5)
    out = objective(K, y, systems, opts, method=method, probes="basis", m=len(X),
                    control_variate=rank is not None, base=len(X)-1 if method == "ptss" else None)
    assert out.parameters == (("length_scale", 0), ("length_scale", 1), "amplitude", "noise")
    theta = np.array([.65, .95, 1.1, .22])
    np.testing.assert_array_equal(out.values, theta)
    np.testing.assert_allclose(out.loss, dense_score(X, y, theta), atol=1.e-9)
    derivative = []
    for delta in np.eye(4)*1.e-5:
        derivative.append((dense_score(X, y, theta+delta)-dense_score(X, y, theta-delta))/2.e-5)
    np.testing.assert_allclose(out.gradient, derivative, rtol=1.e-7, atol=1.e-8)
    if method == "ptss":
        np.testing.assert_array_equal(out.info["depths"], [len(X)])
    else:
        assert out.info["max_relative_residual"] <= opts.tol


def test_correlated_class_probes_and_standard_errors():
    K, _, y = problem()
    opts = options(K, None, None, 1.e-10, 50, 33)
    a = objective(K, y, systems, opts, probes=9, m=7)
    both = objective(K, np.hstack((y, y)), lambda K: (K, K), opts, probes=9, m=7)
    np.testing.assert_allclose(both.loss, 2.*a.loss)
    np.testing.assert_allclose(both.gradient, 2.*a.gradient)
    for key in ("loss_stderr", "gradient_stderr"):
        np.testing.assert_allclose(both.info[key], 2.*a.info[key])


def test_random_depth_replay():
    K, _, y = problem()
    opts = options(K, None, None, 1.e-10, 50, 21)
    partial = [("length_scale", 1), "noise"]
    out = objective(K, y, systems, opts, parameters=partial, method="ptss", probes=4, m=7,
                    base=2, nsamples=5, depth_seed=13)
    ref = estimators.ptss_loss(K, y[:, 0], base=2, maxiter=7, parameters=partial,
                               probes=4, seed=21, nsamples=5, depth_seed=13, tol=opts.tol)
    np.testing.assert_allclose(out.loss, ref.loss)
    np.testing.assert_allclose(out.gradient, ref.gradient)
    np.testing.assert_array_equal(out.info["depths"], ref.plan.depths)


def test_bounded_ard_training_and_final_report():
    K, X, y = problem()
    opts = options(K, 3, None, 1.e-11, 80, 2)
    config = dict(parameters=[("length_scale", 0), "noise"], max_steps=3, probes="basis",
                  bounds={"length_scale": (.5, .8), "noise": (.15, .3)})
    fitted, out = train(K, y, systems, opts, config)
    assert out.iterations <= 3 and out.final.loss < out.initial.loss
    assert .5 <= fitted.length_scale[0] <= .8 and .15 <= fitted.noise <= .3
    np.testing.assert_array_equal(K.length_scale, [.65, .95])
    assert fitted.length_scale[1] == K.length_scale[1] and fitted.amplitude == 1.1
    np.testing.assert_array_equal(out.final.values, [fitted.length_scale[0], fitted.noise])
    theta = np.r_[fitted.length_scale, fitted.amplitude, fitted.noise]
    np.testing.assert_allclose(out.final.loss, dense_score(X, y, theta), atol=1.e-8)
    np.testing.assert_array_equal(out.history[0].values, out.initial.values)
    assert train(K, y, systems, opts, False) == (K, None)


@pytest.mark.parametrize("config", [
    "yes", dict(parameters=[]), dict(parameters=["noise", "noise"]),
    dict(parameters=["x"]), dict(parameters=[("length_scale", 2)]),
    dict(method="exact"), dict(probes=0), dict(batch_size=0), dict(max_steps=0),
    dict(m=0), dict(method="ptss", m=4, base=4), dict(control_variate="yes"),
    dict(bounds={"noise": (.3, .4)}), dict(parameters=["noise"], bounds={"amplitude": (.2, 2.)}),
    dict(unknown=1), dict(nsamples=2),
])
def test_bad_training_options(config):
    K, _, y = problem()
    opts = options(K, None, None, 1.e-8, 100, 2)
    with pytest.raises((ValueError, TypeError)):
        train(K, y, systems, opts, config)


def test_fixed_zero_parameter():
    K, _, y = problem()
    K = K.with_params(noise=0.)
    opts = options(K, None, None, 1.e-8, 100, 2)
    with pytest.raises(ValueError, match="positive"):
        train(K, y, systems, opts, dict(parameters=["noise"]))
    score = objective(K, y, systems, opts, probes="basis", parameters="noise")
    assert score.parameters == ("noise",) and score.values[0] == 0.
