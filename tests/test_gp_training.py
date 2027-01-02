"""Physical likelihood scores, stochastic streams and log-coordinate fitting."""

import numpy as np
import pytest
from scipy.sparse.linalg import aslinearoperator

from schurilu import gp, kernels
from schurilu.gp._common import options
from schurilu.gp._training import GPObjective, _minimize, objective, train


def systems(K, Y):
    return [(K, Y)]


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


@pytest.mark.parametrize("rank", [None, 4])
def test_basis_scores_match_physical_finite_differences(rank):
    K, X, y = problem()
    opts = options(K, rank, None, 1.e-11, 80, 5)
    out = objective(K, y, systems, opts, dict(probes="basis", m=len(X),
                                              control_variate=rank is not None))
    assert out.parameters == (("length_scale", 0), ("length_scale", 1), "amplitude", "noise")
    theta = np.array([.65, .95, 1.1, .22])
    np.testing.assert_array_equal(out.values, theta)
    np.testing.assert_allclose(out.loss, dense_score(X, y, theta), atol=1.e-9)
    derivative = []
    for delta in np.eye(4)*1.e-5:
        derivative.append((dense_score(X, y, theta+delta)-dense_score(X, y, theta-delta))/2.e-5)
    np.testing.assert_allclose(out.gradient, derivative, rtol=1.e-7, atol=1.e-8)
    assert out.info["max_data_residual"] <= opts.tol


def test_correlated_class_probes_and_standard_errors():
    K, _, y = problem()
    opts = options(K, None, None, 1.e-10, 50, 33)
    a = objective(K, y, systems, opts, dict(probes=9, m=7))
    both = objective(K, y, lambda K, Y: [(K, Y), (K, Y)], opts, dict(probes=9, m=7))
    block = objective(K, np.hstack((y, y)), systems, opts, dict(probes=9, m=7))
    for b in (both, block):
        np.testing.assert_allclose(b.loss, 2.*a.loss)
        np.testing.assert_allclose(b.gradient, 2.*a.gradient)
        for key in ("loss_stderr", "gradient_stderr"):
            np.testing.assert_allclose(b.info[key], 2.*a.info[key])
    assert len(block.info["data_steps"]) == 1    # one solve for both responses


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
    dict(probes=0), dict(batch_size=0), dict(max_steps=0),
    dict(m=0), dict(control_variate="yes"),
    dict(bounds={"noise": (.3, .4)}), dict(parameters=["noise"], bounds={"amplitude": (.2, 2.)}),
    dict(unknown=1),
])
def test_bad_training_options(config):
    K, _, y = problem()
    opts = options(K, None, None, 1.e-8, 100, 2)
    with pytest.raises((ValueError, TypeError)):
        train(K, y, systems, opts, config)


def test_preconditioner_has_to_be_a_function():
    K, _, y = problem()
    for P in (kernels.nystrom(K, rank=3), aslinearoperator(np.eye(len(y)))):
        with pytest.raises(TypeError, match="factory"):
            gp.fit_regressor(K, y, preconditioner=P)
    with pytest.raises(TypeError, match="unknown training options: max_steps"):
        gp.regression_loss(K, y, max_steps=3)


def test_fixed_zero_parameter():
    K, _, y = problem()
    K = K.with_params(noise=0.)
    opts = options(K, None, None, 1.e-8, 100, 2)
    with pytest.raises(ValueError, match="positive"):
        train(K, y, systems, opts, dict(parameters=["noise"]))
    score = objective(K, y, systems, opts, dict(probes="basis", parameters="noise"))
    assert score.parameters == ("noise",) and score.values[0] == 0.


def test_a_failed_trial_shortens_the_step():
    # The line search visits a kernel too ill-conditioned for tol=1e-8.
    rng = np.random.default_rng(0)
    X = rng.random((300, 2))
    T = kernels.matrix(X, length_scale=.2, amplitude=1.5) @ np.eye(300)
    y = np.linalg.cholesky(T + .05*np.eye(300)) @ rng.normal(size=300)
    K = kernels.matrix(X, noise=.5)
    fit = gp.fit_regressor(K, y, rank=40, optimize=dict(control_variate=False))
    training = fit.training
    assert training.converged and training.failures
    values, reason = training.failures[0]
    assert values.shape == (3,) and "PCG" in reason
    np.testing.assert_allclose(training.final.values, [.2, 1.4, .045], rtol=.1)
    assert training.final.loss < training.initial.loss - 200


def test_failure_at_the_start_raises():
    K, X, y = problem()
    with pytest.raises(np.linalg.LinAlgError):
        train(K, y, systems, options(K, 0, None, 1e-12, 1, 0), True)


def test_loss_reports_the_change_over_the_last_steps():
    X = np.random.default_rng(0).random((400, 2))
    K = kernels.matrix(X, length_scale=.2, noise=1e-3)
    y = np.sin(6*X[:, 0])
    few = gp.regression_loss(K, y, rank=0, m=10, maxiter=2000).info["loss_truncation"]
    many = gp.regression_loss(K, y, rank=0, m=100, maxiter=2000).info["loss_truncation"]
    assert few > 10. and many < 1e-2*few


def dense_loss(X, y, length, amplitude, noise):
    A = kernels.matrix(X, length_scale=length, amplitude=amplitude, noise=noise, kind="matern52")
    L = np.linalg.cholesky(A @ np.eye(len(X)))
    z = np.linalg.solve(L, y)
    return .5*(z @ z + len(X)*np.log(2.*np.pi)) + np.log(np.diag(L)).sum()


@pytest.mark.parametrize("options", [{}, {"rank": 50}])
def test_training_reaches_the_optimum(options):
    rng = np.random.default_rng(1)
    X = rng.random((300, 2))
    y = np.sin(3*X[:, 0]) + X[:, 1] + .01*rng.normal(size=300)
    model = gp.fit_regressor(kernels.matrix(X, kind="matern52", noise=.01), y, optimize=True,
                             **options)
    K = model.kernel
    assert model.training.converged and model.training.final.info["control_variate"]
    best = min(dense_loss(X, y, 3.7*s, 2.5*a, 1e-4*t) for s in (.8, 1., 1.25, 1.6)
               for a in (.6, .8, 1., 1.3, 1.7, 2.2) for t in (.8, .9, 1., 1.1))
    assert dense_loss(X, y, K.length_scale, K.amplitude, K.noise) < best + .3


def test_stop_next_to_failed_solves_is_not_convergence():
    rng = np.random.default_rng(0)
    X = rng.random((300, 2))
    y = np.sin(6*X[:, 0]) + .003*rng.normal(size=300)
    K = kernels.matrix(X, length_scale=.5, noise=.1)
    training = gp.fit_regressor(K, y, rank=0, maxiter=60, optimize=True).training
    assert training.failures and not training.converged and "fails" in training.message


def test_parameter_at_a_bound_warns():
    rng = np.random.default_rng(0)
    X = rng.random((60, 2))
    y = np.sin(6*X[:, 0]) + .1*rng.normal(size=60)
    K = kernels.matrix(X, length_scale=.1, noise=.1)
    with pytest.warns(RuntimeWarning, match="bound of length_scale"):
        fit = gp.fit_regressor(K, y, optimize=dict(bounds={"length_scale": (.05, .2)}))
    np.testing.assert_allclose(fit.kernel.length_scale, .2)


def test_training_keeps_the_cache():
    K, _, y = problem()
    K = K.cached(max_bytes=10**6)
    with pytest.warns(RuntimeWarning, match="training did not converge"):
        model = gp.fit_regressor(K, y[:, 0], optimize=dict(max_steps=2))
    assert model.kernel.storage == "cached" and model.kernel.cache_bytes == K.cache_bytes
    assert model.kernel.noise != K.noise


@pytest.mark.parametrize("wrong", [dict(probe=3), dict(bounds={"noise": .1})])
def test_wrong_option_is_named(wrong):
    K, _, y = problem()
    with pytest.raises((TypeError, ValueError), match="probe|noise"):
        gp.fit_regressor(K, y[:, 0], optimize=wrong)


def test_repeated_failure_at_a_bound_is_not_convergence():
    """The minimum is beyond the bound, where each step tries the same value again."""
    def evaluate(v):
        if v[0] > 1.1 - 1e-9:
            raise np.linalg.LinAlgError("no solution")
        u = np.log(v[0])
        return GPObjective(50.*(u - 1.)**2, ("noise",), v, np.array([100.*(u - 1.)/v[0]]), {})

    result = _minimize(np.array([1.]), ((.01, 1.1),), 100, 1e-8, 1e-5, 100, evaluate)
    assert not result.converged and "fails" in result.message


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_end_at_the_accuracy_of_the_estimates_is_convergence(dtype):
    """Rounding or random probes end the line search before the gradient is zero."""
    seed = 1 if dtype == "float32" else 0
    d = 1 if dtype == "float32" else 10
    rng = np.random.default_rng(seed)
    X = rng.random((400, d))
    y = np.sin(6*X[:, 0]) + .1*rng.normal(size=400)
    K = kernels.matrix(X.astype(dtype), length_scale=.5, noise=.1)
    training = gp.fit_regressor(K, y - y.mean(), optimize=True).training
    assert training.converged
    assert abs(training.final.gradient*training.final.values).max() < 1.


def test_float32_length_scale_stays_within_its_bounds():
    X = np.random.default_rng(0).random((60, 1)).astype(np.float32)
    K = kernels.matrix(X, length_scale=[.15], noise=.1)
    for bounds in ((.05, .2), (.1, .3)):
        with pytest.warns(RuntimeWarning, match="length_scale"):
            fit = gp.fit_regressor(K, np.sin(6.*X[:, 0]),
                                   optimize=dict(bounds={"length_scale": bounds}))
        assert bounds[0] <= float(fit.kernel.length_scale[0]) <= bounds[1]


def test_complex_preconditioner_is_rejected():
    K, _, y = problem()
    with pytest.raises(TypeError, match="must be real"):
        gp.regression_loss(K, y, preconditioner=lambda A: aslinearoperator(1j*np.eye(len(y))))


def test_loose_ftol_is_not_called_convergence():
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(150, 2))
    y = np.sin(6*X[:, 0]) + .1*rng.normal(size=150)
    with pytest.warns(RuntimeWarning, match="ftol or gtol is met, a gain of"):
        model = gp.fit_regressor(kernels.matrix(X, noise=.3, length_scale=.1), y,
                                 optimize=dict(ftol=.1))
    assert not model.training.converged and "CONVERGENCE" not in model.training.message
