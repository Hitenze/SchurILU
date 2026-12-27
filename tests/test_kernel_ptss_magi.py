"""Optional MAGI adapter checks using independent ODE trajectories."""

import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from schurilu.kernels.ptss import magi


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("ptss.magi")


def test_lazy_import_and_validation(monkeypatch):
    monkeypatch.setitem(sys.modules, "ptss.magi", None)
    t = np.arange(6.)
    x = np.zeros((6, 2))
    with pytest.raises(ImportError, match="ptss.magi"):
        magi.solve("fhn", t, x)
    with pytest.raises(ValueError, match="strictly increasing"):
        magi.solve("fhn", t[::-1], x)
    with pytest.raises(ValueError, match="times"):
        magi.solve("fhn", t[:, None], x)
    with pytest.raises(ValueError, match="unknown ODE"):
        magi.solve("missing", t, x)
    with pytest.raises(TypeError, match="noise"):
        magi.solve("fhn", t, x, sigma=.1)
    with pytest.raises(ValueError, match="theta_lower"):
        magi.ode_system("bad", n_dims=1, n_params=1, theta_lower=[1.], theta_upper=[.5],
                        f=None, jac_x=None, jac_theta=None)
    for kwargs in (dict(n_samples=0), dict(seed=-1), dict(n_warmup=-1),
                   dict(kind="matern32"), dict(nu=.25), dict(nu=128.), dict(hmc_step_size=0.),
                   dict(hmc_n_leapfrog=0), dict(hss_blk=-5)):
        with pytest.raises(ValueError):
            magi.solve("fhn", t, x, **kwargs)


def fhn_data(native):
    t = np.linspace(.1, 2.5, 13)
    params = np.array([.18, .24, 2.1])
    f = native.fhn_system().f_ode
    initial = [-.6, .9]

    def rhs(s, y):
        return f(y[:, None], params, np.array([s]))[:, 0]

    x = solve_ivp(rhs, (t[0], t[-1]), initial, t_eval=t).y.T
    obs = x + .02 * np.random.default_rng(37).normal(size=x.shape)
    obs[4, 0] = np.nan
    return t, params, x, obs


@pytest.mark.parametrize("backend,linear,options", [
    ("python", "dense", {}),
    ("cpp", "dense", {}),
    ("cpp", "hss", {}),
    ("python", "hss", dict(hss_build="matrix_free", hss_refinement="never")),
    ("python", "banded", dict(band_size=8)),
])
def test_oscillator_against_raw_ptss(native, backend, linear, options):
    t, theta, x, obs = fhn_data(native)
    before = obs.copy()
    initial = dict(theta_init=theta, x_init=x, amplitude=[1.2, 1.1],
                   length_scale=[.5, .6], noise=.02**2)
    args = dict(n_samples=5, n_warmup=3, hmc_step_size=.002, hmc_n_leapfrog=3,
                seed=227, use_fixed_sigma=True, record_acceptance_trace=True,
                backend=backend, linear_backend=linear, **options)
    actual = magi.solve("fhn", t, obs, kind="matern52", **initial, **args)
    ref = native.MagiSolver(native.fhn_system(), kernel_type=3, **args).solve(
        t, obs.T.copy(), theta_init=theta, x_init=x.T.copy(), phi=np.array([1.2, 1.1]),
        l=np.array([.5, .6]), s=np.full(2, .02**2))
    assert actual.x_samples.shape == (5, len(t), 2)
    assert actual.theta_samples.shape == (5, 3)
    assert actual.noise_samples.shape == (5, 2)
    np.testing.assert_equal(obs, before)
    np.testing.assert_allclose(actual.theta_samples, ref.theta_samples, atol=1e-11)
    np.testing.assert_allclose(actual.x_samples, ref.x_samples.swapaxes(1, 2), atol=1e-11)
    np.testing.assert_allclose(actual.noise_samples, ref.s_samples)
    np.testing.assert_allclose(actual.sigma_samples, ref.sigma_samples)
    np.testing.assert_allclose(actual.log_probs, ref.log_probs)
    np.testing.assert_allclose(actual.x_mean(), ref.x_mean().T)
    np.testing.assert_allclose(actual.theta_mean(), ref.theta_mean())
    np.testing.assert_allclose(actual.x_ci(.1)[0], ref.x_ci(.1)[0].T)
    np.testing.assert_allclose(actual.theta_ci(.1)[1], ref.theta_ci(.1)[1])
    np.testing.assert_allclose(actual.gp_params["l"], ref.gp_params["l"])
    np.testing.assert_array_equal(actual.diagnostics["acceptance_trace"],
                                  ref.diagnostics["acceptance_trace"])
    assert actual.accept_rate == ref.accept_rate


def decay(**changes):
    args = dict(n_dims=1, n_params=1, theta_lower=[.05], theta_upper=[2.],
                f=lambda x, p, t: -p[0] * x,
                jac_x=lambda x, p, t: np.full((len(t), 1, 1), -p[0]),
                jac_theta=lambda x, p, t: -x[:, :, None])
    args.update(changes)
    return magi.ode_system("decay", **args)


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_custom_ode(native, backend):
    t = np.linspace(0., 2., 11)
    x = np.exp(-.6 * t)[:, None]
    system = decay()
    checks = magi.check_gradients(system, t, x, [.6])
    assert checks["jac_x_ok"] and checks["jac_theta_ok"]
    with pytest.raises(ValueError, match="jac_theta"):
        magi.check_gradients(decay(jac_theta=lambda a, b, c: -a), t, x, [.6])
    draws = magi.solve(system, t, x, theta_init=[.6], x_init=x, backend=backend,
                       amplitude=1.2, length_scale=.7, noise=.005, use_fixed_sigma=True,
                       n_samples=4, n_warmup=2, seed=37, hmc_step_size=.001,
                       hmc_n_leapfrog=3, hss_build="matrix_free", hss_refinement="never")
    assert draws.x_samples.shape == (4, 11, 1)
    assert draws.gp_params["kernel_df"] == 2.01
    np.testing.assert_allclose(draws.noise_samples, .005)
    assert np.isfinite(draws.log_probs).all()


def test_validation_of_ode_layout(native):
    t, theta, x, obs = fhn_data(native)
    with pytest.raises(ValueError, match="shape"):
        magi.solve("fhn", t, obs.T)
    with pytest.raises(ValueError, match="observation"):
        magi.solve("fhn", t, np.full_like(x, np.nan))
    with pytest.raises(ValueError, match="finite"):
        magi.solve("fhn", t, x + np.inf)
    for options in (dict(amplitude=[.1]), dict(noise=-1.), dict(length_scale=0.),
                    dict(x_init=x.T), dict(theta_init=theta[:-1]), dict(mu=x),
                    dict(use_fixed_sigma=True)):
        with pytest.raises(ValueError):
            magi.solve("fhn", t, obs, **options)


def test_custom_ode_callback_inputs_survive_cpp_sampler(native):
    t = np.linspace(0., 2., 11)
    x = np.exp(-.6 * t)[:, None]
    retained = {}

    def record(name, func):
        def evaluate(a, p, times):
            args = (a, p, times)
            assert all(v.flags.owndata for v in args)
            retained[name] = (args, tuple(v.copy() for v in args))
            return func(*args)

        return evaluate

    system = decay(f=record("f", lambda a, p, t: -p[0] * a),
                   jac_x=record("jac_x", lambda a, p, t: np.full((len(t), 1, 1), -p[0])),
                   jac_theta=record("jac_theta", lambda a, p, t: -a[:, :, None]))
    magi.solve(system, t, x, theta_init=[.6], x_init=x, backend="cpp", linear_backend="dense",
               amplitude=1.2, length_scale=.7, noise=.005, use_fixed_sigma=True,
               n_samples=3, n_warmup=1, seed=37, hmc_step_size=.001, hmc_n_leapfrog=3)
    assert set(retained) == {"f", "jac_x", "jac_theta"}
    for args, copies in retained.values():
        for actual, expected in zip(args, copies):
            np.testing.assert_array_equal(actual, expected)
