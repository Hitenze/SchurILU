"""Single-process MAGI inference with time-major observations and ODE callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

import numpy as np

from schurilu._params import check_real

from ._common import checked, integer, kernel


_SYSTEMS = {"fhn": "fhn_system", "lotka_volterra": "lotka_volterra_system",
            "hes1_log": "hes1_log_system"}
_FP64 = np.dtype(np.float64)


def _native():
    try:
        return import_module("ptss.magi")
    except (ImportError, OSError) as exc:
        raise ImportError("MAGI requires ptss.magi, ptss_cext and PyTorch") from exc


def _values(value, name, shape, *, missing=False):
    x = np.asarray(value)
    if x.dtype.kind not in "iuf" or x.shape != shape:
        raise ValueError(f"{name} must be a real array of shape {shape}")
    x = np.asarray(x, dtype=np.float64)
    if np.isinf(x).any() or (not missing and np.isnan(x).any()):
        raise ValueError(f"unexpected non-finite values in {name}")
    return x


def _times(times):
    a = np.asarray(times)
    if a.ndim != 1 or len(a) < 2:
        raise ValueError("times must be a vector of at least two time points")
    a = _values(a, "times", a.shape)
    if (a[1:] <= a[:-1]).any():
        raise ValueError("times must be strictly increasing")
    return a.copy()


def _positive(value, name, n):
    if value is None:
        return None
    if np.ndim(value) == 0:
        value = np.full(n, value)
    v = _values(value, name, (n,))
    if (v <= 0.).any():
        raise ValueError(f"{name} must be positive")
    return v.copy()


def _resolve(system):
    if isinstance(system, str):
        if system not in _SYSTEMS:
            raise ValueError(f"unknown ODE, choose one of {tuple(_SYSTEMS)} or an ODESystem")
        return getattr(_native(), _SYSTEMS[system])()
    if not isinstance(system, _native().ODESystem):
        raise TypeError("system must be a built-in name or a ptss.magi.ODESystem")
    return system


def _bounds(values, name, n):
    a = np.asarray(values)
    if a.shape != (n,) or a.dtype.kind not in "iuf" or np.isnan(a).any():
        raise ValueError(f"{name} must be a length-{n} vector without NaNs")
    return a.astype(float)


def ode_system(name, *, n_dims, n_params, f, jac_x, jac_theta, theta_lower,
               theta_upper, x_lower=None, x_upper=None):
    """Create a native ODESystem with callbacks accepting x, theta, times.

    Each call receives independent arrays with a state vector in each row.
    Return shapes (N,D), (N,D,D) and (N,D,P) for f, jac_x and jac_theta
    respectively.
    """
    d = integer(n_dims, "n_dims", 1)
    p = integer(n_params, "n_params", 1)
    lo, hi = _bounds(theta_lower, "theta_lower", p), _bounds(theta_upper, "theta_upper", p)
    if (lo >= hi).any():
        raise ValueError("theta_lower must be less than theta_upper")
    xl = None if x_lower is None else _bounds(x_lower, "x_lower", d)
    xu = None if x_upper is None else _bounds(x_upper, "x_upper", d)
    if xl is not None and xu is not None and (xl >= xu).any():
        raise ValueError("x_lower must be less than x_upper")

    def adapt(callback, key, shape):
        if not callable(callback):
            raise TypeError(f"{key} must be callable")

        def wrapped(x, theta, times):
            # PTSS C++ passes writable, ownerless views over sampler buffers.
            # Callbacks can keep these copies or modify them without affecting HMC.
            value = callback(x.T.copy(), theta.copy(), times.copy())
            z = _values(value, key, (len(times),) + shape)
            return np.ascontiguousarray(np.moveaxis(z, 0, -1))

        return wrapped

    return _native().ODESystem(
        name=name, n_dims=d, n_params=p, f_ode=adapt(f, "f", (d,)),
        jac_x=adapt(jac_x, "jac_x", (d, d)), jac_theta=adapt(jac_theta, "jac_theta", (d, p)),
        theta_lower=lo, theta_upper=hi, x_lower=xl, x_upper=xu)


def check_gradients(system, times, x, theta, *, delta=1e-6, rtol=1e-4):
    """Run PTSS's finite-difference Jacobian check at time-major states."""
    t = _times(times)
    ode = _resolve(system)
    a = _values(x, "x", (len(t), ode.n_dims))
    b = _values(theta, "theta", (ode.n_params,))
    if check_real(delta, "delta") == 0. or check_real(rtol, "rtol") == 0.:
        raise ValueError("delta and rtol must be positive")
    return _native().check_ode_gradients(ode, a.T, b, t, delta=delta, rtol=rtol)


@dataclass(frozen=True)
class MagiResult:
    """Posterior draws in (draw, time, state) order, plus the native result."""

    times: np.ndarray
    theta_samples: np.ndarray
    x_samples: np.ndarray
    noise_samples: np.ndarray
    log_probs: np.ndarray
    accept_rate: float
    native: Any

    @classmethod
    def _from_native(cls, result):
        return cls(result.tvec, result.theta_samples, result.x_samples.swapaxes(1, 2),
                   result.s_samples, result.log_probs, float(result.accept_rate), result)

    @property
    def diagnostics(self):
        return self.native.diagnostics

    @property
    def gp_params(self):
        return self.native.gp_params

    @property
    def sigma_samples(self):
        return self.native.sigma_samples

    def x_mean(self):
        return self.native.x_mean().T

    def theta_mean(self):
        return self.native.theta_mean()

    def x_ci(self, alpha=.05):
        lo, hi = self.native.x_ci(alpha=alpha)
        return lo.T, hi.T

    def theta_ci(self, alpha=.05):
        return self.native.theta_ci(alpha=alpha)


def solve(system, times, observations, *, kind="matern", nu=None, amplitude=None,
          length_scale=None, noise=None, theta_init=None, x_init=None, mu=None, dotmu=None,
          n_samples=2000, n_warmup=500, hmc_n_leapfrog=20, seed=42, backend="python",
          linear_backend="hss", **options):
    """Run PTSS MAGI on (time, state) observations. NaNs mark missing values.

    GP inputs use physical amplitudes, length scales and noise variances.
    Extra options are passed to the installed MagiSolver constructor.
    """
    t = _times(times)
    if kind == "matern32":
        raise ValueError("PTSS MAGI supports gaussian, matern52 and general matern")
    if kind == "matern" and nu is None:
        nu = 2.01  # PTSS MAGI default
    kt = kernel(kind, nu, _FP64)
    if {"phi", "l", "s", "sigma", "kernel_type", "kernel_df", "ode_system"} & options.keys():
        raise TypeError("use system, kind, nu, amplitude, length_scale and noise")
    draws = integer(n_samples, "n_samples", 1)
    warmup = integer(n_warmup, "n_warmup")
    integer(draws + warmup, "total HMC iterations")
    steps = integer(hmc_n_leapfrog, "hmc_n_leapfrog", 1)
    seed = integer(seed, "seed")
    for key in ("n_epoch", "band_size", "hss_blk", "gp_niter_lq", "missing_optimizer_maxiter"):
        if options.get(key) is not None:
            options[key] = integer(options[key], key, 1)
    for key in ("initialization_seed", "gp_afn_rank", "gp_afn_lfil"):
        if options.get(key) is not None:
            options[key] = integer(options[key], key)
    if options.get("hmc_step_size") is not None:
        if check_real(options["hmc_step_size"], "hmc_step_size") == 0.:
            raise ValueError("hmc_step_size must be positive")
    ode = _resolve(system)
    d = integer(ode.n_dims, "n_dims", 1)
    p = integer(ode.n_params, "n_params", 1)
    n = len(t)
    integer(draws * (n * d + p + d), "sample array size")
    obs = _values(observations, "observations", (n, d), missing=True)
    if np.isnan(obs).all():
        raise ValueError("at least one observation is required")
    if (mu is None) != (dotmu is None):
        raise ValueError("mu and dotmu must be supplied together")
    if options.get("use_fixed_sigma") and noise is None:
        raise ValueError("fixed sigma requires a noise variance")
    k = 1 if options.get("use_scalar_sigma") else d
    initial = dict(phi=_positive(amplitude, "amplitude", d),
                   l=_positive(length_scale, "length_scale", d),
                   s=_positive(noise, "noise", k))
    if theta_init is not None:
        initial["theta_init"] = _values(theta_init, "theta_init", (p,)).copy()
    for key, value in (("x_init", x_init), ("mu", mu), ("dotmu", dotmu)):
        if value is not None:
            initial[key] = _values(value, key, (n, d)).T.copy()
    solver = _native().MagiSolver(
        ode, **kt, n_samples=draws, n_warmup=warmup, hmc_n_leapfrog=steps, seed=seed,
        backend=backend, linear_backend=linear_backend, **options)
    result = solver.solve(t, obs.T.copy(), **initial)
    checked(result.theta_samples, (draws, p), _FP64, "theta samples")
    checked(result.x_samples, (draws, d, n), _FP64, "state samples")
    variances = checked(result.s_samples, (draws, k), _FP64, "noise samples")
    checked(result.log_probs, (draws,), _FP64, "log probabilities")
    rate = float(result.accept_rate)
    if not 0. <= rate <= 1. or (variances < 0.).any():
        raise FloatingPointError("PTSS returned invalid noise or acceptance statistics")
    return MagiResult._from_native(result)


def solve_chains(system, times, observations, *, comm, n_chains, seed=42,
                 threads_per_rank=1, gather=False, root=0, **options):
    """Run independent complete MAGI chains on an MPI intracommunicator.

    Each rank supplies identical full inputs. By default each receives a dict
    keyed by its local chain IDs. With gather=True only root receives the full
    dict and other ranks return empty dicts. Additional options go to solve().
    """
    from ._chains import run_chains

    return run_chains(system, times, observations, comm, n_chains, seed,
                      threads_per_rank, gather, root, options)
