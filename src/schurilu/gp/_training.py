"""Shared Gaussian likelihood scores and coordinated hyperparameter fitting."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import minimize

from schurilu import estimators
from schurilu._params import check_int, check_real
from schurilu.estimators._gradient import _partial
from schurilu.estimators._probes import _stderr

from ._common import checked, same, solve, total

_NAMES = ("length_scale", "amplitude", "noise")
# A change of the log likelihood by this much is within the uncertainty of one parameter.
_GAIN = .5


@dataclass(frozen=True)
class GPObjective:
    """One estimate of the negative log likelihood and its physical gradient."""

    loss: float
    parameters: Tuple[Any, ...]
    values: np.ndarray
    gradient: np.ndarray
    info: Dict[str, Any]


@dataclass(frozen=True)
class GPTraining:
    """Optimizer status and all evaluated candidates, including line searches.

    `failures` lists the parameters at which a solve failed, with the reason.
    """

    initial: GPObjective
    final: GPObjective
    history: Tuple[GPObjective, ...]
    iterations: int
    converged: bool
    message: str
    failures: Tuple[Tuple[np.ndarray, str], ...] = ()


def _value(K, key):
    if isinstance(key, tuple):
        return float(K.length_scale[key[1]])
    return float(getattr(K, key))


def _parameters(K, requested, fitting):
    available = tuple(key for key in _NAMES if key in K.derivative_names)
    if requested is None:
        requested = [key for key in available
                     if not fitting or np.all(np.asarray(getattr(K, key)) > 0.)]
    elif isinstance(requested, str):
        requested = [requested]
    elif (isinstance(requested, tuple) and len(requested) == 2
          and requested[0] == "length_scale" and isinstance(requested[1], (int, np.integer))):
        requested = [requested]
    keys = []
    ard = np.ndim(K.length_scale) == 1
    for key in requested:
        if isinstance(key, tuple):
            if len(key) != 2 or key[0] != "length_scale" or not ard or key[0] not in available:
                raise ValueError("axis keys require an ARD length_scale")
            axis = check_int(key[1], "axis")
            if axis >= len(K.length_scale):
                raise ValueError("axis exceeds the number of length scales")
            keys.append(("length_scale", axis))
        elif key not in available:
            raise ValueError(f"unknown or unavailable kernel parameter {key!r}")
        elif key == "length_scale" and ard:
            keys.extend((key, j) for j in range(len(K.length_scale)))
        else:
            keys.append(key)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("supply distinct, nonempty parameters")
    if fitting and any(_value(K, key) <= 0. for key in keys):
        raise ValueError("optimized parameters need positive initial values")
    return tuple(keys)


def _estimate_options(K, fitting, /, *, parameters=None, probes=8, m=None, batch_size=8,
                      control_variate=None, **unknown):
    if unknown:
        raise TypeError(f"unknown training options: {', '.join(sorted(map(str, unknown)))}")
    keys = _parameters(K, parameters, fitting)
    if not isinstance(probes, str) or probes != "basis":
        probes = check_int(probes, "probes", 1)
    width = check_int(batch_size, "batch_size", 1)
    if control_variate is not None and not isinstance(control_variate, bool):
        raise TypeError("control_variate must be a boolean or None")
    m = min(K.shape[0], 30) if m is None else check_int(m, "m", 1)
    return dict(parameters=keys, probes=probes, m=m, batch_size=width,
                control_variate=control_variate)


def _evaluate(K, targets, systems, opts, settings):
    """Sum Gaussian objectives using one set of probes for every latent model."""
    rows = getattr(K, "layout", None)
    keys = settings["parameters"]
    P = opts.build(K)

    def abilities():
        # Without the layout, P can be a part of each process, which has no common determinant.
        factored = (rows is None or getattr(P, "layout", None) is not None) and all(
            callable(getattr(P, f, None)) for f in ("factor", "solve", "logdet"))
        control = settings["control_variate"]
        if control is None:
            control = factored and callable(getattr(P, "derivative", None))
        return factored, control

    factored, control = checked(rows, "GP quadrature preconditioner", abilities)
    same(rows, (factored, control), "GP quadrature preconditioner")
    derivatives = {key: _partial(K, key) for key in keys}
    probes = dict(probes=settings["probes"], seed=opts.seed, batch_size=settings["batch_size"])
    scores = np.zeros(len(keys))
    loss = 0.
    iterations = []
    lanczos_steps = 0
    max_residual = 0.
    trace_samples = None
    tail = 0.
    info = dict(settings, seed=opts.seed, control_variate=control, preconditioned_logdet=factored,
                loss_stderr=np.nan, gradient_stderr=np.full(len(keys), np.nan))
    for A, Y in systems(K, targets):
        X, report = solve(A, Y, P, opts)
        determinant = estimators.logdet(A, m=settings["m"], P=P if factored else None, **probes)
        gradient = estimators.logdet_gradient(
            A, P=P, parameters=keys, derivatives=derivatives, tol=opts.tol,
            maxiter=opts.maxiter, control_variate=control, **probes)
        # The responses of a regression share the determinant.
        k = Y.shape[1]
        data = total(rows, np.asarray([np.vdot(Y, X)] + [np.vdot(X, D @ X)
                                                         for D in derivatives.values()]))
        loss += .5*(k*A.shape[0]*np.log(2.*np.pi) + data[0] + k*determinant.value)
        scores += .5*(k*gradient.value - data[1:])
        tail += .5*k*float(np.mean(determinant.tail))
        iterations.append(report.iterations)
        max_residual = max(max_residual, float(report.relative_residuals.max()))
        lanczos_steps = max(lanczos_steps, int(determinant.steps.max()))
        if determinant.seed is not None and len(determinant.samples) > 1:
            # The same random probes are reused across classes. Sum by
            # probe before estimating uncertainty to include covariance.
            samples = k*np.column_stack((determinant.samples, gradient.samples))
            trace_samples = samples if trace_samples is None else trace_samples + samples
    if not np.isfinite(loss) or not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite GP objective or gradient")
    if trace_samples is not None:
        stderr = .5*_stderr(trace_samples)
        info.update(loss_stderr=float(stderr[0]), gradient_stderr=stderr[1:])
    info.update(loss_truncation=abs(tail), data_steps=tuple(iterations),
                max_lanczos_steps=lanczos_steps, max_data_residual=max_residual)
    return GPObjective(float(loss), keys, np.asarray([_value(K, k) for k in keys]), scores, info)


def objective(K, targets, systems, opts, estimate):
    rows = getattr(K, "layout", None)
    settings = checked(rows, "GP estimator options",
                       lambda: _estimate_options(K, False, **estimate))
    same(rows, settings, "GP estimator options")
    return _evaluate(K, targets, systems, opts, settings)


def _replace(K, keys, values):
    changes: Dict[str, Any] = {}
    for key, value in zip(keys, values):
        if isinstance(key, tuple):
            if "length_scale" not in changes:
                changes["length_scale"] = np.array(K.length_scale, dtype=float, copy=True)
            changes["length_scale"][key[1]] = value
        else:
            changes[key] = float(value)
    other = K.with_params(**changes)
    return other.cached(max_bytes=K.cache_bytes) if K.storage == "cached" else other


def _bounds(K, keys, supplied):
    if not isinstance(supplied, Mapping):
        raise TypeError("bounds must be a mapping from parameters to (lower, upper)")
    valid = set(keys)
    if any(isinstance(key, tuple) for key in keys):
        valid.add("length_scale")
    if set(supplied) - valid:
        raise ValueError("bounds must refer to the optimized parameters")
    limits = []
    for key in keys:
        value = _value(K, key)
        group = key[0] if isinstance(key, tuple) else key
        pair = supplied.get(key, supplied.get(group, (value/100., value*100.)))
        if np.shape(pair) != (2,):
            raise ValueError(f"bounds for {key} must be a pair (lower, upper)")
        lo, hi = pair
        lo, hi = check_real(lo, "lower bound"), check_real(hi, "upper bound")
        if lo <= 0. or lo >= hi or not lo <= value <= hi:
            raise ValueError(f"bounds for {key} must be positive, ordered and contain {value}")
        if group == "length_scale":    # kept in the precision of K
            a, b = K.dtype.type(lo), K.dtype.type(hi)
            lo = float(a if float(a) >= lo else np.nextafter(a, b))
            hi = float(b if float(b) <= hi else np.nextafter(b, a))
        limits.append((lo, hi))
    return tuple(limits)


def _training_options(K, optimize):
    if optimize is False:
        return None
    if optimize is True:
        optimize = {}
    if not isinstance(optimize, Mapping):
        raise TypeError("optimize must be a boolean or a dictionary of training options")
    config = dict(optimize)
    steps = check_int(config.pop("max_steps", 100), "max_steps", 1)
    ftol = check_real(config.pop("ftol", 1.e-8), "ftol")
    gtol = check_real(config.pop("gtol", 1.e-5), "gtol")
    bounds = config.pop("bounds", {})
    settings = _estimate_options(K, True, **config)
    return settings, _bounds(K, settings["parameters"], bounds), steps, ftol, gtol


def _minimize(values, limits, steps, ftol, gtol, count, evaluate):
    """Run only on rank zero. Bounds and reported scores use physical units."""
    cache: Dict[Tuple[float, ...], GPObjective] = {}
    failures: Dict[Tuple[float, ...], Tuple[np.ndarray, str]] = {}
    fails = 0    # with repetitions
    bounds = np.asarray(limits)
    start = np.log(values)

    def candidate(x):
        key = tuple(x)
        if key not in cache:
            # Keep the supplied starting point exact across the log transform.
            trial = np.where(x == start, values, np.exp(x))
            cache[key] = evaluate(np.clip(trial, bounds[:, 0], bounds[:, 1]))
        return cache[key]

    def value_gradient(x):
        nonlocal fails
        try:
            item = candidate(x)
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            fails += 1
            failures[tuple(x)] = np.exp(x), str(exc)
            # Rise quadratically from the best point, which shortens the step.
            origin, best = min(cache.items(), key=lambda pair: pair[1].loss)
            step = x - np.asarray(origin)
            rise = 1. + abs(best.loss)/count
            return best.loss/count + rise, 2.*rise*step/(step @ step)
        # Normalize only the optimizer's problem. Otherwise the first
        # steepest-descent step can grow linearly with the data set size.
        return item.loss/count, item.gradient*item.values/count

    initial = candidate(start)
    failed = [0, 0]    # failures before each of the last two steps
    def mark(_):
        failed[:] = failed[1], fails
    result = minimize(value_gradient, start, jac=True, method="L-BFGS-B", bounds=np.log(bounds),
                      callback=mark,
                      options=dict(maxiter=steps, ftol=ftol, gtol=gtol))
    final = cache.get(tuple(result.x))
    success, message = False, str(result.message)
    if final is None:
        final = min(cache.values(), key=lambda item: item.loss)
    elif fails > failed[0]:
        # The step was small since solves failed, not since this is a minimum.
        message = "stopped next to parameters at which a solve fails"
    elif result.status != 1:    # the limit of steps
        # The line search can end at the accuracy of the estimates. What counts is the decrease
        # that the gradient and the curvature still promise.
        x, g = result.x, result.jac
        g = np.where(np.clip(x - g, *np.log(bounds).T) == x, 0., g)
        gain = .5*count*float(g @ (result.hess_inv @ g))
        success = gain < _GAIN
        if result.status or not success:
            why = ("the estimates allow no further decrease" if result.status else
                   "ftol or gtol is met")
            message = f"{why}, a gain of {gain:.1g} is left"
    return GPTraining(initial, final, tuple(cache.values()), int(result.nit), success,
                      message, tuple(failures.values()))


def train(K, targets, systems, opts, optimize):
    """Coordinate a single optimizer and broadcast each physical trial point.

    All ranks enter each numerical evaluation. Workers return to the command
    loop even on a collectively propagated error, so the optimizer can close
    the loop on failure as well as on normal termination.
    """
    rows = getattr(K, "layout", None)
    config = checked(rows, "GP training options", _training_options, K, optimize)
    same(rows, config, "GP training options")
    if config is None:
        return K, None
    settings, limits, steps, ftol, gtol = config
    keys = settings["parameters"]
    initial = np.array([_value(K, key) for key in keys])
    count = K.shape[0] * targets.shape[1]

    def evaluate(values):
        trial = _replace(K, keys, values)
        return _evaluate(trial, targets, systems, opts, settings)

    if rows is None:
        result = _minimize(initial, limits, steps, ftol, gtol, count, evaluate)
    elif rows.rank == 0:
        def request(values):
            rows.comm.bcast(("evaluate", values), root=0)
            return rows.checked("GP trial", evaluate, values)

        try:
            result = _minimize(initial, limits, steps, ftol, gtol, count, request)
        except Exception as exc:
            rows.comm.bcast(("abort", str(exc)), root=0)
            raise
        _, result = rows.comm.bcast(("done", result), root=0)
    else:
        error = None
        while True:
            action, data = rows.comm.bcast(None, root=0)
            if action == "done":
                result = data
                break
            if action == "abort":
                if error is not None:
                    raise error
                raise RuntimeError(f"GP optimization failed on rank zero: {data}")
            try:
                error = None
                rows.checked("GP trial", evaluate, data)
            except Exception as exc:
                error = exc
    ends = [key for key, value, (lo, hi) in zip(keys, result.final.values, limits)
            if not lo*(1. + 1e-6) < value < hi*(1. - 1e-6)]
    texts = []
    if not result.converged:
        texts.append(f"training did not converge: {result.message}")
    if ends:
        texts.append(f"training stopped at a bound of {', '.join(map(str, ends))}. Set wider "
                     "bounds or start closer")
    if texts:
        text = ". ".join(texts)
        if rows is None:
            warnings.warn(text, RuntimeWarning, stacklevel=3)
        else:    # by one process, but an exception from it goes to all
            rows.checked("GP training", lambda: rows.rank or warnings.warn(
                text, RuntimeWarning, stacklevel=7))
    return _replace(K, keys, result.final.values), result
