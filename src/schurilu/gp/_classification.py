"""Gaussian process classification by Dirichlet moment matching.

See Milios et al., Dirichlet-based Gaussian Processes for Large-scale
Calibrated Classification, NeurIPS 2018. The default concentration and
uncentered targets follow the HiGP classification convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

import numpy as np
from scipy.sparse.linalg import LinearOperator
from scipy.special import expit, roots_legendre, softmax

import schurilu
from schurilu._params import check_int, check_real

from ._common import SolveOptions, checked, options, predict_moments, same, solve
from ._training import GPObjective, GPTraining, objective, train

__all__ = ["GPClassifier", "ClassPrediction", "fit_classifier", "classification_loss"]

# Panel ends of the binary integral, around the peak and around a zero logit.
_NORMAL = np.arange(-9., 10., 2.)
_LOGISTIC = np.array([-62., -30., -14., -6., -2., 0., 2., 6., 14., 30., 62.])


def _concentration(alpha):
    value = check_real(alpha, "alpha")
    if value == 0. or value + 1. == value:
        raise ValueError("alpha must be positive and distinguishable from alpha + 1")
    return value


def _labels(labels, n):
    x = np.asarray(labels)
    if x.dtype.kind == "U" and not hasattr(labels, "dtype"):
        x = np.asarray(labels, dtype=object)    # a number or NaN in a list became text
    if x.shape != (n,):
        raise ValueError(f"labels must be a vector of {n} local labels")
    if x.dtype.kind in "OT":
        # Text columns of a table arrive as objects.
        kinds = (str,), (int, float, np.number, np.bool_)
        if not any(all(isinstance(v, k) for v in x) for k in kinds):
            raise ValueError("labels must be finite integers or strings of one type")
        x = np.array(x.tolist(), dtype=str if x.size and isinstance(x[0], str) else None)
    if x.dtype.kind == "U":
        return x
    if x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError("labels must be finite integers or strings")
    if x.dtype.kind == "f" and np.any(np.floor(x) != x):
        raise ValueError("numeric labels must be integers")
    if x.size and (int(x.min()) < -(2**63) or int(x.max()) >= 2**63):
        raise ValueError("integer labels must fit in int64")
    return x.astype(np.int64)


def _targets(K, labels, alpha):
    rows = getattr(K, "layout", None)
    n = K.shape[0] if rows is None else rows.nloc
    local = checked(rows, "classification labels", _labels, labels, n)
    # Exchange unique labels only. Empty partitions do not determine the
    # global label type and may supply an empty list even for text labels.
    values = np.unique(local)
    if rows is not None:
        groups = [x for x in rows.comm.allgather(values) if len(x)]
        if len({x.dtype.kind for x in groups}) != 1:
            raise ValueError("all ranks must use the same label type")
        values = np.unique(np.concatenate(groups))
    if len(values) < 2:
        raise ValueError("classification requires at least two classes")

    def transform():
        positive = local.astype(values.dtype)[:, None] == values
        log_shape = np.log(alpha + positive)
        # log(1 + 1/a) remains representable even for subnormal a.
        noise = np.logaddexp(0., -log_shape)
        return log_shape - .5*noise, noise

    y, noise = checked(rows, "classification targets", transform)
    return values, y, noise


def _shifted(K, noise, x):
    return K @ x + (noise if x.ndim == 1 else noise[:, None])*x


def _system(K, noise):
    """Class-specific covariance with a local diagonal correction."""
    apply = partial(_shifted, K, noise)
    rows = getattr(K, "layout", None)
    if rows is None:
        return LinearOperator(K.shape, matvec=apply, matmat=apply, rmatvec=apply, dtype=float)
    return schurilu.distributed.RowOperator(rows, apply, matmat=apply, rmatvec=apply,
                                            rmatmat=apply, dtype=float)


def _pairs(build):
    return lambda K, Y: ((A, Y[:, [j]]) for j, A in enumerate(build(K)))


def _problem(K, labels, alpha, rank, preconditioner, tol, maxiter, seed):
    rows = getattr(K, "layout", None)
    alpha = checked(rows, "Dirichlet concentration", _concentration, alpha)
    floor = float(np.log1p(1./(1.+alpha)))
    opts = options(K, rank, preconditioner, tol, maxiter, seed, extra_noise=floor)
    same(rows, alpha, "Dirichlet concentration")
    classes, y, noise = _targets(K, labels, alpha)

    def build(kernel):
        return tuple(_system(kernel, d) for d in noise.T)

    return alpha, classes, y, build, opts


def classification_loss(K: Any, labels: Any, *, alpha: float = .01, rank: Optional[int] = None,
                        preconditioner: Optional[Callable] = None, tol: float = 1.e-8,
                        maxiter: int = 500, seed: int = 0, **estimate: Any) -> GPObjective:
    """Sum the Dirichlet Gaussian likelihoods and physical kernel gradients.

    The class-specific label variances and targets are held fixed. The
    estimator options are those of regression_loss.
    """
    _, _, y, build, opts = _problem(K, labels, alpha, rank, preconditioner, tol, maxiter, seed)
    return objective(K, y, _pairs(build), opts, estimate)


def _integration_options(samples, quadrature, seed):
    return (check_int(samples, "samples", 2), check_int(quadrature, "quadrature", 4),
            check_int(seed, "seed"))


def _logistic_normal(mu, sd, order):
    """E[expit(mu + sd Z)] for mu <= 0, with relative accuracy in the tail.

    The integrand is log-concave with its peak in [mu, mu + sd^2] and falls
    at least as fast as exp(-z^2/2) away from it. Panels resolve both that
    width and the unit width of the logistic function near zero.
    """
    # The peak solves z = sd expit(-(mu + sd z)).
    lo, hi = np.zeros_like(sd), sd.copy()
    for _ in range(60):
        mid = .5*(lo + hi)
        right = mid < sd*expit(-(mu + sd*mid))
        lo, hi = np.where(right, mid, lo), np.where(right, hi, mid)
    peak = .5*(lo + hi)[:, None]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        kinks = np.nan_to_num((_LOGISTIC - mu[:, None])/sd[:, None], nan=np.inf)
    ends = np.concatenate((peak + _NORMAL, np.clip(kinks, peak - 9., peak + 9.)), axis=1)
    ends.sort(axis=1)
    nodes, weights = roots_legendre(order)
    half = .5*np.diff(ends, axis=1)[:, :, None]
    z = .5*(ends[:, 1:] + ends[:, :-1])[:, :, None] + half*nodes
    t = mu[:, None, None] + sd[:, None, None]*z
    values = np.exp(-np.logaddexp(0., -t) - .5*z*z)
    return np.einsum("ijk,ijk->i", values, half*weights)/np.sqrt(2*np.pi)


def _binary(mean, variance, order, width):
    """The difference of the two independent logits is univariate normal."""
    mu = mean[:, 1] - mean[:, 0]
    sd = np.sqrt(variance.sum(axis=1))
    # Integrate the less likely class directly. The complement of a
    # probability rounded to one can lose even a representable tail.
    smaller = -np.abs(mu)

    def integrate(q):
        p = np.empty(len(mu))
        for i in range(0, len(mu), width):
            rows = slice(i, i+width)
            p[rows] = _logistic_normal(smaller[rows], sd[rows], q)
        p[mu == 0.] = .5
        return np.clip(p, 0., .5)

    p = integrate(order)
    difference = np.abs(p - integrate(order//2))
    prob = np.column_stack([np.where(mu > 0., p, 1.-p), np.where(mu > 0., 1.-p, p)])
    return prob, np.column_stack([difference, difference])


def _multiclass(mean, variance, samples, seed, width):
    """Softmax expectations using independent antithetic pairs.

    Reusing each draw over all prediction points preserves marginal
    probabilities across repartitioning and bounds temporary storage.
    """
    rng = np.random.default_rng(seed)
    sd = np.sqrt(variance)
    origin = np.empty_like(mean)
    first = np.zeros_like(mean)
    second = np.zeros_like(mean)
    for start in range(0, samples, 32):
        z = rng.standard_normal((min(samples-start, 32), mean.shape[1]))
        for i in range(0, len(mean), width):
            rows = slice(i, i+width)
            offsets = sd[rows, None, :] * z
            shift = mean[rows, None, :]
            p = .5*(softmax(shift + offsets, axis=2) + softmax(shift - offsets, axis=2))
            # Accumulate moments around the first pair. Raw second moments
            # lose the variance for almost deterministic class probabilities.
            if start == 0:
                origin[rows] = p[:, 0]
            p -= origin[rows, None, :]
            first[rows] += p.sum(axis=1)
            second[rows] += np.square(p).sum(axis=1)
    first /= samples
    error = np.sqrt(np.maximum(second/samples - np.square(first), 0.) / (samples-1))
    return origin + first, error


@dataclass(frozen=True)
class ClassPrediction:
    """Local latent marginals and probabilities in the model's class order."""

    mean: np.ndarray
    variance: np.ndarray
    probabilities: np.ndarray
    labels: np.ndarray
    probability_error: np.ndarray
    info: Dict[str, Any]


@dataclass(frozen=True)
class GPClassifier:
    """Independent latent Gaussian processes with a common signal kernel."""

    kernel: Any
    classes: np.ndarray
    alpha: float
    coefficients: np.ndarray
    info: Dict[str, Any]
    _systems: Tuple[Any, ...] = field(repr=False)
    _P: Any = field(repr=False)
    _options: SolveOptions = field(repr=False)
    training: Optional[GPTraining] = None

    def predict(self, Xnew: Any, *, batch_size: int = 32, samples: int = 512,
                quadrature: int = 16, seed: Optional[int] = None) -> ClassPrediction:
        """Predict local test rows, returning latent moments, labels and probabilities.

        A binary model uses Gauss-Legendre panels with `quadrature` nodes each.
        For more classes `samples` counts independent antithetic normal
        pairs. `probability_error` is the difference from half-order
        quadrature or the Monte Carlo standard error, respectively.
        """
        rows = getattr(self.kernel, "layout", None)
        batch_size = checked(rows, "batch_size", check_int, batch_size, "batch_size", 1)
        if seed is None:
            seed = self._options.seed
        settings = checked(rows, "probability integration", _integration_options,
                           samples, quadrature, seed)
        same(rows, settings, "probability integration")
        samples, quadrature, seed = settings
        mean, var, info = predict_moments(self.kernel, Xnew, self._systems, self.coefficients,
                                          self._P, self._options, batch_size)
        if len(self.classes) == 2:
            prob, error = checked(rows, "binary integration", _binary,
                                  mean, var, quadrature, batch_size)
            info.update(integration="gauss_legendre", quadrature=quadrature)
        else:
            prob, error = checked(rows, "multiclass integration", _multiclass,
                                  mean, var, samples, seed, batch_size)
            info.update(integration="antithetic", samples=samples, seed=seed)
        labels = self.classes[np.argmax(prob, axis=1)]
        return ClassPrediction(mean, var, prob, labels, error, info)


def fit_classifier(K: Any, labels: Any, *, alpha: float = .01, rank: Optional[int] = None,
                   preconditioner: Optional[Callable] = None, tol: float = 1.e-8,
                   maxiter: int = 500, seed: int = 0,
                   optimize: Union[bool, Mapping[str, Any]] = False) -> GPClassifier:
    """Fit a binary or multiclass GP from a self-covariance and local labels.

    `K` is a serial or row-distributed `kernels.matrix`. The solver uses
    class-dependent positive diagonal variances and retains one coefficient
    per training point and class. `rank` is that of the Nyström preconditioner,
    100 by default and 0 for none. `preconditioner(K)` replaces it, for the
    common signal plus noise floor.
    Set `optimize=True` or pass a training options dictionary to fit
    shared kernel parameters across the independent class responses.
    """
    alpha, classes, y, build, opts = _problem(K, labels, alpha, rank, preconditioner,
                                             tol, maxiter, seed)
    K, training = train(K, y, _pairs(build), opts, optimize)
    systems = build(K)
    P = opts.build(K)
    weights = np.empty_like(y)
    iterations = np.empty(len(classes), dtype=np.int64)
    residuals = np.empty(len(classes))
    for j, A in enumerate(systems):
        weights[:, j], report = solve(A, y[:, j], P, opts)
        iterations[j] = report.iterations
        residuals[j] = report.relative_residuals[0]
    classes.setflags(write=False)
    weights.setflags(write=False)
    info = dict(method="dirichlet", iterations=iterations, relative_residuals=residuals,
                rank=opts.rank, effective_rank=P.effective_rank if opts.rank else None,
                seed=opts.seed, tol=opts.tol,
                optimizer_converged=None if training is None else training.converged)
    return GPClassifier(K, classes, alpha, weights, info, systems, P, opts, training)
