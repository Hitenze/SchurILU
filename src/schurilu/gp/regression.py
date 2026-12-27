"""Matrix-free Gaussian process regression with an optional likelihood fit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Union

import numpy as np

from ._common import SolveOptions, checked, options, predict_moments, same, solve
from ._training import GPObjective, GPTraining, objective, train

__all__ = ["GPRegressor", "RegressionPrediction", "fit_regressor", "regression_loss"]


def _responses(K, y):
    rows = getattr(K, "layout", None)
    n = K.shape[0] if rows is None else rows.nloc

    def validate():
        a = np.asarray(y)
        if a.ndim not in (1, 2) or len(a) != n or (a.ndim == 2 and a.shape[1] == 0):
            raise ValueError(f"y must have {n} local rows and at least one response")
        if a.dtype.kind not in "fiu":
            raise TypeError("y must be real")
        b = np.array(a, dtype=float, copy=True)
        if not np.isfinite(b).all():
            raise ValueError("y must be finite")
        return b

    data = checked(rows, "regression responses", validate)
    same(rows, data.shape[1:], "regression response dimensions")
    return data


def regression_loss(K: Any, y: Any, *, rank: Optional[int] = None,
                    preconditioner: Optional[Callable] = None, tol: float = 1.e-8,
                    maxiter: int = 500, seed: int = 0, **estimate: Any) -> GPObjective:
    """Evaluate the negative log marginal likelihood and its physical gradient.

    Choose `parameters`, `probes`, `m`, `batch_size` and `control_variate`
    as in the training options. Set `method="ptss"` to use finite-depth
    sampling with optional `base`, `nsamples` and `depth_seed`. A matrix
    y gives the sum over independent response columns sharing the kernel.
    """
    opts = options(K, rank, preconditioner, tol, maxiter, seed)
    data = _responses(K, y)
    Y = data[:, None] if data.ndim == 1 else data
    return objective(K, Y, lambda A: (A,)*Y.shape[1], opts, **estimate)


@dataclass(frozen=True)
class RegressionPrediction:
    """Posterior mean, optional marginal variance and solve diagnostics.

    A multi-response GP has one mean column per response and a single
    variance vector shared by all those independent outputs.
    """

    mean: np.ndarray
    variance: Optional[np.ndarray]
    info: Dict[str, Any]


@dataclass(frozen=True)
class GPRegressor:
    """A fitted zero-mean Gaussian process with local coefficient rows."""

    kernel: Any
    coefficients: np.ndarray
    training: Optional[GPTraining]
    info: Dict[str, Any]
    _P: Any = field(repr=False)
    _options: SolveOptions = field(repr=False)

    def predict(self, Xnew: Any, *, variance: bool = True, include_noise: bool = False,
                batch_size: int = 32) -> RegressionPrediction:
        """Predict at local test points, solving at most batch_size columns at once.

        Return latent variance by default. Set `include_noise=True` for the
        observation variance or `variance=False` to skip the variance solves.
        """
        vector = self.coefficients.ndim == 1
        weights = self.coefficients[:, None] if vector else self.coefficients
        mean, var, info = predict_moments(self.kernel, Xnew, (self.kernel,), weights, self._P,
                                          self._options, batch_size, variance, include_noise)
        info.update(include_noise=include_noise)
        return RegressionPrediction(mean[:, 0] if vector else mean,
                                    None if var is None else var[:, 0], info)


def fit_regressor(K: Any, y: Any, *, rank: Optional[int] = None,
                  preconditioner: Optional[Callable] = None, tol: float = 1.e-8,
                  maxiter: int = 500, seed: int = 0,
                  optimize: Union[bool, Mapping[str, Any]] = False) -> GPRegressor:
    """Fit a zero-mean GP with a serial or row-distributed kernel covariance K.

    Supply a vector or response matrix with one local row per training point.
    Set `rank` for Nyström or pass an inverse-action factory `preconditioner(K)`.
    `optimize=True` fits positive kernel parameters by log-coordinate L-BFGS-B.
    A dictionary may override estimator options from `regression_loss` and
    set `bounds`, `max_steps`, `ftol` and `gtol`. After training the posterior
    is always solved on the final physical kernel with true residual checks.
    """
    opts = options(K, rank, preconditioner, tol, maxiter, seed)
    data = _responses(K, y)
    Y = data[:, None] if data.ndim == 1 else data
    fitted, training = train(K, Y, lambda A: (A,)*Y.shape[1], opts, optimize)
    P = opts.build(fitted)
    weights, report = solve(fitted, data, P, opts)
    weights.setflags(write=False)
    info = dict(iterations=report.iterations, relative_residuals=report.relative_residuals,
                rank=opts.rank, effective_rank=getattr(P, "effective_rank", None),
                seed=opts.seed, tol=opts.tol, converged=True,
                optimizer_converged=None if training is None else training.converged)
    return GPRegressor(fitted, weights, training, info, P, opts)
