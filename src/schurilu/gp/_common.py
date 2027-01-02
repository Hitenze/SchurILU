"""Shared matrix-free Gaussian process solves and marginal predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

import schurilu
from schurilu import kernels, krylov
from schurilu._params import check_int, check_real


_RANK = 100    # of the default Nyström preconditioner


def checked(rows, stage, fn, *args):
    return fn(*args) if rows is None else rows.checked(stage, fn, *args)


def same(rows, value, stage):
    if rows is not None:
        rows.require_same(value, stage)


def total(rows, values):
    return values if rows is None else rows.sum(values)


def _norms(rows, values):
    return np.hypot.reduce(values, axis=0) if rows is None else rows.column_norms(values)


def _signal_source(K):
    """Underlying physical kernel for exact cross blocks and landmark sampling."""
    return getattr(K, "source", K)


@dataclass(frozen=True)
class SolveOptions:
    """How to solve. A rank of None means no Nyström preconditioner."""

    tol: float
    maxiter: int
    rank: Optional[int]
    seed: int
    preconditioner: Any
    extra_noise: float

    def build(self, K):
        """Build a new numerical inverse action for this kernel and these options."""
        if self.rank is None and self.preconditioner is None:
            return None
        if self.rank is not None:
            # A compressed signal can lose positive semidefiniteness when the
            # nugget is removed. Form the landmark blocks on the source.
            K = _signal_source(K)
        if self.extra_noise:
            K = K.with_params(noise=K.noise + self.extra_noise)
        if self.rank is not None:
            return kernels.nystrom(K, rank=self.rank, seed=self.seed)

        def make():
            P = self.preconditioner(K)
            if P is None:
                raise TypeError("preconditioner(K) must return an inverse action")
            if np.dtype(getattr(P, "dtype", None) or float).kind == "c":
                raise TypeError("the preconditioner must be real")
            return P
        return checked(getattr(K, "layout", None), "GP preconditioner factory", make)


def options(K, rank, preconditioner, tol, maxiter, seed, extra_noise=0.):
    rows = getattr(K, "layout", None)

    def prepare():
        if (not getattr(K, "is_self", False) or not getattr(K, "is_symmetric", False)
                or K.derivative_name is not None or K.shape[0] < 1):
            raise ValueError("K must be a nonempty symmetric kernel matrix, as from "
                             "kernels.matrix(X)")
        if K.dtype.kind != "f":
            raise TypeError("training requires a real kernel")
        r = check_int(rank, "rank", 0) if rank is not None else None
        if r is not None and r > K.shape[0]:
            raise ValueError("rank exceeds the number of training points")
        if preconditioner is not None:
            # Operators can be callable, but have a shape.
            if not callable(preconditioner) or hasattr(preconditioner, "shape"):
                raise TypeError("preconditioner must be a factory preconditioner(K)")
            if r:
                raise ValueError("supply either rank or a preconditioner factory")
        elif r is None and K.noise + extra_noise > 0.:
            r = min(K.shape[0], _RANK)
        r = r or None
        rt = check_real(tol, "tol")
        if not 0. < rt < 1.:
            raise ValueError("tol must lie strictly between zero and one")
        return (rt, check_int(maxiter, "maxiter", 1), r, check_int(seed, "seed"),
                preconditioner is not None, float(extra_noise))

    rt, limit, r, rng, factory, floor = checked(rows, "GP options", prepare)
    same(rows, (rt, limit, r, rng, factory, floor), "GP options")
    return SolveOptions(rt, limit, r, rng, preconditioner, floor)


@dataclass(frozen=True)
class SolveReport:
    iterations: int
    relative_residuals: np.ndarray
    residuals: np.ndarray
    rhs_norms: np.ndarray


def solve(A, B, P, opts):
    """Independent PCG with a fresh check of every original system."""
    rows = getattr(A, "layout", None)
    pcg = (krylov if rows is None else schurilu.distributed).pcg
    steps = 0

    def count(_):
        nonlocal steps
        steps += 1

    X, status = pcg(A, B, M=P, tol=opts.tol, maxiter=opts.maxiter, callback=count)
    if np.any(np.asarray(status) != 0):
        end = ("broke down" if np.any(np.asarray(status) < 0) else
               f"did not converge in {opts.maxiter} steps")
        raise np.linalg.LinAlgError(f"GP PCG {end}. Try a larger rank, noise or maxiter")
    X = X.reshape(B.shape)
    b = B[:, None] if B.ndim == 1 else B
    x = X[:, None] if X.ndim == 1 else X
    residuals = _norms(rows, checked(rows, "GP residual", np.subtract, b, A @ x))
    rhs_norms = _norms(rows, b)
    relative = residuals / np.where(rhs_norms > 0., rhs_norms, 1.)
    if not np.all(relative <= opts.tol):
        raise np.linalg.LinAlgError("GP PCG failed independent residual verification")
    # Columns that are solved apart from the others add to the number of steps.
    return X, SolveReport(min(steps, opts.maxiter), relative, residuals, rhs_norms)


def _cross(K, Xnew):
    # Preserve ARD, general Matérn, custom evaluator and Torch options.
    # Signal cross-covariances never include the training nugget.
    K = _signal_source(K)
    rows = getattr(K, "layout", None)
    params: Dict[str, Any] = dict(K._options() if rows is None else K._opts, noise=0.)
    test = checked(rows, "prediction points", lambda: kernels.matrix(Xnew, **params))
    test_rows = None
    if rows is not None:
        test_rows = schurilu.distributed.RowLayout.from_local_size(len(test.X), comm=rows.comm)
        params.update(layout=rows, column_layout=test_rows, exchange=K.exchange)
    C = kernels.matrix(K.X, test.X, **params)
    return test, test_rows, C


def _with_product(block, weights):
    B = np.asarray(block, dtype=float)
    return B, B.T @ weights


def _batch_options(batch_size, variance, include_noise):
    width = check_int(batch_size, "batch_size", 1)
    if not isinstance(variance, bool) or not isinstance(include_noise, bool):
        raise TypeError("variance and include_noise must be booleans")
    if include_noise and not variance:
        raise ValueError("include_noise requires variance=True")
    return width, variance, include_noise


def predict_moments(K, Xnew, systems, weights, P, opts, batch_size,
                    variance=True, include_noise=False):
    """Independent GP marginals with shared signal kernel and local output rows.

    The prediction coordinates may have a different row distribution. All
    ranks solve for the same global batch and retain just their own entries.
    """
    rows = getattr(K, "layout", None)
    settings = checked(rows, "prediction options", _batch_options,
                       batch_size, variance, include_noise)
    same(rows, settings, "prediction options")
    width, variance, include_noise = settings
    test, test_rows, C = _cross(K, Xnew)
    info: Dict[str, Any] = dict(training_storage=K.storage, cross_storage=C.storage,
                                batches=0, solves=0, max_iterations=0,
                                max_relative_residual=0., variance_clips=0,
                                variance_error_bound=None)
    if not variance:
        mean = C.rmatmat(weights)
        if not np.isfinite(mean).all():
            raise FloatingPointError("prediction contains nonfinite moments")
        return mean, None, info

    n_test = C.shape[1]
    lo, hi = (0, n_test) if test_rows is None else (test_rows.start, test_rows.stop)
    # Independent regression outputs can share a single posterior covariance.
    def allocate():
        prior = test.diag().astype(float)
        if include_noise:
            prior += K.noise
        shape = hi-lo, len(systems)
        return prior, np.empty((hi-lo, weights.shape[1])), np.empty(shape), np.zeros(shape)
    prior, mean, var, bound = checked(rows, "prediction moments", allocate)
    # The original signal is positive semidefinite for the built-in kernels.
    # Compression and arbitrary custom kernels give no such lower bound.
    certified = K.storage in ("blocked", "cached") and isinstance(K.kind, str)
    floor = K.noise + opts.extra_noise if certified else 0.
    owned = slice(None) if rows is None else rows.rows
    for start in range(0, n_test, width):
        stop = min(n_test, start+width)
        local = slice(max(0, start-lo), max(0, stop-lo))
        batch = slice(max(0, lo-start), max(0, hi-start))
        block = C.block(owned, slice(start, stop))
        B, part = checked(rows, "prediction block", _with_product, block, weights)
        mean[local] = total(rows, part)[batch]
        info["batches"] += 1
        for j, A in enumerate(systems):
            X, report = solve(A, B, P, opts)
            correction = total(rows, checked(rows, "prediction variance",
                                             np.einsum, "ij,ij->j", B, X))
            var[local, j] = prior[local] - correction[batch]
            if floor > 0.:
                # For A >= floor I, |bᵀ(A^-1 b - x)| <= ||b||·||r||/floor.
                bound[local, j] = (report.rhs_norms * report.residuals / floor)[batch]
            info["solves"] += stop-start
            info["max_iterations"] = max(info["max_iterations"], report.iterations)
            info["max_relative_residual"] = max(info["max_relative_residual"],
                                                float(report.relative_residuals.max()))

    def verify():
        if not np.isfinite(mean).all() or not np.isfinite(var).all():
            raise FloatingPointError("prediction contains nonfinite moments")
        # Bound the arithmetic error separately from the solve error. With
        # no nugget there is no positive spectral lower bound from the model.
        scale = 256*np.finfo(K.dtype).eps + (0. if floor > 0 else 10*opts.tol)
        if np.any(var < -bound - scale*np.abs(prior[:, None])):
            raise FloatingPointError("negative posterior variance exceeds numerical error")
        return int(np.count_nonzero(var < 0.))

    info["variance_clips"] = int(total(rows, checked(rows, "prediction moments", verify)))
    if floor > 0.:
        largest = bound.max(initial=0.)
        info["variance_error_bound"] = float(largest if rows is None else rows.max(largest))
    return mean, np.maximum(var, 0.), info
