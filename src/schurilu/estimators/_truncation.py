"""Finite-depth single-sample corrections for Krylov quadrature."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from schurilu._params import check_int, check_real
from schurilu.krylov.snapshots import _sample

from ._probes import _Probes, _mean
from ._slq import _controls, _log, _project


def truncation_probabilities(base: int, maxiter: int, *, decay: float = .5) -> np.ndarray:
    """Positive weights on base + 1, ..., maxiter. Set decay=0 for uniform draws."""
    b = check_int(base, "base")
    m = check_int(maxiter, "maxiter", b+1)
    rate = check_real(decay, "decay")
    with np.errstate(over="ignore", under="ignore"):
        p = np.exp(-rate*np.arange(m-b, dtype=float))
        p /= p.sum()
    if not np.all(p > 0.):
        raise ValueError("tail has zero probability in float64, reduce decay or maxiter")
    return p


@dataclass(frozen=True)
class DepthPlan:
    """All tail weights and the realized draws, including repeated levels."""

    base: int
    maxiter: int
    probabilities: np.ndarray
    depths: np.ndarray
    seed: Optional[int]

    @property
    def prob(self):
        return self.probabilities[self.depths - self.base - 1]

    @property
    def limit(self) -> int:
        return int(self.depths.max())

    def corrected(self, baseline, increments):
        """Per-draw estimates. Increments carry a leading sample dimension."""
        d = np.asarray(increments)
        b = np.asarray(baseline)
        if d.shape != (self.depths.size,) + b.shape:
            raise ValueError("increments must have one entry per sampled depth")
        weights = self.prob.reshape((-1,) + (1,)*b.ndim)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            value = b + d / weights
        if not np.isfinite(value).all():
            raise FloatingPointError("truncation correction is nonfinite")
        return value


def depth_plan(base: int, maxiter: int, *, probabilities=None, depths=None,
               nsamples: int = 1, seed: int = 0) -> DepthPlan:
    """Prepare the full tail law, using exp(-0.5 j) when unspecified.

    Explicit depths replay particular samples and do not alter the law.
    """
    if probabilities is None:
        probabilities = truncation_probabilities(base, maxiter)
    b, m, samples, _ = _sample(base, maxiter, depths, probabilities, nsamples, seed)
    p = np.array(probabilities, dtype=float, copy=True)
    p /= p.max()
    p /= p.sum()
    return DepthPlan(b, m, np.frombuffer(p.tobytes(), dtype=p.dtype),
                     np.frombuffer(samples.tobytes(), dtype=samples.dtype),
                     int(seed) if depths is None else None)


def _law(plan, base, maxiter, probabilities, depths, nsamples, seed):
    def prepare():
        # A separate stream avoids coupling the depth and the probe signs.
        key = seed
        if key is None:
            key = np.random.SeedSequence(plan.seed, spawn_key=(1,)).generate_state(1)[0]
        return depth_plan(base, maxiter, probabilities=probabilities, depths=depths,
                          nsamples=nsamples, seed=key)
    law = plan.all("truncation law", prepare)
    plan.same(law, "truncation law")
    return law


def _prefixes(T, law, offset):
    cache = {0: 0.}

    def q(j):
        k = 0 if T is None else min(int(j), T.steps)
        if k not in cache:
            cache[k] = float(T.quadrature(_log, k))
        return cache[k]

    return np.array([offset + q(law.base)] + [q(j) - q(j-1) for j in law.depths])


@dataclass(frozen=True)
class TruncatedLogdet:
    """Quadrature differences with shared depths across all probes."""

    plan: DepthPlan
    baselines: np.ndarray
    increments: np.ndarray
    steps: np.ndarray
    seed: Optional[int]
    probe_ids: np.ndarray
    offset: float

    @property
    def draws(self) -> np.ndarray:
        """Shape (samples, probes), including the deterministic offset."""
        return self.plan.corrected(self.baselines, self.increments)

    @property
    def value(self) -> float:
        return float(_mean(self.draws.ravel()))


def ptss_logdet(A, *, base: int, maxiter: int, P=None, probes=16,
                seed: int = 0, probe_start: int = 0, probe_comm=None, depth_seed=None,
                probabilities=None, depths=None, nsamples: int = 1, reorth=None,
                logdet_P=None) -> TruncatedLogdet:
    """Apply a randomized depth correction to stochastic log determinant estimates.

    Conditional on the probes, the expectation over the depth law is the
    maxiter-step quadrature. Prefixes beyond early termination stay constant.
    A plan with base=0 starts at the preconditioner's analytic log determinant.
    """
    plan = _Probes(A, probes, seed, probe_start, probe_comm, P)
    law = _law(plan, base, maxiter, probabilities, depths, nsamples, depth_seed)
    limit, window, offset = _controls(plan, P, law.limit, reorth, True, logdet_P)

    def evaluate(B, ids):
        T = _project(plan, A, B[:, 0], P, limit, window)
        return [(_prefixes(T, law, offset), 0 if T is None else T.steps)]
    samples, steps = zip(*plan.map_batches(1, evaluate))
    data = np.asarray(samples).T.copy()
    result = TruncatedLogdet(law, data[0], data[1:], np.asarray(steps),
                             plan.seed if plan.kind == "random" else None,
                             np.arange(plan.count, dtype=np.int64) + plan.start, offset)
    # Fail at the point of computation if the depth law causes overflow.
    _ = result.draws
    return result
