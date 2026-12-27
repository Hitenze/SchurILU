"""Randomized finite-depth Gaussian process objectives in physical parameters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from schurilu import distributed, krylov
from schurilu._params import check_int, check_real
from ._gradient import _Differentials
from ._probes import _Probes, _mean
from ._slq import _controls, _factor, _project
from ._truncation import DepthPlan, _law, _prefixes


@dataclass(frozen=True)
class PTSSResult:
    """Auditable components of a negative log marginal likelihood estimate.

    Each table starts with the base row, followed by one unweighted
    increment per depth. Column zero is the scalar term and subsequent
    columns correspond to parameters in order. Probe terms have one extra
    leading probe axis. Tables exclude the factor of 1/2 and the constant.
    """

    plan: DepthPlan
    parameters: tuple[Any, ...]
    data_terms: np.ndarray
    probe_terms: np.ndarray
    constant: float
    alpha: np.ndarray
    data_steps: int
    pcg_steps: np.ndarray
    lanczos_steps: np.ndarray
    probe_ids: np.ndarray
    seed: Optional[int]
    control_variate: bool
    logdet_P: float

    @property
    def baseline(self) -> np.ndarray:
        row = .5*self.data_terms[0] + .5*_mean(self.probe_terms[:, 0])
        row[0] += self.constant
        return row

    @property
    def increments(self) -> np.ndarray:
        return .5*self.data_terms[1:] + .5*_mean(self.probe_terms[:, 1:])

    @property
    def draws(self) -> np.ndarray:
        """One row per depth, with the loss followed by all gradient entries."""
        return self.plan.corrected(self.baseline, self.increments)

    @property
    def loss(self) -> float:
        return float(_mean(self.draws[:, 0]))

    @property
    def gradient(self) -> np.ndarray:
        return _mean(self.draws[:, 1:])

    @property
    def quadratic(self) -> float:
        return float(_mean(self.plan.corrected(self.data_terms[0, 0], self.data_terms[1:, 0])))

    @property
    def logdet(self) -> float:
        terms = _mean(self.probe_terms)
        return float(_mean(self.plan.corrected(terms[0, 0], terms[1:, 0])))


def _snapshots(plan, A, B, P, law, tol):
    solve = (krylov if plan.rows is None else distributed).pcg_snapshots
    return solve(A, B, M=P, base=law.base, maxiter=law.maxiter, depths=law.depths,
                 probabilities=law.probabilities, tol=tol)


def _observations(plan, A, y, P, law, diff, tol):
    data = _snapshots(plan, A, y, P, law, tol)
    # The nonlinear quadratic gradient needs differences of quadratic forms.
    # Reusing the same corrected alpha twice would introduce a variance term.
    _, unique, restore = np.unique(law.depths, return_index=True, return_inverse=True)
    deltas = data.x_diff[unique].T
    left = np.column_stack((data.x_base, deltas))
    entries = np.zeros((left.shape[1], 1 if diff is None else 1 + len(diff.keys)))
    entries[:, 0] = plan.dot(y, left).real
    if diff is not None:
        right = np.column_stack((data.x_base, 2*data.x_prev[unique].T + deltas))
        entries[:, 1:] = -diff.forms(left, diff.products(right))
    table = np.vstack((entries[0], entries[1:][restore]))
    # A correction can overflow the coefficient vector even when its
    # contraction against tiny observations remains finite.
    alpha = _mean(law.corrected(data.x_base, data.x_diff))
    return table, alpha, int(data.steps[0])


def ptss_loss(A, y, *, base: int, maxiter: int, P=None, probes=16, seed: int = 0,
              depth_seed=None, probabilities=None, depths=None, nsamples: int = 1,
              gradient: bool = True, parameters=None, derivatives=None,
              control_variate: bool = False, reorth=None, tol=None, batch_size: int = 8,
              probe_start: int = 0, probe_comm=None, logdet_P=None) -> PTSSResult:
    """Estimate a real, zero-mean Gaussian process loss and its parameter scores.

    A includes observation noise. Pass a vector y of local observations.
    Each draw is shared across all terms, including the data solve. Both
    components of the gradient use the same finite endpoint, with a
    difference of quadratic forms for the data term. A fixed finite
    endpoint need not equal the exact likelihood or its gradient.
    """
    plan = _Probes(A, probes, seed, probe_start, probe_comm, P)
    law = _law(plan, base, maxiter, probabilities, depths, nsamples, depth_seed)
    limit, window, offset = _controls(plan, P, law.limit, reorth, True, logdet_P)

    def options():
        if not isinstance(gradient, bool) or not isinstance(control_variate, bool):
            raise TypeError("gradient and control_variate must be boolean")
        if not gradient and (control_variate or parameters is not None or derivatives is not None):
            raise ValueError("derivative options require gradient=True")
        if plan.dtype.kind != "f":
            raise TypeError("Gaussian process loss requires a real covariance")
        obs = np.asarray(y)
        if (obs.shape != (plan.nloc,) or obs.dtype.kind not in "fiu"
                or not np.isfinite(obs).all()):
            raise ValueError("y must be a finite real vector of local observations")
        rt = 32*np.finfo(plan.dtype).eps if tol is None else check_real(tol, "tol")
        return obs, float(rt), check_int(batch_size, "batch_size", 1)
    observations, rt, width = plan.all("loss options", options)
    plan.same((rt, width, gradient, control_variate), "loss options")
    # Keep the precision of the data solve independent of the probes. Empty
    # partitions do not select a precision for the global right-hand side.
    dtype = plan.dtype
    if dtype == np.float32:
        wide = bool(observations.size and np.result_type(dtype, observations.dtype) != dtype)
        if plan.group is not None:
            wide = any(plan.group.allgather(wide))
        if wide:
            dtype = np.dtype(float)
    observations = plan.all("observation precision", np.array, observations, dtype)
    diff = (_Differentials(plan, A, P, parameters, derivatives, control_variate)
            if gradient else None)
    keys = () if diff is None else diff.keys
    data, alpha, steps = plan.all("observations", _observations,
                                  plan, A, observations, P, law, diff, rt)
    if probe_comm is not None:
        plan.same(data, "replicated observation terms")

    def evaluate(Z, ids):
        count = len(ids)
        table = np.zeros((count, 1 + len(law.depths), 1 + len(keys)))
        lsteps = np.zeros(count, dtype=int)
        csteps = np.zeros(count, dtype=int)
        for j in range(count):
            T = _project(plan, A, Z[:, j], P, limit, window)
            table[j, :, 0] = plan.local("logdet prefixes", _prefixes, T, law, offset)
            lsteps[j] = 0 if T is None else T.steps
        if diff is not None:
            B = _factor(plan, P, Z)
            V = _factor(plan, P, Z, True)
            snaps = _snapshots(plan, A, B, P, law, rt)
            csteps[:] = snaps.steps
            products = diff.products(V)
            table[:, 0, 1:] = diff.forms(snaps.x_base, products) + diff.correction(V)
            for j, delta in enumerate(snaps.x_diff):
                table[:, j+1, 1:] = diff.forms(delta, products)
        return list(zip(table, lsteps, csteps))

    terms, lanczos, pcg = zip(*plan.map_batches(width, evaluate))
    result = PTSSResult(law, keys, data, np.asarray(terms), .5*plan.n*np.log(2.*np.pi),
                        alpha, steps, np.asarray(pcg), np.asarray(lanczos),
                        np.arange(plan.count, dtype=np.int64)+plan.start,
                        plan.seed if plan.kind == "random" else None, control_variate, offset)
    _ = result.draws
    return result
