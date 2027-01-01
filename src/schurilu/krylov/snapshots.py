"""Selected, independently stopped PCG iterates for randomized truncation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from schurilu._params import check_int

from ._common import _solve_block, block_rhs, parallel_inputs, working_dtype
from ._vectors import require_serial
from .pcg import _pcg


@dataclass(frozen=True)
class PCGSnapshots:
    """Samples, probabilities, baseline and increments in original units.

    The sample axis is first. A vector retains one dimension in x_base,
    a block retains its two dimensions. steps and info are per column.
    """

    x_base: np.ndarray
    x_prev: np.ndarray
    x_diff: np.ndarray
    samples: np.ndarray
    prob: np.ndarray
    steps: np.ndarray
    info: np.ndarray
    base: int
    maxiter: int

    def estimate(self) -> np.ndarray:
        """Average single-sample corrections targeting the finite maxiter iterate."""
        weights = self.prob.reshape((-1,) + (1,) * self.x_base.ndim)
        return self.x_base + (self.x_diff / weights).mean(axis=0)


def _sample(base, maxiter, depths, probabilities, nsamples, seed):
    base = check_int(base, "base")
    maxiter = check_int(maxiter, "maxiter", base+1)
    if maxiter > np.iinfo(np.int64).max:
        raise ValueError("maxiter is outside int64 range")
    seed = check_int(seed, "seed")
    nsamples = check_int(nsamples, "nsamples", 1)
    m = maxiter - base
    p = None
    if probabilities is not None:
        p = np.asarray(probabilities)
        if p.shape != (m,) or p.dtype.kind not in "fiu" or not np.isfinite(p).all() or (p <= 0).any():
            raise ValueError("probabilities must give positive weight to every depth after base")
        p = p.astype(float)
        p /= p.max()
        p /= p.sum()
        if not np.all(p > 0.):
            raise ValueError("probabilities are not representable in float64")
    if depths is None:
        ids = np.random.default_rng(seed).choice(m, size=nsamples, p=p)
        samples = ids.astype(np.int64) + base + 1
    else:
        if nsamples != 1:
            raise ValueError("specify either depths or nsamples")
        a = np.atleast_1d(depths)
        if (a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or
                (a <= base).any() or (a > maxiter).any()):
            raise ValueError("depths must contain integers in (base, maxiter]")
        samples = np.array(a, np.int64, copy=True)
    prob = np.full(len(samples), 1./m) if p is None else p[samples - base - 1]
    return base, maxiter, samples, prob


class _Recorder:
    """Share stored iterates across repeated samples, then extend terminated paths."""

    def __init__(self, data, shape, dtype, vector):
        self.base, self.maxiter, self.samples, self.prob = data
        self.depths = np.unique(np.r_[self.base, self.samples, self.samples-1]).astype(np.int64)
        self.vector = vector
        self.saved = {int(i): np.zeros(shape, dtype=dtype) for i in self.depths}
        self.steps = np.zeros(shape[1], dtype=np.int64)

    def record(self, column, step, x):
        self.steps[column] = step
        if step in self.saved:
            self.saved[step][:, column] = x

    def finish(self, x, info):
        status = np.atleast_1d(info)
        if np.any(status < 0):
            raise np.linalg.LinAlgError("PCG breakdown before the requested snapshots")
        solution = x.reshape(self.saved[self.base].shape)
        for level, values in self.saved.items():
            stopped = self.steps < level
            values[:, stopped] = solution[:, stopped]
        base = self.saved[self.base]
        previous = np.stack([self.saved[i-1] for i in self.samples])
        increments = np.stack([self.saved[i] for i in self.samples]) - previous
        if self.vector:
            base, previous, increments = base[:, 0], previous[:, :, 0], increments[:, :, 0]
        return PCGSnapshots(base, previous, increments, self.samples, self.prob, self.steps,
                            status, self.base, self.maxiter)


def snapshot_tolerance(tol, dtype):
    return 32*float(np.finfo(dtype).eps) if tol is None else tol


def pcg_snapshots(A, b, M=None, *, base: int, maxiter: int, depths=None,
                  probabilities=None, nsamples: int = 1, seed: int = 0,
                  tol=None, atol=0., backend: Optional[str] = None) -> PCGSnapshots:
    """Collect selected PCG increments in a single run from zero.

    Each column has an independent scalar recurrence, even when products
    are batched. Sample j targets x_j - x_{j-1}. The first sampleable
    depth is base+1. Positive weights are normalized over the whole tail.
    Supplying explicit depths allows deterministic quadrature/testing.
    The recurrence stops at the largest sampled depth or at a relative
    residual of tol, by default 32 eps of the working precision. With tol=0
    it can break down on rounding errors after convergence.
    """
    require_serial("use schurilu.distributed.pcg_snapshots", A=A, M=M)
    data = _sample(base, maxiter, depths, probabilities, nsamples, seed)
    B = block_rhs(b)
    if not B.size:
        raise ValueError("b must contain at least one nonempty right-hand side")
    if B.ndim == 1:
        B = B[:, None]
    dtype = working_dtype(A, B, M)
    tol = snapshot_tolerance(tol, dtype)
    recorder = _Recorder(data, B.shape, dtype, np.ndim(b) == 1)
    op, runtime = parallel_inputs(A, M)
    x, info = _solve_block(_pcg, op, M, B, None, dtype, tol, atol, int(recorder.depths[-1]),
                           0, None, backend, runtime, snapshots=(recorder.depths, recorder.record))
    return recorder.finish(x, info)
