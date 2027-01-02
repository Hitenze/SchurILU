"""Hutchinson traces and stochastic Lanczos quadrature."""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.sparse import issparse

from schurilu._operators import belongs, own_method
from schurilu._params import check_int

from ._lanczos import lanczos
from ._probes import TraceEstimate, _Probes, _real


def _factor(plan, P, x, inverse=False):
    v = plan.local("preconditioning input", x.copy)
    if P is None:
        return v
    blocks = own_method(P.factor) or (getattr(P, "accepts_blocks", False) and
                                      belongs(P, "accepts_blocks", "factor"))

    def factor():
        if blocks:
            return P.factor(v, inverse_transpose=inverse)
        return np.column_stack([np.array(P.factor(c.copy(), inverse_transpose=inverse))
                                for c in v.T])
    out = plan.local("preconditioning factor", factor)

    def check():
        a = np.asarray(out)
        if (a.shape != x.shape or a.dtype.kind not in "fiuc" or
                not np.can_cast(a.dtype, plan.dtype, casting="same_kind") or
                not np.isfinite(a).all()):
            raise ValueError("P.factor must preserve shape and return finite compatible values")
        return np.array(a, dtype=plan.dtype, copy=True)
    return plan.local("preconditioning factor", check)


def _width(plan, batch_size, A=None):
    """By default 8 probes together, or one for a SciPy matrix, which gains nothing from blocks."""
    if batch_size is None:
        batch_size = 1 if issparse(A) else 8
    width = plan.all("batch_size", check_int, batch_size, "batch_size", 1)
    plan.same(width, "batch_size")
    return width


def _controls(plan, P, m, reorth, determinant, logdet_P):
    def check():
        limit = check_int(m, "m", 1)
        window = reorth if reorth is None else check_int(reorth, "reorth")
        if P is None and logdet_P is not None:
            raise ValueError("logdet_P requires P")
        if P is not None:
            if not callable(getattr(P, "factor", None)) or not callable(getattr(P, "solve", None)):
                raise TypeError("preconditioned probes require P.factor and P.solve")
            if plan.rows is not None and getattr(P, "layout", None) is None:
                raise TypeError("P must act on all rows of A and have its layout")
            if determinant and logdet_P is None and not callable(getattr(P, "logdet", None)):
                raise TypeError("provide P.logdet() or an explicit logdet_P")
        given = None if logdet_P is None else _real(logdet_P, "logdet_P")
        return limit, window, determinant, given
    data = plan.all("quadrature options", check)
    plan.same(data, "quadrature options")
    offset = 0.
    if determinant and P is not None:
        offset = data[3]
        if offset is None:
            offset = plan.all("log determinant of P", lambda: _real(P.logdet(), "P.logdet()"))
            plan.same(offset, "log determinant of P")
    return data[0], data[1], offset


def _estimate(A, function, P, probes, seed, m, reorth, batch_size, probe_start, probe_comm,
              determinant=False, logdet_P=None):
    plan = _Probes(A, probes, seed, probe_start, probe_comm, P)
    limit, window, offset = _controls(plan, P, m, reorth, determinant, logdet_P)
    width = _width(plan, batch_size, A)
    if determinant:
        def function(nodes):
            if nodes[0] <= np.finfo(float).eps * nodes[-1]:
                raise np.linalg.LinAlgError("logdet requires positive Ritz values above rounding "
                                            f"errors, got {nodes[0]:.1e} to {nodes[-1]:.1e}")
            return np.log(nodes)

    def value(T):
        if T is None:
            return offset, 0, 0.
        q = _real(T.quadrature(function), "quadrature")
        # An invariant subspace gives the exact value, and so do n orthogonal directions.
        if T.steps < min(limit, plan.n) or T.steps == plan.n <= T.reorth:
            return offset + q, T.steps, 0.
        if T.steps == 1:
            return offset + q, 1, np.inf
        try:
            with np.errstate(all="ignore"):
                half = _real(T.quadrature(function, T.steps//2), "quadrature")
        except ValueError:    # a pole at a Ritz value of the first half
            half = -np.inf
        return offset + q, T.steps, q - half

    def evaluate(B, ids):
        results = lanczos(plan, A, P, _factor(plan, P, B), limit, window)
        return plan.local("quadrature", lambda: [value(T) for T in results])
    samples, steps, tail = zip(*plan.map_batches(width, evaluate))
    return plan.result(samples, steps, offset, tail)


def slq(A, function, *, P=None, probes=16, seed: int = 0, m: int = 50,
        reorth: Optional[int] = None, batch_size: Optional[int] = None, probe_start: int = 0,
        probe_comm=None) -> TraceEstimate:
    """Estimate tr(f(A)) or, with P = F F*, tr(f(F^-1 A F^-*)).

    The vectorized function must return one real value per node. For an
    estimate of log det A including the preconditioner use `logdet`. Supply
    an integer probe count, a (local_n, count) array of isotropic probes
    or 'basis' for a deterministic sum over all coordinate directions.
    """
    return _estimate(A, function, P, probes, seed, m, reorth, batch_size, probe_start, probe_comm)


def logdet(A, *, P=None, probes=16, seed: int = 0, m: int = 50,
           reorth: Optional[int] = None, batch_size: Optional[int] = None, probe_start: int = 0,
           probe_comm=None, logdet_P=None) -> TraceEstimate:
    """Estimate log det A for a Hermitian positive definite operator.

    P must implement solve, factor and either logdet() or an independently
    supplied logdet_P. Distribute A by rows, or set probe_comm on identical
    local copies to split the probes among ranks.
    """
    return _estimate(A, None, P, probes, seed, m, reorth, batch_size, probe_start, probe_comm,
                     True, logdet_P)


def trace(A, *, probes=16, seed: int = 0, batch_size: Optional[int] = None,
          probe_start: int = 0, probe_comm=None) -> TraceEstimate:
    """Estimate tr(A) with one Hermitian quadratic form per probe."""
    plan = _Probes(A, probes, seed, probe_start, probe_comm, symmetric=False)
    width = _width(plan, batch_size, A)

    def product(X):
        return plan.product(A, X, plan.dtype)

    def evaluate(B, ids):
        return plan.forms(product, B, product(B), "A")

    return plan.result(plan.map_batches(width, evaluate), np.ones(plan.count, dtype=int))
