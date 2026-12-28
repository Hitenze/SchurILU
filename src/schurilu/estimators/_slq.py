"""Hutchinson traces and stochastic Lanczos quadrature."""
from __future__ import annotations

from typing import Optional

import numpy as np

from schurilu import distributed, krylov
from schurilu._operators import on_columns
from schurilu._params import check_int
from schurilu.distributed._statistics import _operator_size as _row_operator_size
from schurilu.krylov.planczos import _operator_size

from ._probes import TraceEstimate, _Probes, _real


def _log(nodes):
    if np.any(nodes <= 0.):
        raise np.linalg.LinAlgError("logdet requires positive Ritz values")
    return np.log(nodes)


def _factor(plan, P, x, inverse=False):
    if P is None:
        return x.copy()

    def apply():
        a = np.asarray(P.factor(x.copy(), inverse_transpose=inverse))
        if (a.shape != x.shape or a.dtype.kind not in "fiuc" or
                not np.can_cast(a.dtype, plan.dtype, casting="same_kind") or
                not np.isfinite(a).all()):
            raise ValueError("P.factor must preserve shape and return finite compatible values")
        return np.array(a, dtype=plan.dtype, copy=True)

    return plan.local("preconditioning factor", apply)


def _controls(plan, P, m, reorth, determinant, logdet_P):
    def check():
        limit = check_int(m, "m", 1)
        window = reorth if reorth is None else check_int(reorth, "reorth")
        if P is None and logdet_P is not None:
            raise ValueError("logdet_P requires P")
        if P is not None:
            if not callable(getattr(P, "factor", None)) or not callable(getattr(P, "solve", None)):
                raise TypeError("preconditioned probes require P.factor and P.solve")
            if determinant and logdet_P is None and not callable(getattr(P, "logdet", None)):
                raise TypeError("provide P.logdet() or an explicit logdet_P")
        return limit, window, determinant, (None if logdet_P is None else _real(logdet_P, "logdet_P"))
    data = plan.all("quadrature options", check)
    plan.same(data, "quadrature options")
    offset = 0.
    if determinant and P is not None:
        offset = data[3]
        if offset is None:
            offset = plan.all("log determinant of P", lambda: _real(P.logdet(), "P.logdet()"))
            plan.same(offset, "log determinant of P")
    return data[0], data[1], offset


def _project(plan, A, v, P, m, window):
    if plan.kind == "explicit":
        # Squaring a tiny nonzero probe can underflow before Lanczos
        # normalizes it. Only an exactly zero column skips the recurrence.
        nonzero = np.any(v)
        if plan.rows is not None:
            nonzero = plan.rows.max(nonzero)
        if not nonzero:
            return None
    start = _factor(plan, P, v)
    lanczos = (krylov if plan.rows is None else distributed).lanczos_tridiagonal
    return lanczos(A, start, M=P, m=m, reorth=window)


def _estimate(A, function, P, probes, seed, m, reorth, probe_start, probe_comm,
              determinant=False, logdet_P=None):
    plan = _Probes(A, probes, seed, probe_start, probe_comm, P)
    limit, window, offset = _controls(plan, P, m, reorth, determinant, logdet_P)

    def evaluate(B, ids):
        T = _project(plan, A, B[:, 0], P, limit, window)
        if T is None:
            return [(offset, 0)]
        q = _real(T.quadrature(function), "quadrature")
        return [(offset + q, T.steps)]
    items = plan.map_batches(1, evaluate)
    samples, steps = zip(*items)
    return plan.result(samples, steps, offset)


def slq(A, function, *, P=None, probes=16, seed: int = 0, m: int = 50,
        reorth: Optional[int] = None, probe_start: int = 0, probe_comm=None) -> TraceEstimate:
    """Estimate tr(f(A)) or, with P = F F*, tr(f(F^-1 A F^-*)).

    The vectorized function must return one real value per node. For an
    estimate of log det A including the preconditioner use `logdet`. Supply
    an integer probe count, a (local_n, count) array of isotropic probes
    or 'basis' for a deterministic sum over all coordinate directions.
    """
    return _estimate(A, function, P, probes, seed, m, reorth, probe_start, probe_comm)


def logdet(A, *, P=None, probes=16, seed: int = 0, m: int = 50,
           reorth: Optional[int] = None, probe_start: int = 0,
           probe_comm=None, logdet_P=None) -> TraceEstimate:
    """Estimate log det A for a Hermitian positive definite operator.

    P must implement solve, factor and either logdet() or an independently
    supplied logdet_P. Distribute A by rows, or set probe_comm on identical
    local copies to split the probes among ranks.
    """
    return _estimate(A, _log, P, probes, seed, m, reorth, probe_start, probe_comm, True, logdet_P)


def trace(A, *, probes=16, seed: int = 0, batch_size: int = 8,
          probe_start: int = 0, probe_comm=None) -> TraceEstimate:
    """Estimate tr(A) with one Hermitian quadratic form per probe."""
    plan = _Probes(A, probes, seed, probe_start, probe_comm)
    width = plan.all("probe batch size", check_int, batch_size, "batch_size", 1)
    plan.same(width, "probe batch size")
    apply = plan.all("trace operator", on_columns, A, plan.nloc, plan.dtype, False)

    def product(x):
        return plan.local("trace product", apply, x[:, None])[:, 0]

    def operator_size():
        if plan.rows is None:
            return np.ldexp(*_operator_size(product, plan.nloc, plan.dtype))
        return np.ldexp(*_row_operator_size(plan.rows, product, plan.dtype))

    def evaluate(B, ids):
        Y = plan.local("trace product", apply, B)
        dt = np.result_type(Y, np.float64)
        v = np.einsum("ij,ij->j", B.conj(), Y, dtype=dt)
        if plan.rows is not None:
            v = plan.rows.sum(v)
        # The local parts of a Hermitian quadratic form can be complex.
        # Test the global form against the same roundoff scale as Lanczos.
        if np.any(v.imag):
            size = plan.column_norms(B)
            limit = np.sqrt(np.finfo(plan.dtype).eps)*size
            valid = np.abs(v.imag) <= limit*plan.column_norms(Y)
            if np.isfinite(v).all() and not valid.all():
                valid = np.abs(v.imag) <= limit*size*operator_size()
            if not valid.all():
                raise ValueError("trace requires a Hermitian operator")
        return v.real

    return plan.result(plan.map_batches(width, evaluate), np.ones(plan.count, dtype=int))
