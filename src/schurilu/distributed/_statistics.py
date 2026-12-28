"""Collective Krylov data with local vectors and replicated scalar statistics."""
from __future__ import annotations

from collections import deque
from typing import Any, Optional

import numpy as np

from schurilu._operators import checked, scale_power2
from schurilu._params import check_int
from schurilu.krylov import LanczosResult, PCGSnapshots
from schurilu.krylov._common import block_rhs, rhs, working_dtype
from schurilu.krylov.snapshots import _Recorder, _sample, snapshot_tolerance
from ._operator import as_row_operator
from ._pcg import _normalized, _pcg, _powers, _preconditioner_signature, _require_hermitian


def pcg_snapshots(A, b, M=None, *, base: int, maxiter: int, depths=None,
                  probabilities=None, nsamples: int = 1, seed: int = 0,
                  tol=None, atol=0., backend: Optional[str] = None, comm=None) -> PCGSnapshots:
    """Collect the same PCG depths on every rank, retaining only local rows."""
    op = as_row_operator(A, comm=comm)
    rows = op.layout

    def prepare():
        B = block_rhs(b)
        if len(B) != rows.nloc or not rows.n or (B.ndim == 2 and not B.shape[1]):
            raise ValueError("b must have local rows of a nonempty problem")
        sample = _sample(base, maxiter, depths, probabilities, nsamples, seed)
        shape = (len(B), 1) if B.ndim == 1 else B.shape
        dtype = working_dtype(op, B, M)
        return sample, shape, dtype, np.ndim(b) == 1
    data, shape, dtype, vector = rows.checked("snapshot inputs", prepare)
    rows.require_same((data, shape[1], dtype.str, vector), "sampled depths and columns")
    rec = rows.checked("snapshot storage", _Recorder, data, shape, dtype, vector)

    def observe(step, X, ids):
        rec.steps[ids] = step
        if step in rec.saved:
            rec.saved[step][:, :] = X

    # Keep the original operator's Hermitian declarations for PCG validation.
    x, status = _pcg(A, b, M=M, method="pseudo", maxiter=int(rec.depths[-1]),
                     tol=snapshot_tolerance(tol, dtype), atol=atol, backend=backend, comm=comm, _observe=observe)
    return rows.checked("finish snapshots", rec.finish, x, status)


def _operator_size(rows, apply, dtype):
    """Estimate the norm of an operator by two power steps, as size * 2**exponent."""
    bits = np.random.PCG64(0).advance(rows.start)
    x = (np.random.Generator(bits).random(rows.nloc) - .5).astype(dtype)
    for _ in range(2):
        x = apply((x / rows.norm(x)).astype(dtype, copy=False))
        exponent = int(_powers(rows, x[:, None])[0])
        x = _normalized(x, exponent)
        size = rows.norm(x)
        if not size:
            break
    return size, exponent


def _is_real(rows, value, x, y, apply, exponent=0):
    """Accept rounding in value = x* y for y = apply(x) / 2**exponent."""
    imag, limit = abs(value.imag), float(np.sqrt(np.finfo(x.dtype).eps)) * rows.norm(x)
    if not np.isfinite(value) or imag <= limit * rows.norm(y):
        return bool(np.isfinite(value))
    # For x close to the null space y is mostly rounding error,
    # which has the size of the operator.
    size, shift = _operator_size(rows, apply, x.dtype)
    return bool(imag <= limit * rows.norm(x) * np.ldexp(size, shift - exponent))


def _direction(rows, x, solve):
    # Scale each vector independently before taking an inner product. The
    # original exponents can exceed the range of a squared vector norm.
    e = int(_powers(rows, x[:, None])[0])
    q = _normalized(x, e)
    if rows.norm(q) == 0.:
        return None

    def inverse(v):
        return v.copy() if solve is None else rows.checked("Lanczos inverse", solve, v.copy()).copy()
    z = inverse(q)
    f = int(_powers(rows, z[:, None])[0])
    z = _normalized(z, f)
    with np.errstate(under="ignore"):
        energy = rows.dot(q, z)
    if not _is_real(rows, energy, q, z, inverse, f) or energy.real <= 0:
        raise ValueError("M must apply a positive definite Hermitian inverse")
    half, odd = divmod(f, 2)
    # Reductions accumulate in float64. Do not silently promote q and z,
    # which would apply a double-precision check to a single-precision M.
    norm = float(np.sqrt(np.ldexp(energy.real, odd)))
    with np.errstate(under="ignore"):
        return (scale_power2(q / norm, -half), scale_power2(z / norm, f-half),
                float(np.ldexp(norm, e+half)))


def lanczos_tridiagonal(A, v0, M=None, m: int = 50, *, reorth: Optional[int] = None,
                         comm: Any = None) -> LanczosResult:
    """Preconditioned Lanczos on local rows. Projection entries are replicated."""
    op = as_row_operator(A, comm=comm)
    rows = op.layout

    def prepare():
        v = rhs(v0)
        if len(v) != rows.nloc or rows.n < 1:
            raise ValueError("v0 must have the local rows of a nonempty vector")
        _require_hermitian(A, op.dtype, "A must be Hermitian")
        if M is not None:
            _require_hermitian(M, np.dtype(getattr(M, "dtype", op.dtype)), "M must be Hermitian")
        preconditioner = _preconditioner_signature(rows, M)
        limit = min(check_int(m, "m", 1), rows.n)
        window = limit if reorth is None else min(check_int(reorth, "reorth"), limit)
        dtype = working_dtype(op, v, M)
        if dtype.char not in "fdFD":
            raise TypeError("expected a real or complex floating point vector")
        solve = None if M is None else checked(M, rows.nloc, dtype)
        return v.astype(dtype, copy=False), limit, window, solve, preconditioner
    v, limit, window, solve, preconditioner = rows.checked("Lanczos options", prepare)
    rows.require_same((limit, window, v.dtype.str, preconditioner), "Lanczos controls")
    initial = _direction(rows, v, solve)
    if initial is None:
        raise ValueError("v0 must be nonzero")
    q, z, beta = initial
    weight = float(beta)*float(beta)
    if not 0 < weight < np.inf:
        raise FloatingPointError("initial quadratic form is outside float64 range")
    history: Any = deque(maxlen=window)
    previous = None
    d: list[float] = []
    e: list[float] = []
    eps = np.finfo(v.dtype).eps

    def product(x):
        return op.matvec(x.copy()).copy()
    for j in range(limit):
        history.append((q, z))
        w = product(z)
        with np.errstate(under="ignore"):
            if previous is not None:
                w -= e[-1] * previous
            alpha = rows.dot(z, w)
            if not _is_real(rows, alpha, z, w, product):
                raise ValueError("operator must be Hermitian with finite products")
            d.append(alpha.real)
            if j+1 == limit:
                break
            w -= alpha.real * q
            for qi, zi in history:
                w -= rows.dot(zi, w) * qi
        direction = _direction(rows, w, solve)
        if direction is None:
            break
        previous = q
        q, z, beta = direction
        if beta <= eps*(abs(alpha) + (e[-1] if j else 0.)):
            break
        e.append(beta)
    reason = "invariant_subspace" if len(d) < limit else (
        "dimension" if limit == rows.n else "steps")
    dt = np.finfo(v.dtype).dtype
    diag, offdiag = np.asarray(d, dtype=dt), np.asarray(e, dtype=dt)
    if not (np.isfinite(diag).all() and np.isfinite(offdiag).all()):
        raise FloatingPointError("Lanczos coefficients are not finite")
    return LanczosResult(diag, offdiag, weight, reason, window, "mpi")
