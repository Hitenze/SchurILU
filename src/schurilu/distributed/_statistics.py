"""Collective Krylov data with local vectors and replicated scalar statistics."""
from __future__ import annotations

from array import array
from cmath import isfinite
from collections import deque
from math import frexp, ldexp, sqrt
from typing import Any, Optional

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse

from schurilu._operators import checked, scale_power2
from schurilu._params import check_int
from schurilu.krylov import LanczosResult, PCGSnapshots
from schurilu.krylov._common import _scaled_matrix, block_rhs, rhs, working_dtype
from schurilu.krylov.planczos import _check_entries
from schurilu.krylov.snapshots import _Recorder, _sample, snapshot_tolerance
from . import _messages
from ._halo import private_comm
from ._layout import _mpi
from ._operator import as_row_operator
from ._pcg import _normalized, _pcg, _preconditioner_signature, _require_hermitian


def _needs_arrays(op, name):
    if op.device is not None:
        raise NotImplementedError(f"{name} needs a matrix that takes NumPy arrays, "
                                  f"got one on {op.device}")


def pcg_snapshots(A, b, M=None, *, base: int, maxiter: int, depths=None,
                  probabilities=None, nsamples: int = 1, seed: int = 0,
                  tol=None, atol=0., backend: Optional[str] = None, comm=None) -> PCGSnapshots:
    """Collect the same PCG depths on every rank, retaining only local rows."""
    op = as_row_operator(A, comm=comm)
    rows = op.layout

    def prepare():
        _needs_arrays(op, "pcg_snapshots")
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


def _local(rows, func):
    """Allocate and compute vectors without floating point warnings.

    A failure is raised on all ranks. Outside such a call a rank that runs out of memory
    would leave the others waiting. The reductions of `rows` and `_scaled` check a function
    that computes their argument in the same way.
    """
    def quiet():
        with np.errstate(all="ignore"):
            return func()
    return rows.checked("Lanczos vectors", quiet)


def _scaled(rows, compute):
    """Return x = compute() and the exponent of its largest component on all ranks."""
    x = error = None
    peak = array("d", (0., 0.))    # the second number tells the other ranks of a failure
    try:
        with np.errstate(all="ignore"):
            x = compute()
            parts = (x.real, x.imag) if np.iscomplexobj(x) else (x,)
            largest = np.max([np.max(np.abs(p), initial=0.) for p in parts])
        peak[0] = np.inf if np.isnan(largest) else largest    # MPI.MAX can drop NaN
    except Exception as exc:
        error, peak[1] = exc, 1.
    if rows.size > 1:
        mpi = _mpi()
        rows.comm.Allreduce(mpi.IN_PLACE, peak, op=mpi.MAX)
    if peak[1]:
        rows.agree(error, "Lanczos vectors")
    return x, frexp(peak[0])[1]


def _check_row_entries(A, name, limit=.05, real=False, entrywise=False):
    """Reject explicit rows with ||A - A*|| above limit ||A||, as in serial Lanczos.

    The norm is the Frobenius norm or, entrywise, the largest entry.
    """
    X: Any = getattr(A, "_local_rows", None)
    if X is None or not (real or X.dtype.kind == "c"):
        return
    rows = A.layout
    cuts = list(zip(rows.offsets[:-1], rows.offsets[1:]))
    values = X.data if issparse(X) else X
    # Entries of size one at most keep the squares in range on every rank.
    _, shift = _scaled(rows, lambda: values)

    def split():
        S = _scaled_matrix(X, np.complex128 if X.dtype.kind == "c" else np.float64, shift)
        blocks = [S[:, i:j] for i, j in cuts]
        for block in blocks if issparse(S) else []:
            block.sum_duplicates()
        return blocks, [Y.conj().T for Y in blocks]

    def squares(received):
        parts = [Y.data if issparse(Y) else np.ravel(Y)
                 for block, adjoint in zip(blocks, received) for Y in (block - adjoint, block)]
        if entrywise:
            sizes = [float(np.max(np.abs(y), initial=0.)) for y in parts]
            return max(sizes[::2]), max(sizes[1::2])
        sizes = [float(norm(y))**2 if y.size else 0. for y in parts]
        return np.array([sum(sizes[::2]), sum(sizes[1::2])])

    with np.errstate(all="ignore"):
        blocks, adjoints = rows.checked("Hermitian check", split)
        received = _messages.alltoall(private_comm(rows.comm), adjoints)
        sizes = rows.checked("Hermitian check", squares, received)
        skew, size = (map(rows.max, sizes) if entrywise else map(sqrt, rows.sum(sizes)))
    if skew > limit * size:
        kind = "Hermitian" if X.dtype.kind == "c" else "symmetric"
        raise ValueError(f"{name} is not {kind}" if entrywise else f"{name} must be {kind}")


def _rounding_error(rows, apply, x):
    """Norm of apply(x) - apply(u) - apply(x - u) for a random u of the size of x."""
    def random():
        bits = np.random.PCG64(0).advance(rows.start)
        return (np.random.Generator(bits).random(rows.nloc) - .5).astype(x.dtype)

    u = _local(rows, random)
    with np.errstate(all="ignore"):
        factor = rows.norm(x) / rows.norm(u)
    u = _local(rows, lambda: u * factor)
    v = _local(rows, lambda: x - u)
    y, yu, yv = apply(x), apply(u), apply(v)
    with np.errstate(all="ignore"):
        return rows.norm(lambda: y - yu - yv)


def _ldexp(x, exponent):
    """x * 2**exponent without an array. A rank that ran out of memory for one would be alone."""
    try:
        return ldexp(x, exponent)
    except OverflowError:
        return x * np.inf


def _is_real(rows, value, x, y, apply, exponent=0, definite=False):
    """Accept rounding in value = x* y for y = apply(x) / 2**exponent."""
    imag, size = abs(value.imag), rows.norm(x)
    # The rounding of a solve has a complex part of about a tenth of eps * cond.
    limit = .5 * (abs(value.real) if definite else size * rows.norm(y))
    if not isfinite(value) or imag <= limit:
        return isfinite(value)
    # For x close to the null space y is only rounding error.
    return bool(imag <= 10. * size * _ldexp(_rounding_error(rows, apply, x), -exponent))


def _direction(rows, compute, solve):
    """Normalize x = compute() in the inner product of the inverse. None for x = 0."""
    # Scale each vector independently before taking an inner product. The
    # original exponents can exceed the range of a squared vector norm.
    x, e = _scaled(rows, compute)
    q: Any = None
    z: Any = None

    def left():
        nonlocal q
        q = _normalized(x, e)
        return q

    def right():
        nonlocal z
        z = _normalized(z, f)
        return z

    def inverse(v):
        if solve is None:
            return v
        # M can overwrite its input and communicate, so agree on the copy before the call.
        v = _local(rows, v.copy)
        return rows.checked("Lanczos inverse", lambda: solve(v).copy())
    with np.errstate(all="ignore"):
        if rows.norm(left) == 0.:
            return None
    z = inverse(q)
    z, f = _scaled(rows, lambda: z)
    with np.errstate(all="ignore"):
        energy = rows.dot(q, right)
    if not _is_real(rows, energy, q, z, inverse, f, True) or energy.real <= 0:
        raise ValueError("M must apply a positive definite Hermitian inverse")
    half, odd = divmod(f, 2)
    # Reductions accumulate in float64. Do not silently promote q and z,
    # which would apply a double-precision check to a single-precision M.
    length = sqrt(_ldexp(energy.real, odd))
    q, z = _local(rows, lambda: (scale_power2(q / length, -half),
                                 scale_power2(z / length, f-half)))
    return q, z, _ldexp(length, e+half)


def lanczos_tridiagonal(A, v0, M=None, m: int = 50, *, reorth: Optional[int] = None,
                         comm: Any = None) -> LanczosResult:
    """Preconditioned Lanczos on local rows. Projection entries are replicated."""
    op = as_row_operator(A, comm=comm)
    rows = op.layout

    def prepare():
        _needs_arrays(op, "lanczos_tridiagonal")
        v = rhs(v0)
        if len(v) != rows.nloc or rows.n < 1:
            raise ValueError("v0 must have the local rows of a nonempty vector")
        _require_hermitian(A, op.dtype, "A must be Hermitian")
        if M is not None:
            _require_hermitian(M, np.dtype(getattr(M, "dtype", op.dtype)), "M must be Hermitian")
        preconditioner = _preconditioner_signature(rows, M)
        _check_entries(M, "M")
        limit = min(check_int(m, "m", 1), rows.n)
        window = limit if reorth is None else min(check_int(reorth, "reorth"), limit)
        dtype = working_dtype(op, v, M)
        if dtype.char not in "fdFD":
            raise TypeError("expected a real or complex floating point vector")
        solve = None if M is None else checked(M, rows.nloc, dtype, owned=True)
        return v.astype(dtype, copy=False), limit, window, solve, preconditioner
    v, limit, window, solve, preconditioner = rows.checked("Lanczos options", prepare)
    rows.require_same((limit, window, v.dtype.str, preconditioner), "Lanczos controls")
    _check_row_entries(op, "A")
    _check_row_entries(M, "M")
    initial = _direction(rows, lambda: v, solve)
    if initial is None:
        raise ValueError("v0 must be nonzero")
    q, z, beta = initial
    weight = float(beta)*float(beta)
    if not 0 < weight < np.inf:
        raise FloatingPointError("initial quadratic form is outside float64 range")
    history: Any = deque(maxlen=window)
    previous: Any = None
    w: Any = None
    d: list[float] = []
    e: list[float] = []
    eps = np.finfo(v.dtype).eps

    def product(x):
        y = op.matvec(_local(rows, x.copy))
        return _local(rows, y.copy)

    def first():
        nonlocal w
        w = w.copy()
        return w if previous is None else subtract(e[-1], previous)

    def subtract(factor, x):
        w[:] -= factor * x
        return w
    for j in range(limit):
        history.append((q, z))
        w = op.matvec(_local(rows, z.copy))
        with np.errstate(all="ignore"):
            alpha = rows.dot(z, first)
        if not _is_real(rows, alpha, z, w, product):
            raise ValueError("operator must be Hermitian with finite products")
        d.append(alpha.real)
        if j+1 == limit:
            break
        factor, x = alpha.real, q
        for qi, zi in history:
            with np.errstate(all="ignore"):
                factor, x = rows.dot(zi, lambda: subtract(factor, x)), qi
        direction = _direction(rows, lambda: subtract(factor, x), solve)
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

    def coefficients():
        diag, offdiag = np.asarray(d, dtype=dt), np.asarray(e, dtype=dt)
        if not (np.isfinite(diag).all() and np.isfinite(offdiag).all()):
            raise FloatingPointError("Lanczos coefficients are not finite")
        return diag, offdiag

    diag, offdiag = rows.checked("Lanczos coefficients", coefficients)
    return LanczosResult(diag, offdiag, weight, reason, window, "mpi")
