"""Collective PCG with shared block spaces or independent recurrences."""

from __future__ import annotations

from math import isfinite
from types import SimpleNamespace
from typing import Any, Callable, Optional, Tuple

import numpy as np
from scipy.sparse import issparse

from schurilu import backend as _backend
from schurilu._operators import checked, scale_power2, takes_blocks
from schurilu.krylov import _shared
from schurilu.krylov._common import _scaled_matrix, add_scaled, iteration_limit, use_block
from schurilu.krylov._vectors import (
    TorchVectors, Vectors, blocks_and_tolerances, columns_only, limit_shift, rows_within,
    torch_module,
)

from ._block_pcg import BlockCG, _Breakdown
from ._layout import _gathered
from ._operator import RowOperator, as_row_operator


def pcg(A: Any, b: Any, x0: Any = None, M: Any = None, tol: Any = 1e-6,
        maxiter: int = 1000, atol: Any = None, callback: Optional[Callable] = None, *,
        method: str = "auto", block_size: Optional[int] = None, backend: Optional[str] = None,
        comm: Any = None) -> Tuple[np.ndarray, Any]:
    """Solve a Hermitian positive definite row-distributed system collectively.

    Supply local rows of b and x0. The result is a local solution and a global
    status per column. Zero means verified convergence, a positive number is
    the iteration count at the limit (at least one), and -i signals breakdown
    at iteration i. A vector or single column returns a vector and an integer.

    `M.solve` applies an approximate inverse. Set `M.accepts_blocks=True` to
    let it consume several active columns. Auto selects block CG for two or
    more columns, grouping up to block_size (default 8) at a time. The pseudo
    method shares products while keeping independent search directions.
    Callbacks receive global residual norms after each iteration on every rank.
    """
    return _pcg(A, b, x0, M, tol, maxiter, atol, callback, method=method,
                block_size=block_size, backend=backend, comm=comm)


def _require_hermitian(A, dtype, message):
    owner = getattr(A, "__self__", None)
    if owner is not None and getattr(A, "__name__", None) in ("solve", "matvec", "__call__"):
        A = owner    # M=P.solve is the same as M=P
    markers = ("is_hermitian",) if dtype.kind == "c" else ("is_symmetric", "is_hermitian")
    for marker in markers:
        declared = getattr(A, marker, None)
        if declared is not None and not declared:
            raise ValueError(message)


def _preconditioner_signature(rows, M):
    """Validate ownership and distinguish local actions from collective solves."""
    if M is None:
        return None
    if (not rows.compatible(getattr(M, "layout", None) or rows_within(M) or rows)
            or not rows.compatible(getattr(M, "column_layout", rows))):
        raise ValueError("preconditioner layout must match A")
    distributed = getattr(M, "layout", None) is not None
    dim = rows.n if distributed else rows.nloc
    if tuple(getattr(M, "shape", (dim, dim))) != (dim, dim):
        raise ValueError(f"preconditioner must have shape {(dim, dim)}")
    # Local solvers may differ by rank. A distributed action can enter
    # nested collectives before the outer error check, so agree up front.
    if not distributed:
        return "local"
    return (type(M).__module__, type(M).__qualname__, hasattr(M, "solve"),
            getattr(M, "_local_rows", None) is not None)


def _vectors(stage, op, M):
    """Operations on the vectors that A maps: NumPy arrays, or tensors on the device of A.

    Also the dtype of M. Local solvers can have different ones, and all ranks work in the same.
    """
    def prepare():
        torch = torch_module(op)
        v = Vectors(op.layout) if torch is None else TorchVectors(op.layout, torch, op.device)
        # NumPy reads dtype None as double precision, and so does the serial solver.
        given = hasattr(M, "dtype") and (M.dtype is not None or v.device is None)
        return v, v.dtype_of(M).str if given else "?"

    v, kinds = _gathered(op.layout.comm, stage, prepare)
    return v, np.result_type(*kinds)


def _local_inputs(v, A, op, b, x0, M):
    """Check b, x0 and M as far as this is the same for all solvers."""
    rows = op.layout
    if v.device is not None and not isinstance(A, RowOperator):
        raise TypeError("a distributed matrix on a device must be a RowOperator")
    b = v.rhs(b)
    if len(b) != rows.nloc:
        raise ValueError(f"b must have {rows.nloc} local rows")
    # The layout of a tensor is its storage format. It acts on local rows.
    owner = (SimpleNamespace(shape=tuple(M.shape))
             if v.device is not None and isinstance(M, v.torch.Tensor) else M)
    return b, None if x0 is None else v.guess(x0, b), _preconditioner_signature(rows, owner)


def _inverse(v, M, dtype):
    """The local or collective action of M, and whether it takes blocks."""
    if M is None:
        return None, False
    if v.device is not None:
        return v.action(M, "preconditioner", True)
    # Some row operators (e.g. HSS) provide both products and a solve.
    # Use the same inverse-first dispatch as the local Krylov solvers.
    apply = checked(M, v.rows.nloc, dtype, owned=True)

    def call(x):
        # M may overwrite x or return the same buffer each time. The solvers hand it a copy,
        # because a copy that fails here would keep a rank out of the messages of M.
        return apply(x).copy()

    return call, takes_blocks(M)


def _supported(dtype, name):
    if dtype.char not in "fdFD":
        raise TypeError(f"unsupported distributed {name} dtype {dtype}")


def _prepare(v, kind, A, op, b, x0, M, tol, maxiter, atol, callback, method, block_size, backend,
             observe):
    _require_hermitian(A, op.dtype, "PCG requires a Hermitian positive definite operator")
    for fn in (callback, observe):
        if fn is not None and not callable(fn):
            raise TypeError("callback must be callable")
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    b, x0, preconditioner = _local_inputs(v, A, op, b, x0, M)
    kinds = [kind, *(v.dtype_of(x) for x in (b, op, x0) if hasattr(x, "dtype"))]
    if M is not None:
        _require_hermitian(M, v.dtype_of(M) if hasattr(M, "dtype") else op.dtype,
                           "PCG requires a Hermitian positive definite preconditioner")
    dtype = np.result_type(np.float32, *kinds)
    _supported(dtype, "PCG")
    if v.device is None:
        width = int(block_size or 8) if use_block(b, x0, dtype, method, block_size) else 0
    else:
        width = 0
        columns_only("PCG on a device", 1 if b.ndim == 1 else b.shape[1], method,
                     block_size=block_size)
    resolved = _backend._resolve(backend, dtype)
    scalar, B, X, rt, at = blocks_and_tolerances(v, b, x0, tol, atol, dtype)
    solve, blocks = _inverse(v, M, dtype)
    signature = (scalar, B.shape[1], dtype.str, maxiter, rt.tolist(), at.tolist(), x0 is None,
                 preconditioner, callback is None, observe is None, method, width,
                 resolved, v.device is None)
    data = [B, X, rt, at, scalar, maxiter, solve, blocks, callback, x0 is None]
    return (data, width, signature), blocks


def _pcg(A, b, x0=None, M=None, tol=1e-6, maxiter=1000, atol=None, callback=None, *,
         method="auto", block_size=None, backend=None, comm=None, _observe=None):
    op = as_row_operator(A, comm=comm)
    rows = op.layout
    v, kind = _vectors("PCG inputs", op, M)
    (data, width, signature), blocks = _gathered(
        rows.comm, "PCG inputs", _prepare, v, kind, A, op, b, x0, M, tol, maxiter, atol, callback,
        method, block_size, backend, _observe)
    rows.require_same(signature, "PCG options")
    data[7] = all(blocks)    # every rank makes the same calls
    with _backend.use_backend(signature[-2]):
        info = _shared.pcg(v, op, *data, width=width, group=_group, observe=_observe,
                           scaled=_iteration_operator)
    X, scalar = data[1], data[4]
    return (X[:, 0], int(info[0])) if scalar else (X, info)


def _powers(rows, B):
    return Vectors(rows).powers(B)


def _normalized(B, powers):
    return Vectors.scale(B, -powers)


def _iteration_operator(op, dtype):
    """Scale explicit rows near the limits of dtype by a common power of two.

    A product that underflowed or overflowed cannot be recovered afterwards.
    Return the operator divided by 2**shift, and shift.
    """
    X = getattr(op, "_local_rows", None)
    if X is None or X.dtype.kind not in "fc":
        return op, 0
    rows = op.layout
    values = X.data if issparse(X) else X
    peak = int(_powers(rows, values.reshape(-1, 1))[0])
    shift = limit_shift(peak, rows.n, dtype)
    if not shift:
        return op, 0
    with np.errstate(all="ignore"):
        scaled = rows.checked("matrix scale", _scaled_matrix, X, dtype, shift)
    return op._with_rows(scaled), shift


def _group(v, product, X, ids, R, powers, limit, precondition, finish, fresh):
    """Run one true block, locking independently verified solution columns.

    If A is singular and a column is outside its range, its steps become huge and bury the
    other columns in rounding errors. Such a column leaves the block and goes on alone
    afterwards. The others return to an iterate from before.
    """
    if len(ids) == 1:
        return _shared.pseudo_pcg(v, product, X, ids, R, powers, 1, limit, precondition, finish)
    wide = np.result_type(R.dtype, np.float64)
    # In the norm of M^-1, CG lets a residual grow by sqrt(cond(M^-1 A)) at most.
    growth = np.finfo(R.dtype).eps**-.5
    scale = None
    state = None
    apart = []

    def psolve(V):
        # M keeps one power of two until the end, so that the recurrence stays valid.
        nonlocal scale
        Z = precondition(V)
        if scale is None:
            scale = int(v.powers(Z).max())
        return v.attempt(v.scale, Z, -scale, default=Z)

    def advance(start, D, delta, exponent, base):
        """Add an update. Return the sum of the updates and the solutions with it."""
        D = D + scale_power2(delta, exponent).astype(D.dtype)
        candidate = np.empty_like(D)
        for j in range(D.shape[1]):
            candidate[:, j] = add_scaled(start[:, j], D[:, j], base[j])
        return D, candidate

    def back(old, sizes):
        """Take the iterates old, but the start of the block where no progress was made."""
        def put():
            v.put(X, ids, old)
            lost = sizes > first
            v.put(X, ids[lost], v.take(start, lost))

        v.attempt(put)

    def direction_product(S):
        # A common exponent preserves Hermitian symmetry of Sᴴ A S.
        W, shift = product(S, wide, common=True)
        return W, int(shift[0])

    step = 1
    try:
        while True:
            with np.errstate(all="ignore"):
                if state is None:
                    shift = v.powers(R)
                    R = v.attempt(lambda: v.scale(R, -shift), default=R)
                    # A column that fails the check of its true residual stays in the
                    # block until the others are done. A restart would slow them down.
                    powers, pending = v.checked("block PCG", lambda: (
                        powers + shift, np.zeros(len(ids), dtype=bool)))
                    base = powers
                    state = BlockCG(v, psolve, R)
                    largest = state.sums.once(lambda: growth * state.lengths())
                    first = last = state.sums.norms(R)
                    # Add up the updates first. After a restart they are small, and
                    # so are their rounding errors.
                    start, D, unit = v.pick(X, ids), v.attempt(np.zeros_like, R, default=R), None
                    current = start
                delta, a_shift, residual = state.step(direction_product)
                unit = a_shift if unit is None else unit
                D, candidate = v.attempt(
                    lambda: advance(start, D, delta, unit - a_shift, base - unit),
                    default=(D, start))
                # The next reduction reports a failure here. After it nothing is allocated.
                scales, sizes, positive = v.attempt(lambda: (
                    base.copy(), np.empty(len(ids)), np.ones(len(ids), dtype=bool)),
                    default=(None, None, None))
                norms = v.square_norms(residual, candidate)
                np.sqrt(norms, out=norms)
            if not all(map(isfinite, norms)):
                raise _Breakdown
            np.copyto(sizes, norms)
            before, current, previous, last = current, candidate, last, sizes
            v.attempt(v.put, X, ids, candidate)
            R, powers = residual, scales
            keep, check = finish(step, ids, R, powers, positive, norms, pending)
            count = np.count_nonzero(keep)
            if step == limit or not count:
                break
            step += 1
            np.logical_or(pending, check, out=pending)
            restart = all(done for done, kept in zip(check, keep) if kept)
            if count < len(ids):
                ids, powers, base, pending, largest, first, previous, last = v.checked(
                    "block PCG", lambda: [x[keep] for x in (
                        ids, powers, base, pending, largest, first, previous, last)])
                R, start, D, before, current = (
                    v.pick(B, keep) for B in (R, start, D, before, current))
            if restart:
                state = None    # R holds the true residuals
                continue
            with np.errstate(all="ignore"):
                left = state.follow(keep)
            grown: Any = state.sums.once(lambda: state.lengths() > largest) if left else ()
            if any(grown):
                back(before, previous)
                lost, ids = v.checked("block PCG", lambda: (ids[grown], ids[~grown]))
                apart.append((lost, step))
                if not len(ids):
                    break
            if not left or any(grown):
                state = None
                ids, R, powers = fresh(ids)
                if not len(ids):
                    break
    except _Breakdown:
        # Isolate negative curvature or an unusable block without redoing a
        # successful step or a callback.
        if state is not None and any(x > y for x, y in zip(last, first)):
            back(current, last)
            ids, R, powers = fresh(ids)
        if len(ids):
            _shared.pseudo_pcg(v, product, X, ids, R, powers, step, limit, precondition, finish)
    for columns, step in apart:
        columns, R, powers = fresh(columns)
        if len(columns):
            _shared.pseudo_pcg(v, product, X, columns, R, powers, step, limit, precondition,
                               finish)
