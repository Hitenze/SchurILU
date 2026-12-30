"""Collective PCG with shared block spaces or independent recurrences."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Optional, Tuple

import numpy as np
from scipy.sparse import issparse

from schurilu import backend as _backend
from schurilu._operators import checked, scale_power2, takes_blocks
from schurilu.krylov import _shared
from schurilu.krylov._common import _scaled_matrix, add_scaled, iteration_limit, use_block
from schurilu.krylov._vectors import (
    TorchVectors, Vectors, blocks_and_tolerances, columns_only, torch_module,
)

from ._block_pcg import BlockCG, _Breakdown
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
    if (not rows.compatible(getattr(M, "layout", rows))
            or not rows.compatible(getattr(M, "column_layout", rows))):
        raise ValueError("preconditioner layout must match A")
    distributed = hasattr(M, "layout")
    dim = rows.n if distributed else rows.nloc
    if tuple(getattr(M, "shape", (dim, dim))) != (dim, dim):
        raise ValueError(f"preconditioner must have shape {(dim, dim)}")
    # Local solvers may differ by rank. A distributed action can enter
    # nested collectives before the outer error check, so agree up front.
    if not distributed:
        return "local"
    return (type(M).__module__, type(M).__qualname__, hasattr(M, "solve"),
            getattr(M, "_local_rows", None) is not None)


def _vectors(op):
    """Operations on the vectors that A maps: NumPy arrays, or tensors on the device of A."""
    torch = torch_module(op)
    return Vectors(op.layout) if torch is None else TorchVectors(op.layout, torch, op.device)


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


def _prepare(v, A, op, b, x0, M, tol, maxiter, atol, callback, method, block_size, backend,
             observe):
    _require_hermitian(A, op.dtype, "PCG requires a Hermitian positive definite operator")
    for fn in (callback, observe):
        if fn is not None and not callable(fn):
            raise TypeError("callback must be callable")
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    b, x0, preconditioner = _local_inputs(v, A, op, b, x0, M)
    kinds = [v.dtype_of(x) for x in (b, op, M, x0) if getattr(x, "dtype", None) is not None]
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
                 preconditioner, blocks, callback is None, observe is None, method, width,
                 resolved, v.device is None)
    return (B, X, rt, at, scalar, maxiter, solve, blocks, callback, x0 is None), width, signature


def _pcg(A, b, x0=None, M=None, tol=1e-6, maxiter=1000, atol=None, callback=None, *,
         method="auto", block_size=None, backend=None, comm=None, _observe=None):
    op = as_row_operator(A, comm=comm)
    rows = op.layout
    v = rows.checked("PCG inputs", _vectors, op)
    data, width, signature = rows.checked(
        "PCG inputs", _prepare, v, A, op, b, x0, M, tol, maxiter, atol, callback, method,
        block_size, backend, _observe)
    rows.require_same(signature, "PCG options")
    with _backend.use_backend(signature[-2]):
        info = _shared.pcg(v, op, *data, width=width, group=_group, observe=_observe,
                           entries=_Entries(op))
    X, scalar = data[1], data[4]
    return (X[:, 0], int(info[0])) if scalar else (X, info)


def _powers(rows, B):
    return Vectors(rows).powers(B)


def _normalized(B, powers):
    return Vectors.scale(B, -powers)


class _Entries:
    """The stored rows behind an operator, also behind the adjoint or transpose of one."""

    def __init__(self, op):
        self.op = op
        self.source = None if op._origin is None else _Entries(op._origin[0])
        self.rows: Any = getattr(op, "_local_rows", None)
        self.stored: bool = self.rows is not None or (self.source is not None and self.source.stored)

    def peak(self):
        if self.source is not None:
            return self.source.peak()
        if self.rows is None or self.rows.dtype.kind not in "fc":
            return None
        values = self.rows.data if issparse(self.rows) else self.rows
        return int(_powers(self.op.layout, values.reshape(-1, 1))[0])

    def divided(self, dtype, shift):
        if self.source is not None:
            return getattr(self.source.divided(dtype, shift), self.op._origin[1])
        with np.errstate(all="ignore"):
            scaled = self.op.layout.checked("matrix scale", _scaled_matrix, self.rows, dtype, shift)
        return self.op._with_rows(scaled)


def _group(v, product, X, ids, R, powers, limit, precondition, finish, fresh):
    """Run one true block, locking independently verified solution columns."""
    if len(ids) == 1:
        return _shared.pseudo_pcg(v, product, X, ids, R, powers, 1, limit, precondition, finish)
    wide = np.result_type(R.dtype, np.float64)
    scale = None
    state = None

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
                    R, powers = v.attempt(v.scale, R, -shift, default=R), powers + shift
                    state = BlockCG(v, psolve, R)
                    base = powers
                    # Add up the updates first. After a restart they are small, and
                    # so are their rounding errors.
                    start, D, unit = v.pick(X, ids), v.attempt(np.zeros_like, R, default=R), None
                    # A column that fails the check of its true residual stays in the
                    # block until the others are done. A restart would slow them down.
                    pending = np.zeros(len(ids), dtype=bool)
                delta, a_shift, residual = state.step(direction_product)
                unit = a_shift if unit is None else unit
                D, candidate = v.attempt(advance, start, D, delta, unit - a_shift, base - unit,
                                         default=(D, start))
                norms = np.sqrt(v.square_norms(residual, candidate))
            if not np.isfinite(norms).all():
                raise _Breakdown
            v.attempt(v.put, X, ids, candidate)
            R, powers = residual, base.copy()
            positive = np.ones(len(ids), dtype=bool)
            keep, check = finish(step, ids, R, powers, positive, norms, pending)
            if step == limit or not keep.any():
                return
            step += 1
            ids, R, powers = ids[keep], v.pick(R, keep), powers[keep]
            base, pending = base[keep], (pending | check)[keep]
            start, D = v.pick(start, keep), v.pick(D, keep)
            if check[keep].all():
                state = None    # R holds the true residuals
                continue
            with np.errstate(all="ignore"):
                left = state.follow(keep)
            if not left:
                state = None
                ids, R, powers = fresh(ids)
                if not len(ids):
                    return
    except _Breakdown:
        # Isolate negative curvature or an unusable block without redoing a
        # successful step or a callback.
        _shared.pseudo_pcg(v, product, X, ids, R, powers, step, limit, precondition, finish)
