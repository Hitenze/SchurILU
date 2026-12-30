"""Collective PCG with shared block spaces or independent recurrences."""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
from scipy.sparse import issparse

from schurilu import backend as _backend
from schurilu._operators import checked, scale_power2, takes_blocks
from schurilu.krylov._common import (
    _scaled_matrix, add_scaled, block_guess, block_rhs, iteration_limit, tolerances, use_block,
    working_dtype,
)

from ._block_pcg import BlockCG, _Breakdown
from ._layout import _mpi
from ._operator import as_row_operator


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


def _prepare(A, op, b, x0, M, tol, maxiter, atol, callback, method, block_size, backend, observe):
    rows = op.layout
    if op.device is not None:
        raise NotImplementedError("pcg needs a matrix that takes NumPy arrays, "
                                  f"got one on {op.device}")
    _require_hermitian(A, op.dtype, "PCG requires a Hermitian positive definite operator")
    for fn in (callback, observe):
        if fn is not None and not callable(fn):
            raise TypeError("callback must be callable")
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    b = block_rhs(b)
    if len(b) != rows.nloc:
        raise ValueError(f"b must have {rows.nloc} local rows")
    preconditioner = _preconditioner_signature(rows, M)
    if M is not None:
        _require_hermitian(M, np.dtype(getattr(M, "dtype", op.dtype)),
                           "PCG requires a Hermitian positive definite preconditioner")
    dtype = working_dtype(op, b, M)
    if x0 is not None:
        x0 = block_guess(x0, b)
        dtype = np.result_type(dtype, x0.dtype)
    if dtype.char not in "fdFD":
        raise TypeError(f"unsupported distributed PCG dtype {dtype}")
    grouped = use_block(b, x0, dtype, method, block_size)
    width = int(block_size or 8) if grouped else 0
    resolved = _backend._resolve(backend, dtype)
    scalar = b.ndim == 1
    B = np.asarray(b[:, None] if scalar else b, dtype=dtype)
    k = B.shape[1]
    X = np.zeros_like(B) if x0 is None else np.array(x0, dtype=dtype).reshape(B.shape)
    if np.iscomplexobj(tol) or np.iscomplexobj(atol):
        raise ValueError("tol and atol must be real")
    rt = tolerances(tol, k, "tol")
    at = tolerances(0. if atol is None else atol, k, "atol")
    solve = None
    blocks = False
    if M is not None:
        # Some row operators (e.g. HSS) provide both products and a solve.
        # Use the same inverse-first dispatch as the local Krylov solvers.
        solve = checked(M, rows.nloc, dtype)
        blocks = takes_blocks(M)
    signature = (scalar, k, dtype.str, maxiter, rt.tolist(), at.tolist(), x0 is None,
                 preconditioner, blocks, callback is None, observe is None, method, width, resolved)
    return B, X, rt, at, scalar, maxiter, solve, blocks, width, resolved, signature


def _pcg(A, b, x0=None, M=None, tol=1e-6, maxiter=1000, atol=None, callback=None, *,
         method="auto", block_size=None, backend=None, comm=None, _observe=None):
    op = as_row_operator(A, comm=comm)
    rows = op.layout
    data = rows.checked("PCG inputs", _prepare, A, op, b, x0, M, tol, maxiter, atol, callback,
                        method, block_size, backend, _observe)
    B, X, rt, at, scalar, limit, solve, blocks, width, resolved, signature = data
    rows.require_same(signature, "PCG options")
    with _backend.use_backend(resolved):
        info = _solve(op, B, X, rt, at, scalar, limit, solve, blocks, callback, _observe,
                      x0 is None, width)
    return (X[:, 0], int(info[0])) if scalar else (X, info)


def _reduce(rows, values, maximum=False):
    # The driver agrees on block width before iteration and updates active
    # column indices from global reductions only. These buffers always match.
    buf = np.ascontiguousarray(values, dtype=np.float64)
    if rows.size > 1:
        mpi = _mpi()
        rows.comm.Allreduce(mpi.IN_PLACE, buf, op=mpi.MAX if maximum else mpi.SUM)
    return buf


# Rounding, overflow or underflow can occur on some ranks only. With NumPy set
# to raise on them, those ranks would leave the others waiting in a reduction.
_quiet = np.errstate(all="ignore")


@_quiet
def _powers(rows, B):
    largest = np.max(np.abs(B.real), axis=0, initial=0.)
    if np.iscomplexobj(B):
        largest = np.maximum(largest, np.max(np.abs(B.imag), axis=0, initial=0.))
    largest = np.where(np.isnan(largest), np.inf, largest)    # MPI.MAX can drop NaN
    return np.frexp(_reduce(rows, largest, maximum=True))[1]


@_quiet
def _normalized(B, powers):
    # All ranks use the global column maximum. A small local component may
    # round to zero in this scale, even with fully representable inputs.
    return scale_power2(B, -powers)


@_quiet
def _square_norms(rows, B, candidate=None):
    b = B.astype(np.result_type(B, np.float64), copy=False)
    squares = np.einsum("ij,ij->j", b.conj(), b).real
    if candidate is not None:
        # Share the validity decision with the residual reduction. No
        # process commits a trial solution that overflowed on another rank.
        invalid = ~np.isfinite(squares) | ~np.isfinite(candidate).all(axis=0)
        squares[invalid] = np.inf
    return _reduce(rows, squares)


@_quiet
def _energy(rows, U, V):
    """Return the positive Hermitian column products and a validity mask."""
    u = U.astype(np.result_type(U, np.float64), copy=False)
    v = V.astype(np.result_type(V, np.float64), copy=False)
    dot = np.einsum("ij,ij->j", u.conj(), v)
    if np.iscomplexobj(dot):
        packed = np.stack([dot.real, dot.imag, np.sum(np.abs(u) * np.abs(v), axis=0)])
        real, imag, scale = _reduce(rows, packed)
        # The rounding of A p has a complex part that can exceed any small
        # multiple of p* A p for an ill-conditioned A.
        valid = np.abs(imag) <= np.maximum(.5 * real, 256 * np.finfo(U.dtype).eps * scale)
    else:
        real = _reduce(rows, dot)
        valid = np.ones(real.shape, dtype=bool)
    return real, valid & np.isfinite(real) & (real > 0.)


def _apply(A, B):
    # A row callback may use its input as scratch.
    return A.matvec(B[:, 0].copy())[:, None] if B.shape[1] == 1 else A.matmat(B.copy())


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
    limits = np.finfo(dtype)
    shift = peak
    if peak > limits.minexp // 2:
        shift = max(0, peak + 2*rows.n.bit_length() + 2 - limits.maxexp)
    if not shift:
        return op, 0
    with np.errstate(all="ignore"):
        scaled = rows.checked("PCG matrix scale", _scaled_matrix, X, dtype, shift)
    return op._with_rows(scaled), shift


def _precondition(rows, solve, blocks, R, grouped):
    if solve is None:
        return R.copy()
    if blocks and (grouped or R.shape[1] > 1):
        return rows.checked("PCG preconditioner", solve, R.copy()).copy()
    Z = np.empty_like(R)
    for j in range(R.shape[1]):
        Z[:, j] = rows.checked("PCG preconditioner", solve, R[:, j].copy())
    return Z


def _true_residual(op, B, X, zero_guess=False, width=0):
    """Return scaled residual columns and binary exponents in original units."""
    wide = np.result_type(B.dtype, np.float64)
    R = B.astype(wide, copy=False)
    shift = np.zeros(B.shape[1], dtype=np.int32)
    if not zero_guess:
        if getattr(op, "_local_rows", None) is not None:
            X = X.astype(wide)
        if width and X.shape[1] > width:
            AX = np.column_stack([_apply(op, X[:, i:i+width])
                                  for i in range(0, X.shape[1], width)]).astype(wide, copy=False)
        else:
            AX = _apply(op, X).astype(wide, copy=False)
        with np.errstate(all="ignore"):
            R = R - AX
            overflow = _reduce(op.layout, np.any(~np.isfinite(R), axis=0), maximum=True) > 0.
            if np.any(overflow):
                R[:, overflow] = 0.5*B[:, overflow].astype(wide) - 0.5*AX[:, overflow]
                shift[overflow] = 1
    power = _powers(op.layout, R)
    return _normalized(R, power), power + shift


def _verify_block(op, B, X, selected, width):
    """Use the original product width even when only one column is pending.

    A matrix-vector product and a matrix-block product can have different
    rounding errors. A borderline single-precision result can pass an
    isolated vector check yet fail when applied as a block.
    """
    # Pseudo-CG has no block_size cap. Verify against the full input block.
    if width == 1:
        return _true_residual(op, B[:, selected], X[:, selected])
    if not width or width >= X.shape[1]:
        R, exp = _true_residual(op, B, X)
        return R[:, selected], exp[selected]
    pieces, powers = [], []
    # Column ids stay sorted as converged columns are removed. Only visit
    # the original contiguous blocks containing a candidate for verification.
    for block in np.unique(selected // width):
        start = int(block)*width
        cols = slice(start, start+width)
        ids = selected[(selected >= start) & (selected < start+width)] - start
        R, exp = _true_residual(op, B[:, cols], X[:, cols])
        pieces.append(R[:, ids])
        powers.append(exp[ids])
    return np.column_stack(pieces), np.concatenate(powers)


def _observe_step(rows, observe, step, X, ids):
    if observe is not None:
        view = X.view()
        view.setflags(write=False)
        rows.checked("PCG observation", observe, step, view, ids.copy())


def _solve(op, B, X, rt, at, scalar, limit, solve, blocks, callback, observe, zero_guess, width):
    rows = op.layout
    k = B.shape[1]
    info = np.full(k, max(1, limit), dtype=np.int64)
    ids = np.arange(k)
    _observe_step(rows, observe, 0, X, ids)
    if not k:
        return info

    # Compare norms in the current residual scale. This avoids under/overflow
    # for columns differing by hundreds of orders of magnitude.
    b_power = _powers(rows, B)
    b_norm = np.sqrt(_square_norms(rows, _normalized(B, b_power)))
    fraction, rt_power = np.frexp(rt)
    exponent = b_power + rt_power
    relative = b_norm * fraction

    def converged(idx, norms, powers):
        with np.errstate(all="ignore"):
            threshold = np.maximum(np.ldexp(at[idx], -powers),
                                   np.ldexp(relative[idx], exponent[idx] - powers))
        return norms <= threshold

    R, powers = _true_residual(op, B, X, zero_guess, width)
    norms = np.sqrt(_square_norms(rows, R))
    done = converged(ids, norms, powers)
    info[done] = 0
    if done.all() or not limit:
        return info
    with np.errstate(all="ignore"):
        report = np.ldexp(norms, powers)
    ids = ids[~done]

    work, matrix_shift = _iteration_operator(op, B.dtype)

    def product(P, dtype=None, common=False):
        """Return A P divided by powers of two, one per column or a common one."""
        with np.errstate(**settings):
            AP = _apply(work, P)
        AP = AP.astype(dtype or P.dtype, copy=False)
        shift = _powers(rows, AP)
        if common:
            shift = np.full_like(shift, shift.max())
        return _normalized(AP, shift), shift + matrix_shift

    settings = np.geterr()

    def precondition(V):
        with np.errstate(**settings):
            return _precondition(rows, solve, blocks, V, bool(width))

    def working_residual(indices):
        with np.errstate(all="ignore"):
            return R[:, indices].astype(B.dtype, copy=False)

    def finish(step, ids, R, powers, positive, norms, pending=None):
        # Confirm each apparent convergence, every breakdown and the final
        # iteration in original coordinates. Mark failed checks for a restart.
        check = ~positive | converged(ids, norms, powers)
        if pending is not None and not check[~pending].all():
            check &= ~pending
        check |= step == limit
        done = np.zeros_like(check)
        if check.any():
            selected = ids[check]
            exact, shift = _verify_block(op, B, X, selected, width)
            with np.errstate(all="ignore"):
                R[:, check] = exact
            powers[check] = shift
            norms[check] = np.sqrt(_square_norms(rows, exact))
            done[check] = converged(selected, norms[check], shift)
        info[ids[~positive]] = -step
        info[ids[done]] = 0
        _observe_step(rows, observe, step, X, ids)
        if callback is not None:
            with np.errstate(all="ignore"):
                report[ids] = np.ldexp(norms, powers)
            rows.checked("PCG callback", callback, float(report[0]) if scalar else report.copy())
        keep = positive & ~done
        return keep, check

    def fresh(columns):
        """Return the unsolved columns with their true residuals."""
        R, shift = _verify_block(op, B, X, columns, width)
        done = converged(columns, np.sqrt(_square_norms(rows, R)), shift)
        info[columns[done]] = 0
        with np.errstate(all="ignore"):
            return columns[~done], R[:, ~done].astype(B.dtype, copy=False), shift[~done]

    if width:
        for group in np.array_split(ids, -(-len(ids) // width)):
            _group(rows, product, X, group, working_residual(group), powers[group], limit,
                   precondition, finish, fresh)
    else:
        _pseudo(rows, product, X, ids, working_residual(ids), powers[ids], 1, limit,
                precondition, finish)
    return info


def _pseudo(rows, product, X, ids, R, powers, start, limit, precondition, finish):
    P = np.zeros_like(R)
    first = np.ones(len(ids), dtype=bool)
    previous = np.ones(len(ids))
    z_shift = np.zeros(len(ids), dtype=np.int32)
    for step in range(start, limit + 1):
        Z = precondition(R)
        # Keep a fixed scale for M until the next true-residual restart.
        if first.any():
            z_shift[first] = _powers(rows, Z[:, first])
        Z = _normalized(Z, z_shift)
        rho, positive = _energy(rows, R, Z)
        with np.errstate(all="ignore"):
            beta = np.divide(rho, previous, where=~first, out=np.zeros_like(rho))
            P = Z + P * beta.astype(R.dtype)
        candidate = X[:, ids]
        good = np.flatnonzero(positive)
        if good.size:
            AP, a_shift = product(P[:, good])
            energy, valid = _energy(rows, P[:, good], AP)
            positive[good] = valid
            update = good[valid]
            if update.size:
                # The unscaled update can overflow while x + update is still
                # representable. The scalar-exponent fallback works per RHS.
                shifts = powers[update] - a_shift[valid]
                with np.errstate(all="ignore"):
                    alpha = (rho[update] / energy[valid]).astype(R.dtype)
                    for j, col in enumerate(update):
                        direction = P[:, col] * alpha[j]
                        candidate[:, col] = add_scaled(candidate[:, col], direction, shifts[j])
                    R[:, update] -= AP[:, valid] * alpha
        norms = np.sqrt(_square_norms(rows, R, candidate))
        positive &= np.isfinite(norms)
        X[:, ids[positive]] = candidate[:, positive]
        keep, check = finish(step, ids, R, powers, positive, norms)
        if not keep.any() or step == limit:
            break
        ids, powers, first = ids[keep], powers[keep], check[keep]
        previous, z_shift = rho[keep], z_shift[keep]
        R, P = R[:, keep], P[:, keep]
        P[:, first] = 0.


def _group(rows, product, X, ids, R, powers, limit, precondition, finish, fresh):
    """Run one true block, locking independently verified solution columns."""
    if len(ids) == 1:
        return _pseudo(rows, product, X, ids, R, powers, 1, limit, precondition, finish)
    wide = np.result_type(R.dtype, np.float64)
    scale = None
    state = None

    def psolve(V):
        # M keeps one power of two until the end, so that the recurrence stays valid.
        nonlocal scale
        Z = precondition(V)
        if scale is None:
            scale = int(_powers(rows, Z).max())
        return _normalized(Z, scale)

    def direction_product(S):
        # A common exponent preserves Hermitian symmetry of Sᴴ A S.
        W, shift = product(S, wide, common=True)
        return W, int(shift[0])

    step = 1
    try:
        while True:
            with np.errstate(all="ignore"):
                if state is None:
                    shift = _powers(rows, R)
                    R, powers = _normalized(R, shift), powers + shift
                    state = BlockCG(rows, psolve, R)
                    base = powers
                    # Add up the updates first. After a restart they are small, and
                    # so are their rounding errors.
                    start, D, unit = X[:, ids], np.zeros_like(R), None
                    # A column that fails the check of its true residual stays in the
                    # block until the others are done. A restart would slow them down.
                    pending = np.zeros(len(ids), dtype=bool)
                delta, a_shift, residual = state.step(direction_product)
                unit = a_shift if unit is None else unit
                D = D + scale_power2(delta, unit - a_shift).astype(D.dtype)
                candidate = np.empty_like(R)
                for j in range(len(ids)):
                    candidate[:, j] = add_scaled(start[:, j], D[:, j], base[j] - unit)
                norms = np.sqrt(_square_norms(rows, residual, candidate))
            if not np.isfinite(norms).all():
                raise _Breakdown
            X[:, ids], R, powers = candidate, residual, base.copy()
            positive = np.ones(len(ids), dtype=bool)
            keep, check = finish(step, ids, R, powers, positive, norms, pending)
            if step == limit or not keep.any():
                return
            step += 1
            ids, R, powers = ids[keep], R[:, keep], powers[keep]
            base, pending = base[keep], (pending | check)[keep]
            start, D = start[:, keep], D[:, keep]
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
        _pseudo(rows, product, X, ids, R, powers, step, limit, precondition, finish)
