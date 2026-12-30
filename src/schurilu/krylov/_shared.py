"""PCG and restarted FGMRES for distributed rows and for PyTorch devices.

Every right-hand side has its own recurrence. All of them share the products and the
reductions. The vector work and the sums belong to an object of `_vectors`. An operator
applies A to local rows, collectively if there are several ranks.
"""

from __future__ import annotations

from functools import lru_cache
from math import frexp, fsum, ldexp, sqrt
from typing import Any, NamedTuple

import numpy as np

from schurilu._arith import _div_real, _scale
from schurilu._operators import scale_power2

from ._common import vector_exponent
from ._vectors import limit_shift
from .fgmres import _coefficients, _rotate


def apply(v, A, B):
    # A row callback may use its input as scratch.
    x = B[:, 0] if B.shape[1] == 1 else B
    x = v.attempt(v.copy, x, default=x)
    return A.matvec(x)[:, None] if B.shape[1] == 1 else A.matmat(x)


def precondition(v, solve, blocks, R, grouped=False):
    def solved(x):
        # M may communicate. Every rank calls it, also after a failure.
        return v.checked("PCG preconditioner", solve, v.attempt(v.copy, x, default=x))

    if solve is None:
        return v.attempt(v.copy, R, default=R)
    if blocks and (grouped or R.shape[1] > 1):
        Z = solved(R)
        return v.attempt(lambda: v.cast(v.copy(Z), v.dtype_of(R)), default=R)
    Z = v.attempt(v.zeros_like, R, default=R)
    for j in range(R.shape[1]):
        v.attempt(v.assign, Z, j, solved(R[:, j]))
    return Z


class Matrix:
    """The operator A of a solve, and A divided by powers of two.

    `entries` knows the stored numbers of A, if there are any: `stored` says so, `peak()` is
    their largest binary exponent or None, and `divided(dtype, shift)` is A / 2**shift with
    entries of at least the precision of dtype. The methods can be collective.
    """

    def __init__(self, v, op, entries):
        self.n = v.rows.n
        self.op = op
        self.matvec, self.matmat = op.matvec, op.matmat
        # The products of stored numbers have the precision of the vector.
        self.stored = entries.stored
        self.peak = lru_cache(maxsize=None)(entries.peak)
        self.divided = lru_cache(maxsize=None)(entries.divided)
        self.lowest = 0    # exponent of the smallest right-hand side

    def _over(self, dtype, shift):
        return (self.divided(np.dtype(dtype), shift), shift) if shift else (self.op, 0)

    def iteration(self, dtype):
        """The operator for vectors of this dtype, and the shift by which it is divided."""
        peak = self.peak()
        if peak is None:
            return self.op, 0
        limits = np.finfo(dtype)
        shift = limit_shift(peak, self.n, dtype)
        if not shift and self.lowest <= limits.minexp:
            # Entries that matter for such a right-hand side can be subnormal.
            shift = min(0, max(-limits.nmant - 2, peak - self.room(dtype)))
        return self._over(dtype, shift)

    def raised(self, dtype):
        """A with its largest entry at least about 1, and the shift by which it is divided."""
        return self._over(dtype, min(0, self.peak()))

    def room(self, dtype):
        """Exponent up to which the sum of a row stays finite."""
        return np.finfo(dtype).maxexp - int(self.n).bit_length() - 3

    @property
    def careful(self):
        """Whether the products of a residual can lose digits below the normal numbers."""
        tiny = np.finfo(np.float64).minexp // 2
        return self.stored and self.peak() is not None and min(self.lowest, self.peak()) <= tiny


def multiply(v, op, X, width):
    """A X for all columns, at most `width` of them at a time."""
    if width and X.shape[1] > width:
        parts = [apply(v, op, X[:, i:i+width]) for i in range(0, X.shape[1], width)]
        return v.attempt(np.column_stack, parts, default=X)
    return apply(v, op, X)


def scaled_residual(v, op, B, X, width):
    """Like true_residual, with every product as far from underflow as possible."""
    dtype = v.dtype_of(B)
    raised, shift = op.raised(dtype)
    lift = op.room(dtype) - max(0, op.peak()) - v.powers(X)
    X = v.checked("residual", v.scale, X, lift)
    AX = v.attempt(v.cast, multiply(v, raised, X, width), dtype, default=X)
    shift = shift - lift
    k = B.shape[1]
    largest = v.maxima(2 * k, lambda: np.concatenate([v.largest(B), v.largest(AX)]))
    sizes = np.frexp(largest)[1].reshape(2, k)
    sizes[1] += shift
    lowest = 4 * np.finfo(dtype).minexp
    common = np.where(largest.reshape(2, k) > 0, sizes, lowest).max(axis=0)
    common[common == lowest] = 0
    R = v.attempt(lambda: v.scale(B, -common) - v.scale(AX, shift - common), default=B)
    power = v.powers(R)
    return v.attempt(v.scale, R, -power, default=R), power + common


def true_residual(v, op, B, X, zero_guess=False, width=0):
    """Return scaled residual columns and binary exponents in original units."""
    wide = np.result_type(v.dtype_of(B), np.float64)

    def widened(Y):
        return v.attempt(v.cast, Y, wide, default=Y)

    right = R = widened(B)
    shift = np.zeros(B.shape[1], dtype=np.int32)
    if not zero_guess:
        if getattr(op, "stored", False):
            X = v.checked("residual", v.cast, X, wide)    # A needs one dtype on all ranks
            if op.careful:
                return scaled_residual(v, op, right, X, width)
        AX = widened(multiply(v, op, X, width))
        with np.errstate(all="ignore"):
            R = v.attempt(lambda: right - AX, default=right)
            overflow = v.sums("residual", B.shape[1], lambda: ~v.finite(R), maximum=True) > 0.
            if np.any(overflow):
                v.attempt(lambda: v.put(R, overflow, 0.5*v.take(right, overflow)
                                        - 0.5*v.take(AX, overflow)))
                shift[overflow] = 1
    power = v.powers(R)
    return v.attempt(v.scale, R, -power, default=R), power + shift


def verify_block(v, op, B, X, selected, width):
    """Use the original product width even when only one column is pending.

    A matrix-vector product and a matrix-block product can have different
    rounding errors. A borderline single-precision result can pass an
    isolated vector check yet fail when applied as a block.
    """
    # Pseudo-CG has no block_size cap. Verify against the full input block, except on a
    # device, where the products of finished columns would cost most of the time.
    if width == 1 or v.device is not None:
        return true_residual(v, op, v.pick(B, selected), v.pick(X, selected))
    if not width or width >= X.shape[1]:
        R, exp = true_residual(v, op, B, X)
        return v.pick(R, selected), exp[selected]
    pieces, powers = [], []
    # Column ids stay sorted as converged columns are removed. Only visit
    # the original contiguous blocks containing a candidate for verification.
    for block in np.unique(selected // width):
        start = int(block)*width
        cols = slice(start, start+width)
        ids = selected[(selected >= start) & (selected < start+width)] - start
        R, exp = true_residual(v, op, B[:, cols], X[:, cols])
        pieces.append(v.pick(R, ids))
        powers.append(exp[ids])
    return (v.attempt(np.column_stack, pieces, default=X[:, :len(selected)]),
            np.concatenate(powers))


class Goal:
    """The test norm(b - A x) <= max(atol, tol * norm(b)) per column.

    Compare norms in the current residual scale. This avoids under/overflow
    for columns differing by hundreds of orders of magnitude.
    """

    def __init__(self, v, B, tol, atol):
        power = v.powers(B)
        norms = np.sqrt(v.square_norms(v.attempt(v.scale, B, -power, default=B)))
        self.sizes = np.where(norms > 0, power, 4 * np.finfo(np.float64).minexp)
        fraction, tol_power = np.frexp(tol)
        self.exponent = power + tol_power
        self.relative = norms * fraction
        self.absolute = atol

    def lowest(self, zero_guess):
        """Exponent of the smallest right-hand side whose solve needs products with A."""
        sizes = self.sizes
        if zero_guess:
            sizes = sizes[self.relative > 0]
        return int(sizes.min(initial=0))

    def threshold(self, columns, powers):
        """Largest accepted norm in units of 2**powers."""
        with np.errstate(all="ignore"):
            return np.maximum(np.ldexp(self.absolute[columns], -powers),
                              np.ldexp(self.relative[columns], self.exponent[columns] - powers))

    def met(self, columns, norms, powers):
        return norms <= self.threshold(columns, powers)


def pcg(v, op, B, X, tol, atol, scalar, limit, solve, blocks, callback, zero_guess, *,
        entries, width=0, group=None, observe=None):
    """Overwrite the start X by the solutions. Return the status of each column.

    `entries` gives access to the stored numbers of op, see Matrix.
    A positive width selects block CG through `group`, for that many columns at a time.
    """
    rows = v.rows
    k = B.shape[1]
    dtype = v.dtype_of(B)
    info = np.full(k, max(1, limit), dtype=np.int64)
    ids = np.arange(k)

    def record(step, ids):
        if observe is not None:
            view = X.view()
            view.setflags(write=False)
            v.checked("PCG observation", observe, step, view, ids.copy())

    record(0, ids)
    if not k:
        return info

    op = Matrix(v, op, entries)
    goal = Goal(v, B, tol, atol)
    op.lowest = goal.lowest(zero_guess)
    R, powers = true_residual(v, op, B, X, zero_guess, width)
    norms = np.sqrt(v.square_norms(R))
    done = goal.met(ids, norms, powers)
    info[done] = 0
    if done.all() or not limit:
        return info
    with np.errstate(all="ignore"):
        report = np.ldexp(norms, powers)
    ids = ids[~done]

    work, matrix_shift = op.iteration(dtype)

    def product(P, out=None, common=False):
        """Return A P divided by powers of two, one per column or a common one."""
        with np.errstate(**settings):
            AP = apply(v, work, P)
        AP = v.attempt(v.cast, AP, out or v.dtype_of(P), default=AP)
        shift = v.powers(AP)
        if common:
            shift = np.full_like(shift, shift.max())
        return v.attempt(v.scale, AP, -shift, default=AP), shift + matrix_shift

    settings = np.geterr()

    def psolve(V):
        with np.errstate(**settings):
            return precondition(v, solve, blocks, V, bool(width))

    def narrowed(Y):
        with np.errstate(all="ignore"):
            # M needs one dtype on all ranks, so the default is not Y.
            return v.attempt(v.cast, Y, dtype, default=X[:, :Y.shape[1]])

    def working_residual(indices):
        return narrowed(v.pick(R, indices))

    def finish(step, ids, R, powers, positive, norms, pending=None):
        # Confirm each apparent convergence, every breakdown and the final
        # iteration in original coordinates. Mark failed checks for a restart.
        check = ~positive | goal.met(ids, norms, powers)
        if pending is not None and not check[~pending].all():
            check &= ~pending
        check |= step == limit
        done = np.zeros_like(check)
        if check.any():
            selected = ids[check]
            exact, shift = verify_block(v, op, B, X, selected, width)
            with np.errstate(all="ignore"):
                v.attempt(lambda: v.put(R, check, v.cast(exact, v.dtype_of(R))))
            powers[check] = shift
            norms[check] = np.sqrt(v.square_norms(exact))
            done[check] = goal.met(selected, norms[check], shift)
        info[ids[~positive]] = -step
        info[ids[done]] = 0
        record(step, ids)
        if callback is not None:
            with np.errstate(all="ignore"):
                report[ids] = np.ldexp(norms, powers)
            v.checked("PCG callback", callback, float(report[0]) if scalar else report.copy())
        keep = positive & ~done
        return keep, check

    def fresh(columns):
        """Return the unsolved columns with their true residuals."""
        R, shift = verify_block(v, op, B, X, columns, width)
        done = goal.met(columns, np.sqrt(v.square_norms(R)), shift)
        info[columns[done]] = 0
        return columns[~done], narrowed(v.pick(R, ~done)), shift[~done]

    if width and group is not None:
        for part in np.array_split(ids, -(-len(ids) // width)):
            group(v, product, X, part, working_residual(part), powers[part], limit,
                  psolve, finish, fresh)
    else:
        pseudo_pcg(v, product, X, ids, working_residual(ids), powers[ids], 1, limit,
                   psolve, finish)
    return info


def pseudo_pcg(v, product, X, ids, R, powers, start, limit, psolve, finish):
    def next_directions(Z, P, beta):
        return Z + P * v.factors(beta, Z)

    def advance(candidate, R, P, AP, columns, valid, alpha, shifts):
        alpha = v.factors(alpha, R)
        v.update(candidate, columns, P, alpha, shifts)
        v.put(R, columns, v.take(R, columns) - v.take(AP, valid) * alpha)

    P = v.attempt(v.zeros_like, R, default=R)
    first = np.ones(len(ids), dtype=bool)
    previous = np.ones(len(ids))
    z_shift = np.zeros(len(ids), dtype=np.int32)
    for step in range(start, limit + 1):
        Z = psolve(R)
        # Keep a fixed scale for M until the next true-residual restart.
        if first.any():
            z_shift[first] = v.powers(v.pick(Z, first))
        Z = v.attempt(v.scale, Z, -z_shift, default=Z)
        rho, positive = v.energy(R, Z)
        with np.errstate(all="ignore"):
            beta = np.divide(rho, previous, where=~first, out=np.zeros_like(rho))
            P = v.attempt(next_directions, Z, P, beta, default=P)
        candidate = v.pick(X, ids)
        good = np.flatnonzero(positive)
        if good.size:
            directions = v.pick(P, good)
            AP, a_shift = product(directions)
            energy, valid = v.energy(directions, AP)
            positive[good] = valid
            update = good[valid]
            if update.size:
                # The unscaled update can overflow while x + update is still
                # representable. The scalar-exponent fallback works per RHS.
                shifts = powers[update] - a_shift[valid]
                with np.errstate(all="ignore"):
                    v.attempt(advance, candidate, R, P, AP, update, valid,
                              rho[update] / energy[valid], shifts)
        norms = np.sqrt(v.square_norms(R, candidate))
        positive &= np.isfinite(norms)
        v.attempt(lambda: v.put(X, ids[positive], v.take(candidate, positive)))
        keep, check = finish(step, ids, R, powers, positive, norms)
        if not keep.any() or step == limit:
            break
        ids, powers, first = ids[keep], powers[keep], check[keep]
        previous, z_shift = rho[keep], z_shift[keep]
        R, P = v.pick(R, keep), v.pick(P, keep)
        v.attempt(v.put, P, first, 0.)


def _length(*parts):
    """Euclidean length of a few numbers by operations that IEEE arithmetic rounds exactly.

    All ranks have to take the same decisions, but hypot and BLAS can round differently on
    another kind of processor.
    """
    exponent = frexp(max(map(abs, parts)))[1]
    scaled = [ldexp(x, -exponent) for x in parts]
    return ldexp(sqrt(fsum(x * x for x in scaled)), exponent)


def _rotation(a, b):
    """Givens rotation zeroing the real b below a: return (c, s, r)."""
    size = _length(float(a.real), float(a.imag))
    length = _length(float(a.real), float(a.imag), float(b))
    if not length:
        return 1., a * 0, a * 0
    phase = _div_real(a, size) if size else a.dtype.type(1)
    return size / length, _scale(phase, b / length), _scale(phase, length)


class _Cycle:
    """Arnoldi cycle of one right-hand side. The projected problem is in double precision."""

    def __init__(self, v, m, dtype, flexible):
        self.v = v
        self.V = v.basis(m + 1, v.rows.nloc, dtype)
        self.Z = v.basis(m, v.rows.nloc, dtype) if flexible else self.V
        self.eps = np.finfo(dtype).eps
        self.wide = np.result_type(dtype, np.float64)
        # Later cycles use the same memory, since a rank cannot fail alone in start.
        self.R = np.zeros((m + 1, m), dtype=self.wide)
        self.cs = np.empty(m)
        self.sn = np.empty(m, dtype=self.wide)
        self.g = np.empty(m + 1, dtype=self.wide)
        self.sizes = np.empty(m)    # norms of the products

    def start(self, r, beta, room):
        """Begin with the residual r of norm beta. The cycle takes at most room steps."""
        self.beta = beta
        self.size = 0
        self.room = room
        self.next = r, None, beta
        self.g.fill(0)
        self.g[0] = 1

    def direction(self):
        """Store and return the next basis vector."""
        w, h, norm = self.next
        if h is not None:
            self.v.subtract(w, h, self.V[:self.size])
        self.V[self.size] = w / float(norm)
        return self.V[self.size]

    def extend(self, step):
        """Append a column to the projected problem. Return the residual estimate."""
        j, R, g = self.size, self.R, self.g
        self.size += 1
        self.next = step.w, step.pending, step.norm
        self.breakdown = step.norm <= self.eps * step.size
        self.ended = self.breakdown or self.size == self.room
        R[:j + 1, j] = scale_power2(step.h, step.exponent)
        for i in range(j):
            R[i, j], R[i + 1, j] = _rotate(self.cs[i], self.sn[i], R[i, j], R[i + 1, j])
        self.sizes[j] = np.ldexp(step.size, step.exponent)
        below = np.ldexp(step.norm, step.exponent)
        self.cs[j], self.sn[j], R[j, j] = _rotation(R[j, j], below)
        g[j], g[j + 1] = _rotate(self.cs[j], self.sn[j], g[j], g[j + 1])
        return _length(float(g[j + 1].real), float(g[j + 1].imag)) * self.beta

    def correction(self):
        """Return the update of the solution divided by a power of two, and the exponent.

        The coefficients can exceed the range of the vectors although the update does not.
        """
        lift, R, g = 0, self.R, self.g
        y = _coefficients(R, g, self.size, self.breakdown, self.eps)
        if not np.isfinite(y).all():
            lift, R, g = 1000, scale_power2(R, 500), scale_power2(g, -500)
            y = _coefficients(R, g, self.size, self.breakdown, self.eps)
        shift = vector_exponent(y)
        y = scale_power2(y, -shift)
        return self.v.combine(y, self.Z[:self.size]) * float(self.beta), shift + lift


class _Projected(NamedTuple):
    """w = V h + rest, times 2**exponent. The rest is w less V @ pending, of the given norm."""
    w: Any
    pending: Any
    h: np.ndarray
    norm: float
    size: float     # norm of the product before the projection
    exponent: int


def _orthogonalize(v, cycles, W):
    """Classical Gram-Schmidt, twice, for one new vector of each cycle.

    All inner products of a pass share one reduction. The norm after the second pass
    follows from the norm before it, unless that pass still removes much of the vector.
    This makes two reductions in most steps and three otherwise. W is overwritten.
    """
    stage = "FGMRES step"
    wide = cycles[0].wide
    width = 2 if wide.kind == "c" else 1
    cuts = np.cumsum([width * (c.size + 1) + 1 for c in cycles])

    def project():
        return v.host([part for c, w in zip(cycles, W)
                       for part in (v.dots(c.V[:c.size + 1], w), v.square(w))])

    def subtract(coefficients):
        for c, w, h in zip(cycles, W, coefficients):
            v.subtract(w, h, c.V[:c.size + 1])

    def reduced(func):
        parts = np.split(v.sums(stage, int(cuts[-1]), func), cuts[:-1])
        return [p[:-1].copy().view(wide) for p in parts], np.array([p[-1] for p in parts])

    def second_pass():
        subtract(first)
        return project()

    def lengths():
        subtract(second)
        return v.host([v.square(w) for w in W])

    first, squares = reduced(project)
    shift = np.zeros(len(W), dtype=np.int32)
    if not (squares > 1e-200).all() or not (squares < 1e200).all():
        # The squares left the range of double precision, or a vector is zero.
        shift = v.exponents(len(W), lambda: v.largest(v.stack(W)))
        W = [v.attempt(v.scale, w, -e, default=w) for w, e in zip(W, shift)]
        first, squares = reduced(project)
        if not np.isfinite(squares).all():
            raise ValueError(f"operator returned NaN, Inf or values beyond {v.dtype_of(W[0])}")
    second, rest = reduced(second_pass)
    left = rest - [fsum(np.square(h.view(np.float64))) for h in second]
    pending = second
    if (left < .5 * rest).any():
        left = v.sums(stage, len(W), lengths)
        pending = [None] * len(W)
    return [_Projected(*step) for step in zip(
        W, pending, [a + b for a, b in zip(first, second)], np.sqrt(np.maximum(left, 0.)),
        np.sqrt(squares), shift)]


def fgmres(v, op, B, X, tol, atol, scalar, limit, restart, solve, blocks, callback, zero_guess, *,
           entries):
    """Overwrite the start X by the solutions. Return the status of each column.

    Every column takes the steps of a separate solve. Up to 8 columns advance together, or
    all of them with a callback, which reports every column after each step.
    """
    settings = np.geterr()

    def user(func, *args):
        with np.errstate(**settings):
            return func(*args)

    k = B.shape[1]
    width = 8 if callback is None else max(k, 1)
    op = Matrix(v, op, entries)
    info = np.zeros(k, dtype=np.int64)
    with np.errstate(all="ignore"):
        for start in range(0, k, width):
            part = slice(start, start + width)
            info[part] = _fgmres(v, op, B[:, part], X[:, part], tol[part], atol[part], scalar,
                                 limit, restart, solve, blocks, callback, zero_guess, user)
    return info


def _fgmres(v, op, B, X, tol, atol, scalar, limit, restart, solve, blocks, callback, zero_guess,
            user):
    rows = v.rows
    k = B.shape[1]
    dtype = v.dtype_of(B)
    info = np.full(k, max(1, limit), dtype=np.int64)
    goal = Goal(v, B, tol, atol)
    op.lowest = goal.lowest(zero_guess)
    R, powers = user(true_residual, v, op, B, X, zero_guess)
    norms = np.sqrt(v.square_norms(R))
    ids = np.arange(k)
    done = goal.met(ids, norms, powers)
    info[done] = 0
    if done.all() or not limit:
        return info
    report = np.ldexp(norms, powers)
    work, matrix_shift = op.iteration(dtype)
    size = min(restart, limit, rows.n)
    ids = ids[~done]
    cycles = v.checked("FGMRES storage", lambda: [_Cycle(v, size, dtype, solve is not None)
                                                  for _ in ids])
    for c, j in zip(cycles, ids):
        c.start(R[:, j], norms[j], size)
    powers = powers[ids]

    def spare(count):
        """Vectors for a rank that goes on after an error. M may overwrite them, unlike b."""
        return X[:, :count]

    def directions():
        return [c.direction() for c in cycles]

    def preconditioned(V):
        """M applied to the columns V. M may communicate, so every rank makes every call."""
        if blocks and len(V) > 1:
            Y = v.attempt(v.stack, V, default=spare(len(V)))
            Z = v.attempt(user, solve, Y, default=Y)
            return [Z[:, i] for i in range(len(V))]
        return [v.attempt(user, solve, v.attempt(v.copy, x, default=x), default=x) for x in V]

    def store(Z):
        if solve is not None:
            for c, z in zip(cycles, Z):
                c.Z[c.size] = z
        return v.cast(v.stack(Z), dtype)

    def columns(W):
        W = v.cast(W, dtype)
        return [W] if W.ndim == 1 else v.columns(W)

    # Residual norm and exponent of the last solution of each column, with a bound for the
    # rounding errors, and solutions that are better than a later one.
    reached = {j: (norms[j], powers[i]) for i, j in enumerate(ids)}
    best: dict = {}

    def below(x, y):
        return x[0] < np.ldexp(y[0], y[1] - x[1])

    def keep(j, before, now):
        """Remember the solution from before if a cycle made it worse.

        In exact arithmetic none does. Rounding errors take over if A is singular and b is
        outside its range, or if M is far from an inverse.
        """
        old, reached[j] = reached[j], now
        if below(old, now) and (j not in best or below(old, best[j][1])):
            best[j] = v.attempt(lambda: v.copy(before)), old
        elif j in best and not below(best[j][1], now):
            del best[j]

    growth = 1 / np.finfo(dtype).eps

    def diverged(j):
        """Whether the residual has grown by 1/eps since the best solution.

        The next cycle could at most come back to that solution, since the rounding errors of x
        are now as large as its residual. Going on can overflow.
        """
        return j in best and below((best[j][1][0] * growth, best[j][1][1]), reached[j])

    residual_eps = np.finfo(np.result_type(dtype, np.float64) if op.stored else dtype).eps

    def rounding(active):
        """Estimate the rounding errors of residuals, eps |A| |x|, as numbers and exponents.

        If A is nearly singular, a huge x can seem to have a small residual.
        """
        x = v.pick(X, ids[active])
        exponents = v.powers(x)
        lengths = np.sqrt(v.square_norms(v.attempt(v.scale, x, -exponents, default=x)))
        parts = [cycles[i] for i in active]
        inputs = np.ones(sum(c.size for c in parts))
        if solve is not None:
            inputs = np.sqrt(v.sums("norms", len(inputs), lambda: v.host(
                [v.square(c.Z[m]) for c in parts for m in range(c.size)])))
        gains = np.concatenate([c.sizes[:c.size] for c in parts]) / inputs
        gains[~np.isfinite(gains)] = 0
        first = np.cumsum([0] + [c.size for c in parts[:-1]])
        return residual_eps * np.maximum.reduceat(gains, first) * lengths, exponents + matrix_shift

    def update():
        """Add the corrections of finished cycles. Keep the solutions before them."""
        before = v.take(X, ids[ended])
        for i in np.flatnonzero(ended):
            j = ids[i]
            step, exponent = cycles[i].correction()
            X[:, j] = v.add_scaled(X[:, j], step, powers[i] - matrix_shift + exponent)
        return before

    # dist.matrix can leave its error checks to the next reduction.
    own = type(work).__module__.startswith("schurilu.")
    unchecked = getattr(work, "product", None) if own else None
    for step in range(1, limit + 1):
        # After an error a rank goes on until the next reduction reports it.
        Z = v.attempt(directions, default=[spare(k)[:, i] for i in range(len(ids))])
        if solve is not None:
            Z = preconditioned(Z)
        Z = v.attempt(store, Z, default=spare(len(ids)))
        if unchecked is not None:
            W = v.attempt(user, unchecked, Z[:, 0] if len(ids) == 1 else Z)
        else:
            W = user(work.matvec, Z[:, 0]) if len(ids) == 1 else user(work.matmat, Z)
        W = v.attempt(columns, W)
        steps = _orthogonalize(v, cycles, W)
        norms = np.array([c.extend(s) for c, s in zip(cycles, steps)])
        ended = np.array([c.ended for c in cycles]) | goal.met(ids, norms, powers)
        done = np.zeros_like(ended)
        if ended.any():
            chosen = ids[ended]
            before = v.checked("FGMRES update", update)
            R, powers[ended] = user(true_residual, v, op, v.pick(B, chosen),
                                     v.pick(X, chosen))
            norms[ended] = np.sqrt(v.square_norms(R))
            done[ended] = goal.met(chosen, norms[ended], powers[ended])
            info[chosen] = np.where(done[ended], 0, step)
            errors = np.zeros(len(ids))
            # Without real progress x may have grown instead.
            slow = [i for i in np.flatnonzero(ended & ~done) if ids[i] in best
                    or not below((2 * norms[i], powers[i]), reached[ids[i]])]
            if slow:
                error, exponent = rounding(np.array(slow))
                errors[slow] = np.ldexp(error, exponent - powers[slow])
            for column, i in enumerate(np.flatnonzero(ended)):
                if not done[i]:
                    keep(ids[i], before[:, column], (norms[i] + errors[i], powers[i]))
                    if diverged(ids[i]):
                        done[i] = True
                        norms[i], powers[i] = best[ids[i]][1]
            for i, r in zip(np.flatnonzero(ended), v.attempt(
                    v.columns, R, default=[R[:, i] for i in range(len(chosen))])):
                cycles[i].start(r, norms[i], min(restart, limit - step, rows.n))
        if callback is not None:
            report[ids] = np.ldexp(norms, powers)
            v.checked("FGMRES callback", user, callback,
                      float(report[0]) if scalar else report.copy())
        if done.any():
            ids, powers = ids[~done], powers[~done]
            cycles = [c for c, stop in zip(cycles, done) if not stop]
        if not len(ids):
            break
    left = [j for j in best if info[j]]
    if left:
        v.checked("FGMRES update", lambda: [v.assign(X, j, best[j][0]) for j in left])
    return info
