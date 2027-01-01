from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.sparse import issparse

from schurilu import backend as _backend
from schurilu._operators import (
    check_shape, checked, native, on_columns, python_action, scale_power2, takes_blocks,
)
from schurilu.utils._helpers import _canonical_csr

from ._common import (
    Tolerance, block_guess, parallel_inputs, precise, scaled_vector, tolerances, true_residual,
    working_dtype,
)


class _Breakdown(ArithmeticError):
    pass


def block_pcg(A, B, x0, M, tol, maxiter, atol, callback, block_size, backend):
    """Block CG for the columns of B, in equal groups of at most block_size.

    The iterations run on a system scaled by powers of two. Return None if this would lose
    entries of A or of a start that seems to solve its system. Separate solves scale less.
    """
    A, runtime = parallel_inputs(A, M)
    n, k = B.shape
    dtype = working_dtype(A, B, M)
    start = None if x0 is None else block_guess(x0, B)
    if start is not None:
        dtype = np.result_type(dtype, start.dtype)
    relative = tolerances(tol, k, "tol")
    absolute = tolerances(0. if atol is None else atol, k, "atol")
    compiled = _backend._use_compiled(dtype, backend)
    check_shape(A, n)
    check_shape(M, n)

    wide = np.result_type(dtype, np.float64)
    if issparse(A) and A.format != "csr":
        A = _canonical_csr(A, wide)  # sums duplicates in dtype wide
    original = A
    A, a_exp = _scaled_operator(A, dtype)
    if A is None:
        return None
    A_wide = _widened(A, wide)
    if dtype == wide:
        A = A_wide
    b_exp = _exponents(B)
    rhs = scale_power2(B.astype(wide), -b_exp)
    lost = np.zeros(k, dtype=bool)
    solved = np.full(k, np.nan)  # residual norms of starts checked with the given system
    if start is None:
        X = np.zeros((n, k), dtype=dtype)
    else:
        # Scale by the larger one of b and A x0. If b would be lost, start from zero, unless
        # x0 solves the system. The size of A x0 is not known if A is an operator.
        x_exp = _exponents(start) + a_exp
        zero = ~start.any(axis=0)
        limit = np.finfo(dtype)
        lost = ~zero & rhs.any(axis=0) & (x_exp - b_exp > -limit.minexp - limit.nmant)
        for j in np.flatnonzero(lost):
            solved[j] = _solved(original, B[:, j], start[:, j].astype(dtype), relative[j],
                                absolute[j])
        lost &= np.isnan(solved)
        if maxiter and lost.any():
            start = np.where(lost, 0, start)
            zero |= lost
            lost[:] = False
        larger = np.where(zero | (rhs.any(axis=0) & (b_exp > x_exp)), b_exp, x_exp)
        rhs = scale_power2(rhs, b_exp - larger)
        b_exp = larger
        X = scale_power2(start.astype(wide), a_exp - b_exp).astype(dtype)
    with np.errstate(over="ignore", under="ignore"):
        limits = np.maximum(np.ldexp(absolute, -b_exp), relative * _norms(rhs))
    rhs = rhs.astype(dtype)

    residual = _residual(A_wide, n, dtype)
    norms = _norms(rhs if start is None else residual(rhs, X))
    if not np.isfinite(norms).all():
        raise ValueError("residual contains NaN or Inf")
    checked_start = ~np.isnan(solved)
    with np.errstate(over="ignore", under="ignore"):
        norms[checked_start] = np.ldexp(solved, -b_exp)[checked_start]
    settled = (norms <= limits) & ~lost | checked_start
    # Even if A and X round-trip, an underflow in A @ X can hide a residual
    # when the scaled tolerance itself is subnormal or zero.
    tiny = np.finfo(dtype).tiny
    tiny_limit = limits < tiny
    if maxiter and ((norms < np.sqrt(tiny)) & ~settled).any():
        # Separate solves normalize the residual before its square can underflow.
        return None
    if start is not None:
        rounded = (scale_power2(X.astype(wide), b_exp - a_exp) != start).any(axis=0)
        for j in np.flatnonzero(settled & ~checked_start & (rounded | (tiny_limit & ~zero))):
            if np.isnan(_solved(original, B[:, j], start[:, j].astype(dtype), relative[j],
                                absolute[j])):
                return None
    info = np.where(settled, 0, max(1, maxiter)).astype(np.int64)
    active = np.flatnonzero(info)
    if maxiter and active.size:
        if compiled:
            solve = _compiled_solver(A, A_wide, M, n, dtype, runtime)
        else:
            matmat, psolve = _block_action(A, n, dtype, False), _block_action(M, n, dtype, True)

            def solve(*args):
                return _solve(matmat, psolve, residual, *args)

        for group in np.array_split(active, -(-active.size // block_size)):

            def report(values, columns=group):
                assert callback is not None
                norms[columns] = values
                with np.errstate(over="ignore", under="ignore"):
                    scaled = np.ldexp(norms, b_exp)
                callback(scaled)

            X[:, group], info[group] = solve(rhs[:, group], X[:, group], limits[group], maxiter,
                                             report if callback is not None else None)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = scale_power2(X, b_exp - a_exp).astype(dtype)
        rounded = (scale_power2(result, a_exp - b_exp) != X).any(axis=0)
    for j in np.flatnonzero((info == 0) & ~settled & (rounded | tiny_limit)):
        if not np.isfinite(result[:, j]).all() or np.isnan(
                _solved(original, B[:, j], result[:, j], relative[j], absolute[j])):
            info[j] = max(1, maxiter)
    if start is not None:
        kept = settled if maxiter else np.ones(k, dtype=bool)
        result[:, kept] = start[:, kept]
    return result, info


def _solved(A, b, x, tol, atol):
    """Residual norm of x if it meets the tolerance in the system as given, otherwise NaN."""
    scaled, exponent = scaled_vector(b.astype(np.result_type(x, np.float64)))
    limit = Tolerance(atol, tol * np.linalg.norm(scaled), exponent)
    try:
        r, exponent = true_residual(A, b, x)
    except ValueError:  # A x overflows
        return np.nan
    norm = np.linalg.norm(r)
    with np.errstate(over="ignore"):
        return np.ldexp(norm, exponent) if norm <= limit(exponent) else np.nan


def _exponents(V):
    peak = np.max(np.abs(V.real), axis=0, initial=0)
    if np.iscomplexobj(V):
        peak = np.maximum(peak, np.max(np.abs(V.imag), axis=0, initial=0))
    return np.frexp(np.asarray(peak, dtype=np.result_type(peak, np.float32)))[1]


def _squares(V):
    total = np.einsum("ij,ij->j", V.real, V.real, dtype=np.float64)
    if np.iscomplexobj(V):
        total += np.einsum("ij,ij->j", V.imag, V.imag, dtype=np.float64)
    return total


def _norms(V):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        total = _squares(V)
        norms = np.sqrt(total)
        # Scale columns whose squares may have over- or underflowed.
        for j in np.flatnonzero(~((total > 1e-280) & (total < 1e300))):
            v = V[:, [j]].astype(np.result_type(V, np.float64))
            if np.isfinite(v).all():
                exponent = _exponents(v)
                norms[j] = np.ldexp(np.sqrt(_squares(scale_power2(v, -exponent))), exponent)[0]
            else:
                norms[j] = np.inf
    return norms


def _exceeds(V, exponent, axis=None):
    """Whether V, or each column for axis=0, has entries above 2**exponent or NaN."""
    bound = np.ldexp(1., exponent)
    parts = (V.real, V.imag) if np.iscomplexobj(V) else (V,)
    return ~np.logical_and.reduce([(p.min(axis=axis, initial=0) >= -bound)
                                   & (p.max(axis=axis, initial=0) <= bound) for p in parts])


def _diverged(V):
    """Whether V explains that an operator returned NaN or Inf for it."""
    return _exceeds(V, np.finfo(V.dtype).maxexp // 2)


def _scaled_operator(A, dtype):
    """Return an explicit A times 2**-shift if its entries are extreme, None if some get lost."""
    if issparse(A):
        values = A.data
    elif isinstance(A, np.ndarray):
        values = A
    else:
        return A, 0
    if values.dtype.kind not in "fc" or not values.size:
        return A, 0
    shift = int(_exponents(values.reshape(-1, 1))[0])
    if abs(shift) <= np.finfo(dtype).maxexp // 4:
        return A, 0
    with np.errstate(under="ignore"):
        scaled = scale_power2(values.astype(np.result_type(values, np.float64)), -shift)
    # A subnormal coefficient can disappear as soon as it is multiplied by
    # a normalized vector. Check both components in the iteration dtype.
    tiny = np.finfo(dtype).tiny
    if ((values.real != 0) & (np.abs(scaled.real) < tiny)).any() or (
            np.iscomplexobj(values) and ((values.imag != 0) & (np.abs(scaled.imag) < tiny)).any()):
        return None, 0
    if not issparse(A):
        return scaled, shift
    A = A.copy()
    A.data = scaled
    return A, shift


def _block_action(op, n, dtype, inverse):
    if op is None:
        return np.copy
    name = "preconditioner" if inverse else "operator"
    if (issparse(op) or isinstance(op, np.ndarray)) and np.iscomplexobj(op) and dtype.kind != "c":
        raise TypeError(f"{name} is complex in a real solve")
    if issparse(op) or isinstance(op, np.ndarray):
        op = op.astype(dtype, copy=False)

        def matmat(V):
            Y = np.asarray(op @ V, dtype=dtype)
            if not np.isfinite(Y).all():
                raise ValueError(f"{name} returned NaN or Inf")
            return Y

        return matmat
    return on_columns(op, n, dtype, inverse)


def _widened(A, wide):
    """An explicit A with entries of dtype wide. It shares all arrays that need no conversion."""
    if issparse(A) and A.dtype != wide:
        return type(A)((A.data.astype(wide), A.indices, A.indptr), shape=A.shape)
    return A.astype(wide, copy=False) if isinstance(A, np.ndarray) else A


def _residual(A, n, dtype):
    """Residual in at least double precision. An explicit A comes from _widened."""
    explicit = issparse(A) or isinstance(A, np.ndarray)
    wide = np.result_type(dtype, np.float64)
    if explicit:

        def apply(X):
            return A @ X.astype(wide)
    else:
        apply = _block_action(A, n, wide, False)

    def residual(B, X):
        with np.errstate(over="ignore", invalid="ignore"):
            return B.astype(wide) - precise(A, apply, X.dtype)(X.astype(wide))

    return residual


def _compiled_solver(A, A_wide, M, n, dtype, runtime=None):
    wide = np.result_type(dtype, np.float64)
    explicit = issparse(A) or isinstance(A, np.ndarray)
    compact = runtime is not None
    verify = None
    if dtype != wide:
        verify = (native(A_wide, n, wide, inverse=False, compact=compact) if explicit
                  else _wide_action(A, n, dtype, wide))
    matvec = _guarded(native(A, n, dtype, inverse=False, compact=compact))
    precond = _guarded(native(M, n, dtype))

    def solve(B, X, limits, maxiter, report):
        x, info = _backend._core.block_pcg(
            matvec, precond, verify, np.ascontiguousarray(B).ravel(),
            np.ascontiguousarray(X).ravel(), np.ascontiguousarray(limits), maxiter, report,
            runtime)
        return x.reshape(X.shape), info

    return solve


def _wide_action(A, n, dtype, wide):
    """Descriptor of an operator that gets vectors in dtype and may return more accurate ones."""
    descriptor = _guarded(python_action(checked(A, n, wide, inverse=False, owned=True),
                                        takes_blocks(A, inverse=False)))

    def narrow(apply):
        apply = precise(A, apply, dtype)
        return lambda x, *width: apply(x, *width).astype(wide, copy=False)

    return ("callback", *(apply and narrow(apply) for apply in descriptor[1:]))


def _guarded(descriptor):
    """Let a Python action return NaN if its input is the reason, so that the solver can recover."""
    if descriptor[0] != "callback":
        return descriptor

    def guard(apply):
        def call(x, *width):
            diverged = _diverged(x)  # apply may overwrite x
            try:
                return apply(x, *width)
            except ValueError:
                if diverged:
                    return np.full_like(x, np.nan)
                raise

        return call

    return ("callback", *(apply and guard(apply) for apply in descriptor[1:]))


def _product(X, Y):
    wide = np.result_type(X.dtype, np.float64)
    return X.astype(wide, copy=False).conj().T @ Y.astype(wide, copy=False)


def _gram(X, Y):
    G = _product(X, Y)
    return 0.5 * (G + G.conj().T)


def _asymmetric(X, Y):
    """Whether X^H Y with Y = M^-1 X shows that M is not Hermitian."""
    G = _product(X, Y)
    return np.abs(G - G.conj().T).max() > 1000 * np.finfo(X.dtype).eps * np.abs(G).max()


def _recoverable(apply):
    """Report a breakdown if the iteration has diverged so far that apply fails."""
    def call(V):
        try:
            return apply(V)
        except ValueError:
            if _diverged(V):
                raise _Breakdown from None
            raise

    return call


def _normalized(psolve, extreme):
    """Multiply M^-1 by a fixed power of two if its first result is extreme."""
    shift = None

    def apply(V):
        nonlocal shift
        Y = psolve(V)
        if shift is None:
            shift = int(_exponents(Y.reshape(-1, 1))[0] - _exponents(V.reshape(-1, 1))[0])
            if abs(shift) <= extreme:
                shift = 0
        return scale_power2(Y, -shift) if shift else Y

    return apply


def _cholesky(G, cut):
    """G[p][:, p] = C^H C on the leading rank, pivoted if a pivot is <= cut."""
    m = len(G)
    try:
        C = np.linalg.cholesky(G).conj().T
        if (C.diagonal().real ** 2 > cut).all():
            return C, np.arange(m), m
    except np.linalg.LinAlgError:
        pass
    G = G.copy()
    p = np.arange(m)
    C = np.zeros_like(G)
    for i in range(m):
        j = i + int(np.argmax(G.diagonal().real[i:]))
        pivot = G[j, j].real
        if not pivot > cut:
            return C[:i], p, i
        if j != i:
            G[[i, j]] = G[[j, i]]
            G[:, [i, j]] = G[:, [j, i]]
            C[:, [i, j]] = C[:, [j, i]]
            p[[i, j]] = p[[j, i]]
        C[i, i] = np.sqrt(pivot)
        C[i, i + 1:] = G[i, i + 1:] / C[i, i].real
        G[i + 1:, i + 1:] -= np.outer(C[i, i + 1:].conj(), C[i, i + 1:])
    return C, p, m


def _factor(G, cut):
    C, p, rank = _cholesky(G, cut)
    return C, p, rank, solve_triangular(C[:, :rank], np.eye(rank), check_finite=False)


def _local(func, *args, default=None):
    return func(*args)


def _basis(T, scale, psolve, *, norms=_norms, product=_product, once=_local, attempt=_local):
    """Factor T = Q C with Q^H Z = I and Z = M^-1 Q, without columns that are roundoff.

    Pivoted Cholesky QR in the M^-1 inner product. Columns left over by one pass are
    orthogonalized again and enter the next pass with a new M^-1 product. For distributed
    rows, norms and product sum over all ranks, once factors on one of them and attempt
    goes on with a default if local work fails.
    """
    dtype = T.dtype
    eps = np.finfo(dtype).eps
    lengths = norms(T)
    noise = 100 * eps * np.maximum(scale, lengths)
    rest = np.flatnonzero(lengths > noise)
    Q = np.empty((len(T), 0), dtype=dtype)
    Z = Q
    C = np.empty((0, T.shape[1]), dtype=np.result_type(dtype, np.float64))

    def pick(B, columns):
        return attempt(lambda: B[:, columns], default=B[:, :len(columns)])

    V = pick(T, rest)
    while rest.size:
        Y = psolve(V)
        G = product(V, Y)
        G = 0.5 * (G + G.conj().T)
        d = G.diagonal().real
        if not np.isfinite(d).all() or (d <= 0).any():
            if len(C) and np.isfinite(d).all():
                keep = np.flatnonzero(d > 0)
                rest, V, Y, G, d = rest[keep], pick(V, keep), pick(Y, keep), G[keep][:, keep], d[keep]
                if not rest.size:
                    break
            else:
                raise _Breakdown
        size = np.sqrt(d)
        R, p, rank, inverse = once(_factor, G / size / size[:, None], np.sqrt(eps))
        lead, trail = p[:rank], p[rank:]
        inverse = inverse / size[lead, None]
        q, z = (attempt(lambda: B[:, lead] @ inverse.astype(dtype), default=B[:, :rank])
                for B in (V, Y))
        row = np.zeros((rank, C.shape[1]), dtype=C.dtype)
        row[:, rest[p]] = R * size[p]
        Q, Z = (attempt(np.hstack, [B, b], default=T[:, :len(C) + rank])
                for B, b in ((Q, q), (Z, z)))
        C = np.vstack([C, row])
        rest = rest[trail]
        if not rest.size:
            break
        V = attempt(lambda: V[:, trail] - q @ row[:, rest].astype(dtype),
                    default=V[:, :len(trail)])
        for _ in range(2):
            c = product(Z, V)
            V = attempt(lambda: V - Q @ c.astype(dtype), default=V)
            C[:, rest] += c
        keep = np.flatnonzero(norms(V) > noise[rest])
        rest, V = rest[keep], pick(V, keep)
    return Q, Z, C


def _solve(matmat, psolve, residual, B, X, limits, maxiter, report):
    """Dubrulle's block CG (DR-BCG) for one group of columns.

    R = Q sigma with Q^H M^-1 Q = I replaces the residual block. Each iteration applies
    A and M^-1 once. Columns that fail the final residual check start again. If a block
    breaks down, its unfinished columns start over in two halves from the last checked
    solution, so that a column with a component where A or M is not positive definite does
    not spoil the others.

    S^H Q = I and the short recurrence of S need a Hermitian M. If M is not Hermitian,
    both are replaced by explicit projections as in flexible CG.
    """
    n, k = B.shape
    dtype = X.dtype
    wide = np.result_type(dtype, np.float64)
    eps = float(np.finfo(dtype).eps)
    # Residuals cannot grow this much if A and M are positive definite.
    growth = min(eps ** -4, float(np.finfo(dtype).max) ** 0.5)
    info = np.zeros(k, dtype=np.int64)
    norms = _norms(residual(B, X))
    if not np.isfinite(norms).all():
        raise ValueError("residual contains NaN or Inf")
    stack = [(np.flatnonzero(norms > limits), 0)]
    matmat = _recoverable(matmat)
    psolve = _normalized(_recoverable(psolve), np.finfo(dtype).maxexp // 4)
    flexible = False

    def evaluate(D, exponent, columns):
        """X + D with recomputed residual norms, infinite where one of them overflows."""
        with np.errstate(over="ignore", invalid="ignore"):
            V = X[:, columns] + scale_power2(D, exponent).astype(dtype)
        lost = _exceeds(V, np.finfo(dtype).maxexp - 16, axis=0)
        V[:, lost] = 0
        size = _norms(residual(B[:, columns], V))
        size[lost] = np.inf
        return V, size

    while stack:
        columns, checked_step = stack.pop()
        step = checked_step
        if not columns.size:
            continue
        R = residual(B[:, columns], X[:, columns])
        exponent = _exponents(R)
        R = scale_power2(R, -exponent)
        bound = np.ldexp(limits[columns], -exponent)
        checked = norms[columns]
        D = np.zeros((n, columns.size), dtype=dtype)
        met, met_size = np.empty_like(D), np.full(columns.size, np.inf)

        def recover(pick):
            """Accept columns of met that pass the residual check."""
            pick = pick[np.isfinite(met_size[pick])]
            if pick.size:
                V, size = evaluate(met[:, pick], exponent[pick], columns[pick])
                good = size <= limits[columns[pick]]
                X[:, columns[pick[good]]] = V[:, good]
                norms[columns[pick[good]]] = size[good]

        broken = False
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                T = R.astype(dtype)
                Q, Z, sigma = _basis(T, np.zeros(columns.size), psolve)
                flexible = flexible or _asymmetric(Q, Z)
                S = Z
                while True:
                    W = matmat(S)
                    G = _gram(S, W)
                    d = G.diagonal().real
                    if not np.isfinite(G).all() or not (d > 0).all():
                        raise _Breakdown
                    size = 1 / np.sqrt(d)
                    try:
                        factor = cho_factor(G * size * size[:, None], check_finite=False)
                    except np.linalg.LinAlgError:
                        raise _Breakdown from None
                    xi = size[:, None] * cho_solve(factor, np.diag(size).astype(wide))
                    step_size = xi @ _product(S, Q) if flexible else xi
                    D += S @ (step_size @ sigma).astype(dtype)
                    T = Q - W @ step_size.astype(dtype)
                    step += 1
                    scale = _norms(Q)
                    estimate = np.sqrt(np.maximum(
                        np.einsum("ij,ij->j", sigma.conj(), _gram(T, T) @ sigma).real, 0))
                    if not (estimate <= growth).all():
                        raise _Breakdown
                    if (estimate <= bound).all() or step == maxiter:
                        break
                    # A column can grow again if A is singular and another one is inconsistent.
                    save = (estimate <= bound) & (estimate < 0.1 * met_size)
                    met[:, save], met_size[save] = D[:, save], estimate[save]
                    norms[columns] = np.ldexp(estimate, exponent)
                    try:
                        Q, Z, zeta = _basis(T, scale, psolve)
                    except _Breakdown:
                        if report is not None:
                            report(norms)
                        raise
                    if not Q.shape[1]:
                        break  # reported below with recomputed norms
                    if report is not None:
                        report(norms)
                    follow = -xi @ _product(W, Z) if flexible else zeta.conj().T
                    S = Z + S @ follow.astype(dtype)
                    sigma = zeta @ sigma
        except _Breakdown:
            broken = True
        norms[columns] = checked
        if broken and columns.size > 1:
            recover(np.arange(columns.size))
            rest = columns[norms[columns] > limits[columns]]
            half = (rest.size + 1) // 2
            stack += [(rest[half:], checked_step), (rest[:half], checked_step)]
            continue
        V, size = evaluate(D, exponent, columns)
        recover(np.flatnonzero(size > limits[columns]))
        overflow = np.isinf(size)
        use = ~overflow & (norms[columns] > limits[columns])
        X[:, columns[use]], norms[columns[use]] = V[:, use], size[use]
        if report is not None:
            report(norms)
        failing = norms[columns] > limits[columns]
        if broken:
            info[columns[failing]] = -(step + 1)
        elif step == maxiter:
            info[columns[failing]] = np.where(overflow, -step, maxiter)[failing]
        else:
            stack.append((columns[failing], step))
    return X, info
