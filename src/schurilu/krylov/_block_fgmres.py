from __future__ import annotations

from math import frexp
from typing import NamedTuple

import numpy as np
from scipy.linalg import get_blas_funcs, qr, solve_triangular, svd
from scipy.sparse import issparse

from schurilu import backend as _backend
from schurilu._operators import check_shape, native, on_columns, scale_power2

from ._common import (
    Tolerance,
    add_scaled,
    block_guess,
    iteration_matrix,
    lift_exponent,
    lift_matrix,
    native_matrix,
    parallel_inputs,
    precise,
    tolerances,
    true_residual,
)

# Fraction of each column's threshold that a deflated direction may still hold.
DEFLATION = {"rank": 0., "restart": .5, "step": 1.}
_NOISE = 16


def block_fgmres(A, B, x0, M, tol, maxiter, restart, atol, callback, block_size, deflation,
                 dtype, backend):
    """Block FGMRES for the columns of B, in equal groups of at most block_size."""
    A, runtime = parallel_inputs(A, M)
    n, k = B.shape
    if x0 is None:
        X = np.zeros((n, k), dtype=dtype, order="F")
    else:
        x0 = block_guess(x0, B)
        X = np.array(x0, dtype=np.result_type(x0.dtype, dtype), order="F")
    relative = tolerances(tol, k, "tol")
    absolute = tolerances(0. if atol is None else atol, k, "atol")
    check_shape(A, n)
    check_shape(M, n)
    if issparse(A) and A.format in ("lil", "dok"):
        A = A.tocsr()
    norms = np.full(k, np.nan)
    info = np.zeros(k, dtype=np.int64)
    groups: dict = {}
    for j in range(k):
        shift, limits = _lift(A, B[:, j], X[:, j], relative[j], absolute[j])
        norms[j] = np.ldexp(limits.norm, limits.exponent + shift)
        groups.setdefault(shift, []).append((j, limits))
    if callback is not None and (k > block_size or len(groups) > 1) and X.any():
        # Norms of the groups that wait.
        _, beta, exponents = _residuals(A, B, X)
        norms = np.ldexp(beta, exponents)
    compiled = _backend._use_compiled(X.dtype, backend) and n < 2**31
    routines = _routines(X.dtype) if compiled else None
    for shift, columns in groups.items():
        matrix = lift_matrix(A, X.dtype, shift)[0]
        parts = -(-len(columns) // block_size)
        for part in range(parts):  # of equal size, to within one column
            group = columns[part * len(columns) // parts:(part + 1) * len(columns) // parts]
            index = [j for j, _ in group]
            limits = [t for _, t in group]

            def report(values, exponents):
                norms[index] = np.ldexp(values, exponents + shift)
                callback(norms.copy())

            rhs = np.asfortranarray(B[:, index], dtype=X.dtype)
            if shift:
                rhs = np.asfortranarray(scale_power2(rhs, -shift))
            args = (matrix, M, rhs, np.asfortranarray(X[:, index]), limits, maxiter, restart,
                    deflation, None if callback is None else report)
            X[:, index], info[index] = (_solve_python(*args) if routines is None
                                        else _solve_compiled(routines, *args, runtime=runtime))
    return X, info


class _Limits(NamedTuple):
    """Convergence threshold and rounding level of a column, with ||b|| = norm * 2**exponent."""
    threshold: Tolerance
    norm: float
    exponent: int


def _lift(A, b, x, tol, atol):
    """Scale a tiny system as the single-vector solvers do. Return (shift, limits)."""
    norm, exponent = _scaled_norms(b[:, None].astype(np.result_type(x.dtype, np.float64)))[1:]
    norm, exponent = float(norm[0]), int(exponent[0])
    tiny = norm == 0 or exponent <= np.finfo(x.dtype).minexp
    shift = lift_exponent(A, x.dtype, exponent, tiny_rhs=tiny, x=x)
    fraction, tol_exp = frexp(tol)
    with np.errstate(over="ignore"):
        absolute = np.ldexp(atol, -shift)
    threshold = Tolerance(absolute, fraction * norm, tol_exp + exponent - shift)
    return shift, _Limits(threshold, norm, exponent - shift)


def _peaks(W):
    peak = np.max(np.abs(W.real), axis=0, initial=0)
    if np.iscomplexobj(W):
        peak = np.maximum(peak, np.max(np.abs(W.imag), axis=0, initial=0))
    return peak


def _norms(W):
    return np.linalg.norm(W, axis=0)


def _scaled_norms(R):
    exponents = np.frexp(_peaks(R))[1]
    R = scale_power2(R, -exponents)
    return R, _norms(R), exponents


def _checked(y, dtype, what):
    if np.iscomplexobj(y) and np.dtype(dtype).kind != "c":
        raise TypeError(f"{what} returned complex values in a real solve; "
                        "use fgmrez")
    if not np.isfinite(y).all():
        raise ValueError(f"{what} returned NaN or Inf")
    return np.asfortranarray(y, dtype=dtype)


def _block_action(op, n, dtype, inverse=True):
    """Apply an operator to the columns of an (n, k) array."""
    if op is None:
        return np.copy
    if not inverse and (isinstance(op, np.ndarray) or issparse(op)):
        return lambda X: _checked(op @ X, dtype, "operator")
    apply = on_columns(op, n, dtype, inverse)
    return lambda X: np.asfortranarray(apply(X))


def _residuals(A, B, X):
    """Scaled true residuals of the columns, their norms and exponents."""
    wide = np.result_type(X.dtype, np.float64)
    matrix = isinstance(A, np.ndarray) or issparse(A)
    V = X.astype(wide, copy=False)
    with np.errstate(over="ignore", invalid="ignore"):
        product = A @ V if matrix else precise(A, _block_action(A, len(B), wide, False), X.dtype)(V)
        R = B.astype(wide) - product
    if np.isfinite(R).all():
        return _scaled_norms(R)
    columns, exponents = zip(*(true_residual(A, b, x) for b, x in zip(B.T, X.T)))
    R = np.column_stack(columns)
    return R, _norms(R), np.array(exponents)


def _gemm(V, W, adjoint=False):
    if not np.iscomplexobj(V):
        return (V.T if adjoint else V) @ W
    return get_blas_funcs("gemm", (V, W))(1, V, W, trans_a=2 if adjoint else 0)


def _cholesky_qr(W):
    """Factor W = QC through its Gram matrix; None when W is too ill conditioned for that.

    Also return a lower bound for the smallest singular value of W.
    """
    try:
        C = np.linalg.cholesky(_gemm(W, W, adjoint=True)).conj().T
    except np.linalg.LinAlgError:
        return None
    if not (abs(C.diagonal()) > 0).all():
        return None
    inverse = solve_triangular(C, np.eye(len(C), dtype=C.dtype))
    smallest = 1 / np.sqrt(np.linalg.norm(inverse, 1) * np.linalg.norm(inverse, np.inf))
    if not smallest > 10 * np.sqrt(np.finfo(W.dtype).eps):
        return None
    return np.asfortranarray(W @ inverse), C, smallest


def _orthonormalize(V, W):
    """Return h, Q, T with W = Vh + QT and [V, Q] orthonormal.

    W has columns of norm one or zero; Q has as many columns as W adds directions to V above
    rounding level.
    """
    n, k = W.shape
    b = V.shape[1]
    rounding = _NOISE * np.finfo(W.dtype).eps
    h = np.zeros((b, k), dtype=W.dtype)
    T = np.eye(k, dtype=W.dtype)
    for _ in range(5):
        if b:
            c = _gemm(V, W, adjoint=True)
            W = np.asfortranarray(W - _gemm(V, c))
            h += c @ T
        factors = _cholesky_qr(W) if W.shape[1] <= n - b else None
        if factors is None:
            W, C = qr(W, mode="economic")
            U, s, Vh = svd(C, full_matrices=False)
            rank = min(n - b, int(np.count_nonzero(s > rounding)))
            if rank < W.shape[1]:
                W, C = W @ U[:, :rank], s[:rank, None] * Vh[:rank]
            W = np.asfortranarray(W)
            smallest = s[rank - 1] if rank else 1
        else:
            W, C, smallest = factors
        T = C.astype(W.dtype, copy=False) @ T
        if smallest >= .2:  # little was cancelled: no second pass
            break
    return h, W, T


def _least_squares(R, G):
    """Solve the triangular system RY = G, truncated when a pivot is at rounding level."""
    eps = len(R) * np.finfo(R.dtype).eps
    pivots = abs(R.diagonal())
    if pivots.min() > eps * pivots.max():
        return solve_triangular(R, G)
    return np.linalg.lstsq(R, G, rcond=eps)[0]


def _truncate(Y, T, G, gain, rest, limit, converged):
    """Shorten the columns of Y, the solution of TY = G, that would spoil later residuals.

    If A is singular, a residual that it cannot reduce fills the space with directions that A
    maps to almost nothing, and the minimizers can be huge combinations of them. They would stay
    in the solutions, and with them rounding errors above the tolerance. For such a column,
    weigh these errors against the residual over the truncated solutions that reach a quarter of
    the digits that can be gained. gain holds ||Az|| / ||z|| for each direction z, rest the least
    residuals and limit the thresholds, for residuals of norm one.
    """
    eps = 8 * np.finfo(T.dtype).eps  # with room for the errors of several cycles
    relative = np.where(gain > 0, gain / (gain.max() or 1), 1)
    with np.errstate(over="ignore"):
        large = eps * _norms(Y / relative[:, None]) > limit
    if not (large & (limit > 0)).any():
        return Y
    U, s, Vh = svd((T * relative).astype(T.dtype), full_matrices=False)
    s = np.maximum(s.astype(np.float64), np.finfo(np.float64).tiny)
    for j in np.flatnonzero(large & (limit > 0)):
        g = (U.conj().T @ G[:, j]).astype(np.result_type(T.dtype, np.float64))
        left = np.sqrt(np.append(np.cumsum(abs(g[::-1]) ** 2)[::-1], 0) + rest[j] ** 2)
        with np.errstate(over="ignore"):
            errors = eps * s[0] * np.sqrt(np.append(0, np.cumsum((abs(g) / s) ** 2)))
        left = np.maximum(left, errors)
        least = max(left.min(), limit[j])
        cost = np.where(left <= least ** .25, left / least + errors / limit[j], np.inf)
        rank = int(np.argmin(cost))
        # Prefer the smaller solution if it can reach the tolerance. Otherwise
        # check a predicted full solution before discarding a large correction.
        if rest[j] <= limit[j] < left[rank] and converged(j):
            continue
        Y[:, j] = Vh[:rank].conj().T @ (g[:rank] / s[:rank]) * relative
    return Y


def _weights(beta, threshold, dtype):
    """beta / threshold, bounded so that it can scale a small matrix."""
    limit = np.finfo(dtype).eps ** -2.
    with np.errstate(divide="ignore", over="ignore"):
        return np.minimum(beta / threshold, limit)


def _cycle(matvec, psolve, R, beta, threshold, noise, V, Z, limit, deflation, report, accepts):
    """Extend one Krylov space from the unit residual columns R. Return (correction, steps).

    The cycle ends after ``limit`` block steps or when Z is full, so narrower blocks run longer.
    """
    n, p = R.shape
    size_max = Z.shape[1]
    dtype = R.dtype
    fraction = DEFLATION[deflation]
    weights = _weights(beta, threshold, dtype)
    Q, G = _orthonormalize(np.empty((n, 0), dtype=dtype, order="F"), R)[1:]

    # Leave out directions at rounding level or, with "restart", below the tolerance.
    floor = np.maximum(noise, fraction * threshold) if deflation == "restart" else noise
    U, s, _ = svd(G * _weights(beta, floor, dtype), full_matrices=False)
    c = max(1, int(np.count_nonzero(s > 1)))
    dropped = np.zeros(p)
    if c < len(G):
        dropped = _norms(U[:, c:].conj().T @ G)
        Q, G = Q @ U[:, :c], U[:, :c].conj().T @ G

    # V holds s used and c candidate directions. theta @ H = [T; 0] for the block Hessenberg
    # matrix H of A Z = V H, and theta applied to the right-hand side gives G.
    V[:, :c] = Q
    T = np.zeros((size_max, size_max), dtype=dtype)
    scale = np.empty(size_max)
    theta = np.eye(c, dtype=dtype)
    s = 0
    for step in range(1, limit + 1):
        b, k = s + c, c
        if deflation == "step":
            U, sigma, _ = svd(G[s:] * weights, full_matrices=False)
            k = max(1, int(np.count_nonzero(sigma > fraction)))
            if k < c:
                F = qr(theta[s:, s:].conj().T @ U[:, :k])[0]
                V[:, s:b] = V[:, s:b] @ F
                theta[:, s:] = theta[:, s:] @ F
        k = min(k, size_max - s)
        new = slice(s, s + k)
        Z[:, new] = psolve(V[:, new])
        W, size, exponents = _scaled_norms(matvec(Z[:, new]))
        W /= np.where(size > 0, size, 1).astype(size.dtype)
        scale[new] = np.where(size > 0, np.ldexp(size.astype(np.float64), exponents), 1)
        h, Q, tail = _orthonormalize(V[:, :b], W)
        r = Q.shape[1]
        V[:, b:b + r] = Q

        h = theta @ h
        T[:s, new] = h[:s]
        reflect, corner = qr(np.vstack([h[s:], tail]))
        T[new, new] = corner[:k]
        theta = np.block([[theta, np.zeros((b, r), dtype=dtype)],
                          [np.zeros((r, b), dtype=dtype), np.eye(r, dtype=dtype)]])
        G = np.vstack([G, np.zeros((r, p), dtype=dtype)])
        theta[s:] = reflect.conj().T @ theta[s:]
        G[s:] = reflect.conj().T @ G[s:]
        s, c = s + k, c + r - k

        rest = _norms(G[s:])
        estimate = np.hypot(rest, dropped) * beta
        pivots = abs(T.diagonal()[:s])
        # Stop too when only the directions left out of the cycle remain.
        done = ((estimate <= threshold) | (rest <= .1 * dropped)).all()
        singular = pivots[new].min() <= _NOISE * np.finfo(dtype).eps * pivots.max()
        if done or singular or not c or step == limit or s == size_max:
            break
        if report is not None:
            report(estimate)
    Y = _least_squares(T[:s, :s], G[:s])
    # Normalizing A z can hide a near-null direction. Also check for a
    # coefficient whose roundoff alone could erase the entire unit residual.
    eps = np.finfo(dtype).eps
    if (pivots.min() <= eps ** .75 * pivots.max() or (estimate > .5 * beta).any()
            or (np.abs(Y) * eps > scale[:s, None] / scale[:s].max()).any()):
        size, exponents = _scaled_norms(Z[:, :s])[1:]
        length = np.ldexp(size.astype(np.float64), exponents)
        gain = np.where(T[:s, :s].any(axis=0), scale[:s] / np.where(length > 0, length, 1), 0)

        def converged(j):
            with np.errstate(over="ignore", invalid="ignore"):
                return accepts(j, Z[:, :s] @ (Y[:, j] / scale[:s]).astype(dtype))

        Y = _truncate(Y, T[:s, :s], G[:s], gain, estimate / beta, threshold / beta, converged)
    Y = Y / scale[:s, None]
    return _gemm(Z[:, :s], np.asfortranarray(Y.astype(dtype))), step


def _solve_python(A, M, B, X, limits, maxiter, restart, deflation, callback):
    n, k = B.shape
    dtype = X.dtype
    real = np.finfo(dtype).dtype
    A_work, matrix_shift = iteration_matrix(A, dtype)
    matvec = _block_action(A_work, n, dtype, inverse=False)
    psolve = _block_action(M, n, dtype)
    R, beta, exponents = _residuals(A, B, X)
    start = [(max(t.norm, np.ldexp(v, e - t.exponent)), t.exponent)
             for t, v, e in zip(limits, beta, exponents)]
    noise = [Tolerance(0., _NOISE * np.finfo(dtype).eps * v, e) for v, e in start]
    beta_all, exp_all = beta.copy(), exponents.copy()
    best, best_exp, best_X = beta.copy(), exponents.copy(), X.copy(order="F")
    info = np.zeros(k, dtype=np.int64)
    active = np.arange(k)
    used = 0
    dims = min(min(restart, max(maxiter, 1)) * k, n)
    V = np.empty((n, min(dims + k, n)), dtype=dtype, order="F")
    Z = np.empty((n, dims), dtype=dtype, order="F")
    while True:
        threshold = np.array([limits[j].threshold(e) for j, e in zip(active, exponents)])
        left = ~(beta <= threshold)
        info[active] = np.where(left, max(1, used), 0)
        active, R, beta = active[left], R[:, left], beta[left]
        exponents, threshold = exponents[left], threshold[left]
        if not active.size or used >= maxiter:
            # Residuals can grow for a while; return the best solution of a column that failed.
            X[:, active] = best_X[:, active]
            return X, info
        floor = np.array([noise[j](e) for j, e in zip(active, exponents)])

        def report(estimate):
            beta_all[active] = estimate
            callback(beta_all, exp_all)

        def accepts(i, correction):
            j = active[i]
            trial = add_scaled(X[:, j], correction * real.type(beta[i]), exponents[i] - matrix_shift)
            if not np.isfinite(trial).all():
                return False
            try:
                r, e = true_residual(A, B[:, j], trial)
            except ValueError:  # A trial product can overflow.
                return False
            return np.linalg.norm(r) <= limits[j].threshold(e)

        step, count = _cycle(
            matvec, psolve, np.asfortranarray(R / beta, dtype=dtype), beta, threshold, floor,
            V, Z, maxiter - used, deflation, None if callback is None else report, accepts)
        used += count
        step *= beta.astype(real)
        for i, j in enumerate(active):
            X[:, j] = add_scaled(X[:, j], step[:, i], exponents[i] - matrix_shift)
        R, beta, exponents = _residuals(A, B[:, active], X[:, active])
        better = np.ldexp(beta, exponents - best_exp[active]) < best[active]
        kept = active[better]
        best[kept], best_exp[kept], best_X[:, kept] = beta[better], exponents[better], X[:, kept]
        beta_all[active], exp_all[active] = beta, exponents
        if callback is not None:
            callback(beta_all, exp_all)


def _routines(dtype):
    """Pointers to SciPy's BLAS and LAPACK routines, or None if they do not use C int."""
    from scipy.linalg import cython_blas, cython_lapack

    prefix = {"f": "s", "d": "d", "F": "c", "D": "z"}[np.dtype(dtype).char]
    unitary = "ungqr" if prefix in "cz" else "orgqr"
    capsules = []
    for module, name, integers in ((cython_blas, "gemm", 6), (cython_lapack, "potrf", 3),
                                   (cython_lapack, "trtri", 3), (cython_lapack, "geqrf", 5),
                                   (cython_lapack, unitary, 6), (cython_lapack, "gesvd", 7)):
        capsule = getattr(module, "__pyx_capi__", {}).get(prefix + name)
        signature = str(capsule).replace("(int *", "( int *")
        if signature.count(" int *") != integers:
            return None
        capsules.append(capsule)
    return tuple(capsules)


def _solve_compiled(routines, A, M, B, X, limits, maxiter, restart, deflation, callback, *,
                    runtime=None):
    n, k = B.shape
    dtype = X.dtype
    matvec, verify, matrix_shift = native_matrix(A, n, dtype, runtime is not None)
    fraction = DEFLATION[deflation]
    x, info = _backend._core.block_fgmres(
        routines, matvec, native(M, n, dtype), verify, B, X,
        np.array([(*t.threshold, t.norm, t.exponent) for t in limits], dtype=np.float64).ravel(),
        maxiter, restart, fraction if deflation == "restart" else 0.,
        fraction if deflation == "step" else 0., float(_NOISE * np.finfo(dtype).eps),
        callback, matrix_shift, runtime)
    return x.reshape(k, n).T, info
