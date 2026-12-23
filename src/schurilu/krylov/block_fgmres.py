from __future__ import annotations

from math import frexp
from typing import Any, Callable, NamedTuple, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.linalg import get_blas_funcs, qr, solve_triangular, svd
from scipy.sparse import issparse

from schurilu import backend as _backend
from schurilu._operators import action, native, scale_power2, vector

from ._common import (
    Operator,
    Preconditioner,
    Tolerance,
    add_scaled,
    iteration_limit,
    iteration_matrix,
    lift_matrix,
    true_residual,
)

# Fraction of each column's threshold that a deflated direction may still hold.
_DEFLATION = {"rank": 0., "restart": .5, "step": 1.}
_NOISE = 16


def block_fgmres(
    A: Operator,
    B: npt.ArrayLike,
    X0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: Union[float, npt.ArrayLike] = 1e-6,
    maxiter: int = 1000,
    restart: int = 20,
    atol: Union[None, float, npt.ArrayLike] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    block_size: int = 8,
    deflation: str = "step",
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], Any]:
    """Solve AX = B by restarted block flexible GMRES. Return (X, info).

    The columns of B share one Krylov space, in equal groups of at most ``block_size``. This
    saves products with A and M, most of all when single-vector FGMRES converges slowly.
    Dependent, repeated and zero columns are allowed, and M may change between steps.

    Parameters
    ----------
    B : array of shape (n, k) or (n,)
        Right-hand sides. X has the same shape.
    X0 : array of the same shape, optional
        Initial guess.
    tol, atol : float or array of length k
        Column j converges when ||b_j - A x_j|| <= max(atol_j, tol_j * ||b_j||).
    maxiter, restart : int
        Limits on the block steps of a group and of a cycle. A cycle stores up to
        2 * restart * block_size vectors; blocks narrowed by deflation run longer in them.
    callback : callable, optional
        Called after each block step with the k residual norms or estimates, or with a float
        for a one-dimensional B.
    deflation : {"step", "restart", "rank"}
        "step" applies A and M only to the directions whose residual exceeds the tolerance.
        The others are set aside and return when they matter. "restart" makes that choice
        once per cycle. "rank" leaves out only numerically dependent directions.

    Returns
    -------
    X : ndarray
        Solutions; the best iterate of a column that did not converge.
    info : ndarray of k integers, or int for a one-dimensional B
        0 for a column whose recomputed residual meets its tolerance, otherwise the number of
        block steps used.
    """
    return _solve(A, B, X0, M, tol, maxiter, restart, atol, callback, block_size, deflation,
                  backend)


def _solve(A, B, X0, M, tol, maxiter, restart, atol, callback, block_size, deflation, backend):
    restart = iteration_limit(restart, "restart", 1)
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    block_size = iteration_limit(block_size, "block_size", 1)
    if deflation not in _DEFLATION:
        raise ValueError(f"deflation must be one of {tuple(_DEFLATION)}, got {deflation!r}")
    B = np.asarray(B)
    if B.ndim == 1:
        single = None if callback is None else lambda norms: callback(float(norms[0]))
        X, info = _solve(A, B[:, None], X0 if X0 is None else np.reshape(X0, (-1, 1)), M, tol,
                         maxiter, restart, atol, single, block_size, deflation, backend)
        return X[:, 0], int(info[0])
    B = _columns(B, "B")
    n, k = B.shape
    complex_basis = any(np.iscomplexobj(v) for v in (A, M, X0))
    dtype = np.result_type(B.dtype, np.complex128 if complex_basis else np.float32)
    if X0 is None:
        X = np.zeros((n, k), dtype=dtype, order="F")
    else:
        X0 = _columns(X0, "X0")
        if X0.shape != B.shape:
            raise ValueError(f"X0 must have shape {B.shape}, got {X0.shape}")
        X = np.array(X0, dtype=np.result_type(X0.dtype, dtype), order="F")
    relative = _tolerances(tol, "tol", k)
    absolute = _tolerances(0. if atol is None else atol, "atol", k)
    for op, name in ((A, "A"), (M, "M")):
        if op is not None and (getattr(op, "shape", (n, n)) != (n, n)
                               or getattr(op, "n", n) != n):
            raise ValueError(f"{name} must have shape ({n}, {n})")
    if issparse(A) and A.format in ("lil", "dok"):
        A = A.tocsr()

    norms = np.full(k, np.nan)
    info = np.zeros(k, dtype=np.int64)
    groups: dict = {}
    for j in range(k):
        scaled, shift, limits = _lift(A, B[:, j], X[:, j], relative[j], absolute[j])
        norms[j] = np.ldexp(limits.norm, limits.exponent + shift)
        groups.setdefault(shift, (scaled, []))[1].append((j, limits))
    compiled = _backend._use_compiled(X.dtype, backend) and n < 2**31
    routines = _routines(X.dtype) if compiled else None
    for shift, (matrix, columns) in groups.items():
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
                                        else _solve_compiled(routines, *args))
    return X, info


class _Limits(NamedTuple):
    """Convergence threshold and rounding level of a column, with ||b|| = norm * 2**exponent."""
    threshold: Tolerance
    norm: float
    exponent: int


def _columns(v, name):
    v = np.asarray(v)
    if v.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array with one right-hand side per column, "
                         f"got shape {v.shape}")
    if v.dtype.kind not in "biufc":
        raise TypeError(f"{name} must be numeric")
    if not np.isfinite(v).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return v


def _tolerances(value, name, k):
    value = np.asarray(value, dtype=np.float64)
    if value.shape not in ((), (k,)):
        raise ValueError(f"{name} must be a scalar or have one entry per column")
    if not (np.isfinite(value).all() and (value >= 0).all()):
        raise ValueError(f"{name} must be finite and nonnegative")
    return np.broadcast_to(value, k)


def _lift(A, b, x, tol, atol):
    """Scale a tiny system as the single-vector solvers do. Return (A, shift, limits)."""
    norm, exponent = _scaled_norms(b[:, None].astype(np.result_type(x.dtype, np.float64)))[1:]
    norm, exponent = float(norm[0]), int(exponent[0])
    tiny = norm == 0 or exponent <= np.finfo(x.dtype).minexp
    A, shift = lift_matrix(A, x.dtype, exponent, tiny_rhs=tiny, x=x)
    fraction, tol_exp = frexp(tol)
    with np.errstate(over="ignore"):
        absolute = np.ldexp(atol, -shift)
    threshold = Tolerance(absolute, fraction * norm, tol_exp + exponent - shift)
    return A, shift, _Limits(threshold, norm, exponent - shift)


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
                        "pass B with a complex dtype")
    if not np.isfinite(y).all():
        raise ValueError(f"{what} returned NaN or Inf")
    return np.asfortranarray(y, dtype=dtype)


def _vector_action(op, n, dtype, inverse):
    what = "preconditioner" if inverse else "operator"
    apply = action(op, inverse)

    def call(x):
        return _checked(vector(apply(x), n, f"{what} output"), dtype, what)

    return call


def _block_action(op, n, dtype, inverse=True):
    """Apply an operator to the columns of an (n, k) array."""
    if op is None:
        return np.copy
    if not inverse and (isinstance(op, np.ndarray) or issparse(op)):
        return lambda X: _checked(op @ X, dtype, "operator")
    column = _vector_action(op, n, dtype, inverse)
    return lambda X: np.asfortranarray(
        np.column_stack([column(np.ascontiguousarray(x)) for x in X.T]))


def _residuals(A, B, X):
    """Scaled true residuals of the columns, their norms and exponents."""
    wide = np.result_type(X.dtype, np.float64)
    matrix = isinstance(A, np.ndarray) or issparse(A)
    V = X.astype(wide, copy=False) if matrix else X
    with np.errstate(over="ignore", invalid="ignore"):
        R = B.astype(wide) - (A @ V if matrix else _block_action(A, len(B), wide, False)(V))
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


def _weights(beta, threshold, dtype):
    """beta / threshold, bounded so that it can scale a small matrix."""
    limit = np.finfo(dtype).eps ** -2.
    with np.errstate(divide="ignore", over="ignore"):
        return np.minimum(beta / threshold, limit)


def _cycle(matvec, psolve, R, beta, threshold, noise, V, Z, limit, deflation, report):
    """Extend one Krylov space from the unit residual columns R. Return (correction, steps).

    The cycle ends after ``limit`` block steps or when Z is full, so narrower blocks run longer.
    """
    n, p = R.shape
    size_max = Z.shape[1]
    dtype = R.dtype
    fraction = _DEFLATION[deflation]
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
    Y = _least_squares(T[:s, :s], G[:s]) / scale[:s, None]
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

        step, count = _cycle(
            matvec, psolve, np.asfortranarray(R / beta, dtype=dtype), beta, threshold, floor,
            V, Z, maxiter - used, deflation, None if callback is None else report)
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


def _solve_compiled(routines, A, M, B, X, limits, maxiter, restart, deflation, callback):
    n, k = B.shape
    dtype = X.dtype
    wide = np.result_type(dtype, np.float64)
    A_work, matrix_shift = iteration_matrix(A, dtype)

    def descriptor(op, dtype, inverse=False):
        result = native(op, n, dtype, inverse)
        return (("callback", _vector_action(op, n, dtype, inverse)) if result[0] == "callback"
                else result)

    verify = None
    if dtype != wide or matrix_shift:
        verify = descriptor(A, wide)
        if verify[0] == "callback":
            apply = verify[1]
            verify = ("callback", lambda v: apply(v.astype(dtype)))
    fraction = _DEFLATION[deflation]
    x, info = _backend._core.block_fgmres(
        routines, descriptor(A_work, dtype), descriptor(M, dtype, True), verify, B, X,
        np.array([(*t.threshold, t.norm, t.exponent) for t in limits], dtype=np.float64).ravel(),
        maxiter, restart, fraction if deflation == "restart" else 0.,
        fraction if deflation == "step" else 0., float(_NOISE * np.finfo(dtype).eps),
        callback, matrix_shift)
    return x.reshape(k, n).T, info
