from __future__ import annotations

from typing import Any, Callable, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.sparse import issparse

from schurilu import backend as _backend
from schurilu._operators import checked, native, scale_power2

from ._common import Operator, Preconditioner, iteration_limit, working_dtype

_DTYPES = (np.float32, np.float64, np.complex64, np.complex128)


class _Breakdown(ArithmeticError):
    pass


def block_pcg(
    A: Operator,
    B: npt.ArrayLike,
    X0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: Union[float, npt.ArrayLike] = 1e-6,
    maxiter: int = 1000,
    atol: Optional[Union[float, npt.ArrayLike]] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    block_size: int = 8,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], Any]:
    """Solve A X = B with preconditioned block CG. Return (X, info).

    A and the inverse action M must both be Hermitian positive definite, and M must
    not change between calls. Suitable preconditioners are ``fsai0``, and ``ilu0`` or
    ``iluk`` of a Hermitian matrix with positive pivots. ILUT, ILUTP, ARMS, GeMSLR and
    SuperLU are not Hermitian in general. If M is found not to be Hermitian, extra
    orthogonalization is used, which often converges but without a guarantee.

    The columns of a block share one Krylov space. This saves iterations when single
    vector CG converges slowly and costs more work per iteration, so easy problems
    run faster one column at a time. Dependent, repeated and zero columns are allowed.

    Parameters
    ----------
    B : array of shape (n, k) or (n,)
        Right-hand sides. X has the same shape.
    X0 : array of the same shape, optional
        Initial guess.
    tol, atol : float or array of length k
        Column j converges when ||b_j - A x_j|| <= max(atol_j, tol_j * ||b_j||).
    maxiter : int
        Limit on block iterations for each group of columns.
    callback : callable, optional
        Called after each block iteration with the k residual norms. Groups that have
        not started report their initial norms.
    block_size : int
        Columns are solved in equal groups of at most this many. 16 can pay off for hard
        problems with an expensive A or M; it needs more memory.

    Returns
    -------
    X : ndarray
    info : ndarray of k integers, or int for a one-dimensional B
        0 for a column whose recomputed residual meets its tolerance, a positive
        iteration count without convergence, -i for breakdown at iteration i.
        Breakdown means that A or M is not positive definite in working precision.
    """
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    block_size = iteration_limit(block_size, "block_size", 1)
    right = np.asarray(B)
    single = right.ndim == 1
    right = _block(right, None, "B")
    n, k = right.shape
    dtype = working_dtype(A, right, M)
    if X0 is not None:
        start = np.asarray(X0)
        if start.shape != np.shape(B):
            raise ValueError(f"X0 must have shape {np.shape(B)}, got {start.shape}")
        start = _block(start, n, "X0")
        dtype = np.result_type(dtype, start.dtype)
    if dtype not in _DTYPES:
        raise TypeError(f"block_pcg does not support dtype {dtype}")
    relative = _tolerances(tol, k, "tol")
    absolute = _tolerances(0. if atol is None else atol, k, "atol")
    compiled = _backend._use_compiled(dtype, backend)
    if getattr(A, "shape", (n, n)) != (n, n):
        raise ValueError(f"A must have shape ({n}, {n})")
    if getattr(M, "shape", (n, n)) != (n, n) or getattr(M, "n", n) != n:
        raise ValueError(f"M must have shape ({n}, {n})")

    wide = np.result_type(dtype, np.float64)
    A, a_exp = _scaled_operator(A, dtype)
    b_exp = _exponents(right)
    rhs = scale_power2(right.astype(wide), -b_exp)
    if X0 is None:
        X = np.zeros((n, k), dtype=dtype)
    else:
        b_exp = np.where(rhs.any(axis=0), b_exp, _exponents(start) + a_exp)
        X = scale_power2(start.astype(wide), a_exp - b_exp).astype(dtype)
    with np.errstate(over="ignore", under="ignore"):
        limits = np.maximum(np.ldexp(absolute, -b_exp), relative * _norms(rhs))
    rhs = rhs.astype(dtype)

    residual = _residual(A, n, dtype)
    norms = _norms(rhs if X0 is None else residual(rhs, X))
    info = np.where(norms <= limits, 0, max(1, maxiter)).astype(np.int64)
    active = np.flatnonzero(info)
    if maxiter and active.size:
        if compiled:
            solve = _compiled_solver(A, M, n, dtype)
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
                callback(float(scaled[0]) if single else scaled)

            X[:, group], info[group] = solve(rhs[:, group], X[:, group], limits[group], maxiter,
                                             report if callback else None)

    result = _unscale(X, b_exp - a_exp, info, maxiter, limits, lambda V, j: residual(rhs[:, j], V))
    return (result[:, 0], int(info[0])) if single else (result, info)


def _block(V, n, name):
    if V.ndim not in (1, 2) or (n is not None and len(V) != n):
        raise ValueError(f"{name} must have shape (n,) or (n, k), got {V.shape}")
    if V.dtype.kind not in "biufc":
        raise TypeError(f"{name} must be numeric")
    if not np.isfinite(V).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return V[:, None] if V.ndim == 1 else V


def _tolerances(value, k, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape not in ((), (k,)):
        raise ValueError(f"{name} must be a scalar or have length {k}")
    if not np.isfinite(value).all() or (value < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    return np.broadcast_to(value, (k,))


def _exponents(V):
    peak = np.max(np.abs(V.real), axis=0, initial=0)
    if np.iscomplexobj(V):
        peak = np.maximum(peak, np.max(np.abs(V.imag), axis=0, initial=0))
    return np.frexp(np.asarray(peak, dtype=np.result_type(peak, np.float32)))[1]


def _norms(V):
    total = np.einsum("ij,ij->j", V.real, V.real, dtype=np.float64)
    if np.iscomplexobj(V):
        total += np.einsum("ij,ij->j", V.imag, V.imag, dtype=np.float64)
    return np.sqrt(total)


def _scaled_operator(A, dtype):
    """Return A as CSR, dense or unchanged, times 2**-shift if its entries are extreme."""
    if issparse(A):
        A = A.tocsr()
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
    scaled = scale_power2(values.astype(np.result_type(values, np.float64)), -shift)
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
        op = op.astype(dtype)

        def matmat(V):
            Y = np.asarray(op @ V, dtype=dtype)
            if not np.isfinite(Y).all():
                raise ValueError(f"{name} returned NaN or Inf")
            return Y

        return matmat
    apply = checked(op, n, dtype, inverse)

    def columns(V):
        Y = np.empty_like(V)
        for j in range(V.shape[1]):
            Y[:, j] = apply(np.ascontiguousarray(V[:, j]))
        return Y

    return columns


def _residual(A, n, dtype):
    """Residual in at least double precision when A is an explicit matrix."""
    explicit = issparse(A) or isinstance(A, np.ndarray)
    wide = np.result_type(dtype, np.float64)
    apply = _block_action(A, n, wide if explicit else dtype, False)

    def residual(B, X):
        return B.astype(wide) - apply(X.astype(wide) if explicit else X)

    return residual


def _unscale(X, exponent, info, maxiter, limits, residual):
    """Undo the column scaling. Check columns again where the result was rounded."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = scale_power2(X, exponent).astype(X.dtype)
        back = scale_power2(result, -exponent)
    for j in np.flatnonzero((back != X).any(axis=0) & (info == 0)):
        if np.isfinite(back[:, j]).all():
            if _norms(residual(back[:, [j]].astype(X.dtype), [j]))[0] <= limits[j]:
                continue
        info[j] = max(1, maxiter)
    return result


def _compiled_solver(A, M, n, dtype):
    wide = np.result_type(dtype, np.float64)
    explicit = issparse(A) or isinstance(A, np.ndarray)
    verify = native(A, n, wide, inverse=False) if explicit and dtype != wide else None
    matvec, precond = native(A, n, dtype, inverse=False), native(M, n, dtype)

    def solve(B, X, limits, maxiter, report):
        x, info = _backend._core.block_pcg(
            matvec, precond, verify, np.ascontiguousarray(B).ravel(),
            np.ascontiguousarray(X).ravel(), np.ascontiguousarray(limits), maxiter, report)
        return x.reshape(X.shape), info

    return solve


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


def _basis(T, scale, psolve):
    """Factor T = Q C with Q^H Z = I and Z = M^-1 Q, without columns that are roundoff.

    Pivoted Cholesky QR in the M^-1 inner product. Columns left over by one pass are
    orthogonalized again and enter the next pass with a new M^-1 product.
    """
    dtype = T.dtype
    eps = np.finfo(dtype).eps
    norms = _norms(T)
    noise = 100 * eps * np.maximum(scale, norms)
    rest = np.flatnonzero(norms > noise)
    Q = np.empty((len(T), 0), dtype=dtype)
    Z = Q
    C = np.empty((0, T.shape[1]), dtype=np.result_type(dtype, np.float64))
    V = T[:, rest]
    while rest.size:
        Y = psolve(V)
        G = _gram(V, Y)
        d = G.diagonal().real
        if not np.isfinite(d).all() or (d <= 0).any():
            if len(C) and np.isfinite(d).all():
                keep = d > 0
                rest, V, Y, G, d = rest[keep], V[:, keep], Y[:, keep], G[keep][:, keep], d[keep]
                if not rest.size:
                    break
            else:
                raise _Breakdown
        size = np.sqrt(d)
        R, p, rank = _cholesky(G / size / size[:, None], np.sqrt(eps))
        lead, trail = p[:rank], p[rank:]
        inverse = solve_triangular(R[:, :rank], np.eye(rank), check_finite=False) / size[lead, None]
        q = V[:, lead] @ inverse.astype(dtype)
        z = Y[:, lead] @ inverse.astype(dtype)
        row = np.zeros((rank, C.shape[1]), dtype=C.dtype)
        row[:, rest[p]] = R * size[p]
        Q, Z, C = np.hstack([Q, q]), np.hstack([Z, z]), np.vstack([C, row])
        rest = rest[trail]
        if not rest.size:
            break
        V = V[:, trail] - q @ row[:, rest].astype(dtype)
        for _ in range(2):
            c = _product(Z, V)
            V = V - Q @ c.astype(dtype)
            C[:, rest] += c
        keep = _norms(V) > noise[rest]
        rest, V = rest[keep], V[:, keep]
    return Q, Z, C


def _solve(matmat, psolve, residual, B, X, limits, maxiter, report):
    """Dubrulle's block CG (DR-BCG) for one group of columns.

    R = Q sigma with Q^H M^-1 Q = I replaces the residual block. Each iteration applies
    A and M^-1 once. Columns that fail the final residual check start again. If a block
    breaks down, its halves start over from the last checked solution, so that a column
    with a component where A or M is not positive definite does not spoil the others.

    S^H Q = I and the short recurrence of S need a Hermitian M. If M is not Hermitian,
    both are replaced by explicit projections as in flexible CG.
    """
    n, k = B.shape
    dtype = X.dtype
    wide = np.result_type(dtype, np.float64)
    info = np.zeros(k, dtype=np.int64)
    norms = _norms(residual(B, X))
    stack = [(np.flatnonzero(norms > limits), 0)]
    psolve = _normalized(psolve, np.finfo(dtype).maxexp // 4)
    flexible = False
    while stack:
        columns, checked_step = stack.pop()
        step = checked_step
        if not columns.size:
            continue
        R = residual(B[:, columns], X[:, columns])
        exponent = _exponents(R)
        R = scale_power2(R, -exponent)
        bound = np.ldexp(limits[columns], -exponent)
        D = np.zeros((n, columns.size), dtype=dtype)
        broken = False
        try:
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
                if (estimate <= bound).all() or step == maxiter:
                    break
                norms[columns] = np.ldexp(estimate, exponent)
                if report is not None:
                    report(norms)
                Q, Z, zeta = _basis(T, scale, psolve)
                if not Q.shape[1]:
                    break
                follow = -xi @ _product(W, Z) if flexible else zeta.conj().T
                S = Z + S @ follow.astype(dtype)
                sigma = zeta @ sigma
        except _Breakdown:
            broken = True
            if columns.size > 1:
                half = (columns.size + 1) // 2
                stack += [(columns[half:], checked_step), (columns[:half], checked_step)]
                continue
        X[:, columns] += scale_power2(D, exponent).astype(dtype)
        norms[columns] = _norms(residual(B[:, columns], X[:, columns]))
        if report is not None:
            report(norms)
        failed = columns[norms[columns] > limits[columns]]
        if broken:
            info[failed] = -(step + 1)
        elif step == maxiter:
            info[failed] = maxiter
        else:
            stack.append((failed, step))
    return X, info
