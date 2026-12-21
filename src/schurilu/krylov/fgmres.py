from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
import numpy.typing as npt

from schurilu import backend as _backend
from schurilu._arith import (
    _div,
    _div_real,
    _dot,
    _length,
    _mul,
    _projection_dot,
    _projection_length,
    _scale,
)

from ._common import (
    Operator,
    Preconditioner,
    add_scaled,
    initial_state,
    iterate,
    iteration_limit,
    iteration_matrix,
    operators,
    rhs,
    true_residual,
)


def _rotation(a, b):
    """Givens rotation zeroing the real b below a: return (c, s, r)."""
    mag = abs(a)
    h = np.hypot(mag, b)
    phase = a.dtype.type(1) if mag == 0 else _div_real(a, mag)
    c = mag.dtype.type(1) if h == 0 else mag / h
    s = a.dtype.type(0) if h == 0 else _scale(phase, b / h)
    return c, s, _scale(phase, h)


def _rotate(c, s, x, y):
    return _scale(x, c) + _mul(s, y), _scale(y, c) - _mul(s.conj(), x)


def _back_substitute(R, rhs, count):
    for j in range(count - 1, -1, -1):
        rhs[j] = _div(rhs[j], R[j, j])
        rhs[:j] += _mul(-rhs[j], R[:j, j])
    return rhs


def _coefficients(R, g, k, breakdown, eps):
    """Least-squares coefficients of the Arnoldi cycle, as the compiled backend computes them.

    After a breakdown whose last pivot is below k * eps times the largest one, return the
    minimum-norm solution with that pivot treated as zero (a rank-one correction of the
    leading block's solution); otherwise back-substitute.
    """
    y = g[:k].copy()
    if breakdown:
        largest = np.max(np.abs(R.diagonal()[:k]))
        if abs(R[k - 1, k - 1]) <= k * eps * largest:
            u = R[:k - 1, k - 1].copy()
            _back_substitute(R, u, k - 1)
            _back_substitute(R, y, k - 1)
            t = _div(_dot(u, y[:k - 1]), 1 + _dot(u, u))
            y[:k - 1] += _mul(-t, u)
            y[k - 1] = t
            return y
    return _back_substitute(R, y, k)


def fgmres(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: float = 1e-6,
    maxiter: int = 1000,
    restart: int = 20,
    atol: Optional[float] = None,
    callback: Optional[Callable[[float], None]] = None,
    *,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], int]:
    """Solve Ax = b by restarted flexible GMRES. Return (x, info)."""
    return _fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback,
                   complex_work=False, backend=backend)


def _fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback, *, complex_work, backend):
    restart = iteration_limit(restart, "restart", 1)
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    b = rhs(b)
    complex_basis = complex_work or any(np.iscomplexobj(v) for v in (A, M, x0))
    dtype = np.result_type(b.dtype, np.complex128 if complex_basis else np.float32)
    A, b, x, tolerance, callback, runtime = initial_state(A, b, x0, dtype, tol, atol, callback)
    if _backend._use_compiled(x.dtype, backend):
        return iterate(A, M, b, x, tolerance, maxiter, restart, callback, runtime)
    dtype = x.dtype
    A_work, matrix_shift = iteration_matrix(A, dtype)
    matvec, psolve = operators(A_work, M, len(b), dtype)
    eps = np.finfo(dtype).eps
    real = np.finfo(dtype).dtype.type
    used = 0
    r, exponent = true_residual(A, b, x)
    threshold = tolerance(exponent)
    beta = _length(r)
    if beta <= threshold:
        return x, 0

    while used < maxiter:
        m = min(restart, maxiter - used, len(b))
        V = np.empty((m + 1, len(b)), dtype=dtype)
        Z = np.empty((m, len(b)), dtype=dtype)
        R = np.zeros((m + 1, m), dtype=dtype)
        cs = np.empty(m, dtype=real)
        sn = np.empty(m, dtype=dtype)
        g = np.zeros(m + 1, dtype=dtype)
        g[0] = 1
        V[0] = _div_real(r.astype(dtype, copy=False), real(beta))

        for j in range(m):
            Z[j] = psolve(V[j])
            w = matvec(Z[j]).copy()
            col_norm = _projection_length(w)
            for i in range(j + 1):
                R[i, j] = _projection_dot(V[i], w)
                w += _mul(-R[i, j], V[i])
            subdiag = real(_projection_length(w))
            breakdown = subdiag <= eps * col_norm
            if not breakdown:
                V[j + 1] = _div_real(w, subdiag)

            for i in range(j):
                R[i, j], R[i + 1, j] = _rotate(cs[i], sn[i], R[i, j], R[i + 1, j])

            cs[j], sn[j], R[j, j] = _rotation(R[j, j], subdiag)
            g[j], g[j + 1] = _rotate(cs[j], sn[j], g[j], g[j + 1])
            used += 1
            estimate = abs(g[j + 1]) * beta
            k = j + 1
            if breakdown or estimate <= threshold or k == m:
                y = _coefficients(R, g, k, breakdown, eps)
                dx = np.zeros(len(b), dtype=dtype)
                for i in range(k):
                    dx += _mul(y[i], Z[i])
                x = add_scaled(x, _scale(dx, real(beta)), exponent - matrix_shift)
                r, exponent = true_residual(A, b, x)
                threshold = tolerance(exponent)
                beta = _length(r)
                if callback is not None:
                    callback(np.ldexp(beta, exponent))
                if beta <= threshold:
                    return x, 0
                break

            if callback is not None:
                callback(np.ldexp(estimate, exponent))

    return x, max(1, used)
