from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import get_lapack_funcs, lstsq, norm, solve_triangular

from schurilu import backend as _backend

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
    scale_power2,
    true_residual,
)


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
    lartg = get_lapack_funcs("lartg", (x,))
    used = 0
    r, exponent = true_residual(A, b, x)
    threshold = tolerance(exponent)
    beta = norm(r)
    if beta <= threshold:
        return x, 0

    while used < maxiter:
        m = min(restart, maxiter - used, len(b))
        V = np.empty((m + 1, len(b)), dtype=dtype)
        Z = np.empty((m, len(b)), dtype=dtype)
        R = np.zeros((m + 1, m), dtype=dtype)
        cs = np.empty(m, dtype=dtype)
        sn = np.empty(m, dtype=dtype)
        g = np.zeros(m + 1, dtype=dtype)
        g[0] = 1
        V[0] = r / beta

        for j in range(m):
            Z[j] = psolve(V[j])
            w = matvec(Z[j]).copy()
            tmp = np.empty_like(w)
            col_norm = norm(w)
            for i in range(j + 1):
                R[i, j] = np.vdot(V[i], w)
                np.multiply(V[i], R[i, j], out=tmp)
                w -= tmp
            subdiag = norm(w)
            breakdown = subdiag <= eps * col_norm
            if not breakdown:
                V[j + 1] = w / subdiag

            for i in range(j):
                a, d = R[i:i + 2, j]
                R[i, j] = cs[i] * a + sn[i] * d
                R[i + 1, j] = -sn[i].conj() * a + cs[i] * d

            cs[j], sn[j], R[j, j] = lartg(R[j, j], subdiag)
            g[j + 1] = -sn[j].conj() * g[j]
            g[j] *= cs[j]
            used += 1
            estimate = abs(g[j + 1]) * beta
            k = j + 1
            if breakdown or estimate <= threshold or k == m:
                if breakdown:
                    y = lstsq(R[:k, :k], g[:k], cond=k * eps)[0]
                elif np.iscomplexobj(R):
                    powers = np.frexp(np.abs(R.diagonal()[:k]))[1]
                    scaled = scale_power2(R[:k, :k], -powers)
                    y = scale_power2(solve_triangular(scaled, g[:k]), -powers)
                else:
                    y = solve_triangular(R[:k, :k], g[:k])
                x = add_scaled(x, (Z[:k].T @ y) * beta, exponent - matrix_shift)
                r, exponent = true_residual(A, b, x)
                threshold = tolerance(exponent)
                beta = norm(r)
                if callback is not None:
                    callback(np.ldexp(beta, exponent))
                if beta <= threshold:
                    return x, 0
                break

            if callback is not None:
                callback(np.ldexp(estimate, exponent))

    return x, max(1, used)
