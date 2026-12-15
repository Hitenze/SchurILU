from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import norm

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
    vector_exponent,
    working_dtype,
)


def pcg(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: float = 1e-6,
    maxiter: int = 1000,
    atol: Optional[float] = None,
    callback: Optional[Callable[[float], None]] = None,
    *,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], int]:
    """Solve a positive definite Hermitian system with preconditioned CG. Return (x, info)."""
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    right = rhs(b)
    dtype = working_dtype(A, right, M)
    A, right, x, tolerance, callback, runtime = initial_state(A, right, x0, dtype, tol, atol, callback)
    if _backend._use_compiled(x.dtype, backend):
        return iterate(A, M, right, x, tolerance, maxiter, 0, callback, runtime)
    A_work, matrix_shift = iteration_matrix(A, x.dtype)
    matvec, psolve = operators(A_work, M, len(right), x.dtype)
    r, exponent = true_residual(A, right, x)
    threshold = tolerance(exponent)
    if norm(r) <= threshold:
        return x, 0
    if maxiter == 0:
        return x, 1

    r = r.astype(x.dtype)
    p = None
    rho_prev = None
    for k in range(1, maxiter + 1):
        z = psolve(r)
        if p is None:
            shift = vector_exponent(z)
            if abs(shift) <= np.finfo(x.dtype).maxexp // 4:
                shift = 0
        if shift:
            z = scale_power2(z, -shift)
        rho = np.vdot(r, z)
        p = z.copy() if p is None else z + (rho / rho_prev) * p
        Ap = matvec(p)
        curvature = np.vdot(p, Ap)
        if not (np.isfinite(curvature) and np.isfinite(rho) and curvature.real > 0 and rho.real > 0):
            if callback is not None:
                verified, verified_exp = true_residual(A, right, x)
                callback(np.ldexp(norm(verified), verified_exp))
            return x, -k
        alpha = rho / curvature
        x = add_scaled(x, alpha * p, exponent - matrix_shift)
        r = r - alpha * Ap
        rnorm = norm(r)
        rho_prev = rho
        if rnorm <= threshold or k == maxiter:
            residual, exponent = true_residual(A, right, x)
            threshold = tolerance(exponent)
            rnorm = norm(residual)
            r = residual.astype(x.dtype)
            p = None
        if callback is not None:
            callback(np.ldexp(rnorm, exponent))
        if rnorm <= threshold:
            return x, 0

    return x, maxiter
