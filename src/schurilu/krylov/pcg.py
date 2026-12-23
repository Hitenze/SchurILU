from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import norm

from ._common import (
    Operator,
    Preconditioner,
    add_scaled,
    block_rhs,
    iteration_limit,
    iteration_matrix,
    operators,
    scale_power2,
    solve,
    true_residual,
    vector_exponent,
    working_dtype,
)


def pcg(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: npt.ArrayLike = 1e-6,
    maxiter: int = 1000,
    atol: Optional[npt.ArrayLike] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], Any]:
    """Solve a positive definite Hermitian system with preconditioned CG. Return (x, info).

    For b of shape (n, k), solve for every column. Then info is an array and tol, atol take
    one number or k numbers.
    """
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    right = block_rhs(b)
    dtype = working_dtype(A, right, M)
    return solve(_pcg, A, M, right, x0, dtype, tol, atol, maxiter, 0, callback, backend)


def _pcg(A, M, state, maxiter, restart, reports):
    right, x, tolerance, _ = state
    A_work, matrix_shift = iteration_matrix(A, x.dtype)
    matvec, psolve = operators(A_work, M, len(right), x.dtype)
    r, exponent = true_residual(A, right, x)
    threshold = tolerance(exponent)
    rnorm = norm(r)
    stop = rnorm <= threshold or maxiter == 0
    yield 0, rnorm, exponent, stop
    if stop:
        return x, 0 if rnorm <= threshold else 1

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
            rnorm = np.nan
            if reports:
                verified, exponent = true_residual(A, right, x)
                rnorm = norm(verified)
            yield k, rnorm, exponent, True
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
        stop = rnorm <= threshold or k == maxiter
        yield k, rnorm, exponent, stop
        if stop:
            return x, 0 if rnorm <= threshold else maxiter
