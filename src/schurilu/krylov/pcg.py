"""
Preconditioned Conjugate Gradient solver.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.linalg import norm
from scipy.sparse import spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend

from ._common import (
    Preconditioner,
    initial_state,
    iterate,
    iteration_limit,
    operators,
    rhs,
    scale_power2,
    true_residual,
    vector_exponent,
)


def pcg(
    A: Union[spmatrix, LinearOperator, Callable[[npt.NDArray[Any]], npt.NDArray[Any]]],
    b: npt.NDArray[Any],
    x0: Optional[npt.NDArray[Any]] = None,
    M: Optional[Preconditioner] = None,
    tol: float = 1e-6,
    maxiter: int = 1000,
    atol: Optional[float] = None,
    callback: Optional[Callable[[float], None]] = None,
    *,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], int]:
    """
    Preconditioned Conjugate Gradient for solving Ax = b.

    The matrix A must be symmetric positive definite (SPD).
    The preconditioner M must apply a fixed SPD approximation of A^{-1}.

    Parameters
    ----------
    A : sparse matrix or LinearOperator
        The system matrix (must be SPD).
    b : ndarray
        Right-hand side vector.
    x0 : ndarray, optional
        Initial guess. Default is zero vector.
    M : LinearOperator or callable, optional
        Preconditioner. Can be:
        - LinearOperator with matvec method
        - Callable that takes a vector and returns M^{-1} * v
        - Object with solve() method (like ILUResult)
        Default is identity (no preconditioning).
    tol : float, optional
        Finite nonnegative relative tolerance. Default is 1e-6.
    maxiter : int, optional
        Maximum number of iterations. Default is 1000.
    atol : float, optional
        Finite nonnegative absolute tolerance (default zero).
        Convergence requires ||b - A x|| <= max(atol, tol * ||b||).
    callback : callable, optional
        Receives the absolute residual norm or its estimate once per iteration.

    Returns
    -------
    x : ndarray
        The solution vector.
    info : int
        0: successful convergence
        >0: did not converge, info = iterations used (1 for a zero budget)
        <0: breakdown (non-positive curvature or preconditioned residual
        product, e.g. an indefinite A or M) at iteration -info
    """
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    b = rhs(b)
    dtype = np.result_type(b.dtype, getattr(A, "dtype", b.dtype), np.float32)
    x, tolerance = initial_state(b, x0, dtype, tol, atol)
    if _backend._use_compiled(x.dtype, backend):
        return iterate(A, M, b, x, tolerance, maxiter, 0, callback)
    matvec, psolve = operators(A, M, len(b), x.dtype)
    r, exponent = true_residual(A, b, x)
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
                verified, verified_exp = true_residual(A, b, x)
                callback(np.ldexp(norm(verified), verified_exp))
            return x, -k
        alpha = rho / curvature
        x = x + scale_power2(alpha * p, exponent)
        r = r - alpha * Ap
        rnorm = norm(r)
        rho_prev = rho
        if rnorm <= threshold or k == maxiter:
            residual, exponent = true_residual(A, b, x)
            threshold = tolerance(exponent)
            rnorm = norm(residual)
            r = residual.astype(x.dtype)
            p = None
        if callback is not None:
            callback(np.ldexp(rnorm, exponent))
        if rnorm <= threshold:
            return x, 0

    return x, maxiter
