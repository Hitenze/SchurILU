"""
Flexible GMRES (real) solver.
"""

from __future__ import annotations

from typing import Optional, Union, Callable, Tuple, Any
import numpy as np
import numpy.typing as npt
from scipy.linalg import get_lapack_funcs, lstsq, norm, solve_triangular
from scipy.sparse import spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend

from ._common import (
    Preconditioner, initial_state, iterate, iteration_limit, operators, rhs, scale_power2, true_residual,
)


def fgmres(
    A: Union[spmatrix, LinearOperator, Callable[[npt.NDArray[Any]], npt.NDArray[Any]]],
    b: npt.NDArray[Any],
    x0: Optional[npt.NDArray[Any]] = None,
    M: Optional[Preconditioner] = None,
    tol: float = 1e-6,
    maxiter: int = 1000,
    restart: int = 20,
    atol: Optional[float] = None,
    callback: Optional[Callable[[float], None]] = None,
    *,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], int]:
    """
    Flexible GMRES for solving Ax = b (real arithmetic).

    FGMRES allows the preconditioner M to vary at each iteration,
    which is useful for nonlinear preconditioners.

    Parameters
    ----------
    A : sparse matrix or LinearOperator
        The system matrix.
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
    restart : int, optional
        Number of iterations between restarts. Default is 20.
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
    """
    return _fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback,
                   complex_work=False, backend=backend)


def _check_real_work(v, dtype, name):
    """A real Krylov basis cannot hold a complex operator's output."""
    if np.iscomplexobj(v) and not np.issubdtype(dtype, np.complexfloating):
        raise TypeError(
            f"{name} returned complex values but fgmres works in real "
            "arithmetic; use fgmrez for complex operators"
        )


def _fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback, *, complex_work, backend):
    restart = iteration_limit(restart, "restart", 1)
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    b = rhs(b)
    complex_basis = complex_work or np.iscomplexobj(A) or np.iscomplexobj(x0)
    dtype = np.result_type(b.dtype, np.complex128 if complex_basis else np.float32)
    x, tolerance = initial_state(b, x0, dtype, tol, atol)
    if _backend._use_compiled(x.dtype, backend):
        return iterate(A, M, b, x, tolerance, maxiter, restart, callback)
    matvec, psolve = operators(A, M)
    eps = np.finfo(dtype).eps
    lartg = get_lapack_funcs("lartg", (x,))
    used = 0
    r, exponent = true_residual(A, b, x)
    _check_real_work(r, dtype, "A")
    threshold = tolerance(exponent)
    beta = norm(r)
    if beta <= threshold:
        return x, 0

    while used < maxiter:
        m = min(restart, maxiter - used, len(b))
        # Basis vectors are stored as rows so that each one is contiguous.
        V = np.empty((m + 1, len(b)), dtype=dtype)
        Z = np.empty((m, len(b)), dtype=dtype)
        R = np.zeros((m + 1, m), dtype=dtype)
        cs = np.empty(m, dtype=dtype)
        sn = np.empty(m, dtype=dtype)
        g = np.zeros(m + 1, dtype=dtype)
        g[0] = 1
        V[0] = r / beta

        for j in range(m):
            z = psolve(V[j])
            _check_real_work(z, dtype, "M")
            Z[j] = z
            # Own copy of the product, so the updates below can run in place.
            w = matvec(Z[j])
            _check_real_work(w, dtype, "A")
            w = np.array(w, dtype=np.result_type(w, dtype))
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
                else:
                    y = solve_triangular(R[:k, :k], g[:k])
                x = x + scale_power2((Z[:k].T @ y) * beta, exponent)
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
