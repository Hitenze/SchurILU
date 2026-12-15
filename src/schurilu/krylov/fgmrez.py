"""
Flexible GMRES (complex) solver.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple, Union

import numpy.typing as npt
from scipy.sparse import spmatrix
from scipy.sparse.linalg import LinearOperator

from ._common import Preconditioner
from .fgmres import _fgmres


def fgmrez(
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
    Flexible GMRES for solving Ax = b (complex arithmetic).

    FGMREZ allows the preconditioner M to vary at each iteration,
    which is useful for nonlinear preconditioners. Uses conjugate
    inner products appropriate for complex vectors.

    Parameters
    ----------
    A : sparse matrix or LinearOperator
        The system matrix (can be complex).
    b : ndarray
        Right-hand side vector (can be complex).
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
                   complex_work=True, backend=backend)
