"""
Preconditioned Lanczos for eigenvalue estimation.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import numpy as np
import numpy.typing as npt
from scipy.linalg import eigh_tridiagonal, norm
from scipy.sparse import spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend
from schurilu._operators import native

from ._common import Preconditioner, iteration_limit, operators, rhs, scaled_vector


def planczos(
    A: Union[spmatrix, LinearOperator, Callable[[npt.NDArray[Any]], npt.NDArray[Any]]],
    v0: npt.NDArray[Any],
    M: Optional[Preconditioner] = None,
    m: int = 50,
    *,
    backend: Optional[str] = None,
) -> npt.NDArray[Any]:
    """
    Preconditioned Lanczos for estimating eigenvalues of M^{-1} * A.

    This is useful for estimating the condition number of the preconditioned
    system and for choosing optimal Krylov method parameters.

    Parameters
    ----------
    A : sparse matrix or LinearOperator
        Hermitian system matrix.
    v0 : ndarray
        Nonzero starting residual. The left-preconditioned basis starts
        with M^{-1} v0.
    M : LinearOperator or callable, optional
        Fixed Hermitian positive definite inverse action. Can be:
        - LinearOperator with matvec method
        - Callable that takes a vector and returns M^{-1} * v
        - Object with solve() method (like ILUResult)
        Default is identity (eigenvalues of A).
    m : int, optional
        Number of Lanczos iterations. Default is 50.

    Returns
    -------
    eigs : ndarray
        Estimated eigenvalues of M^{-1} * A (or A if M is None).

    Notes
    -----
    The Lanczos algorithm builds a tridiagonal matrix T whose eigenvalues
    approximate the eigenvalues of M^{-1} * A. The approximation improves
    with more iterations.

    The residual basis is orthonormal in the M^{-1} inner product.

    For SPD matrices, the eigenvalues are real and positive. The extreme
    eigenvalues (largest and smallest) converge fastest.
    """
    v0 = rhs(v0)
    m = min(iteration_limit(m, "m", 0), len(v0))
    dtype = np.result_type(v0.dtype, getattr(A, "dtype", v0.dtype),
                           getattr(M, "dtype", v0.dtype), np.float32)
    compiled = _backend._use_compiled(dtype, backend)
    if m == 0:
        return np.empty(0, dtype=np.result_type(v0.real.dtype, np.float32))
    v0, _ = scaled_vector(v0.astype(dtype, copy=False))
    if compiled:
        n = len(v0)
        d, e = _backend._core.planczos(native(A, n, dtype, inverse=False), native(M, n, dtype),
                                      np.ascontiguousarray(v0), m)
        return d if len(d) == 1 else eigh_tridiagonal(d, e, eigvals_only=True)

    matvec, psolve = operators(A, M, len(v0), dtype)
    length = norm(v0)
    if length == 0:
        raise ValueError("v0 must be nonzero")
    q = v0 / length
    z = psolve(q)
    metric = np.vdot(q, z).real
    if metric <= 0:
        raise ValueError("M must apply a positive definite inverse")
    q = q / np.sqrt(metric)
    z = z / np.sqrt(metric)

    Q, Z = [], []
    diagonal, offdiag = [], []
    for j in range(m):
        Q.append(q)
        Z.append(z)
        w = matvec(z)
        if j:
            w = w - offdiag[-1] * Q[j - 1]
        alpha = np.vdot(z, w).real
        diagonal.append(alpha)
        if j + 1 == m:
            break
        w = w - alpha * q
        for qi, zi in zip(Q, Z):
            w = w - np.vdot(zi, w) * qi

        zw = psolve(w)
        metric = np.vdot(w, zw).real
        if metric < 0:
            raise ValueError("M must apply a positive definite inverse")
        beta = np.sqrt(metric)
        if beta <= np.finfo(q.dtype).eps * (abs(alpha) + (offdiag[-1] if j else 0)):
            break
        offdiag.append(beta)
        q, z = w / beta, zw / beta

    if len(diagonal) == 1:
        return np.asarray(diagonal)
    return eigh_tridiagonal(diagonal, offdiag, eigvals_only=True)
