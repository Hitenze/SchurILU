from __future__ import annotations

from typing import Any, Optional

import numpy as np
import numpy.typing as npt
from scipy.linalg import eigh_tridiagonal, norm

from schurilu import backend as _backend
from schurilu._operators import _ParallelPlan, native

from ._common import (
    Operator,
    Preconditioner, iteration_limit, lift_matrix, operators, rhs, scale_power2, scaled_vector,
    working_dtype,
)


def _weighted_direction(v, psolve):
    q, q_exp = scaled_vector(v)
    magnitude = norm(q)
    q = q / magnitude
    z, z_exp = scaled_vector(psolve(q))
    metric = np.vdot(q, z).real
    if not metric > 0:
        raise ValueError("M must apply a positive definite inverse")
    half, odd = divmod(z_exp, 2)
    length = np.sqrt(np.ldexp(metric, odd))
    q = scale_power2(q / length, -half)
    z = scale_power2(z / length, z_exp - half)
    return q, z, np.ldexp(magnitude * length, q_exp + half)


def planczos(
    A: Operator,
    v0: npt.ArrayLike,
    M: Optional[Preconditioner] = None,
    m: int = 50,
    *,
    backend: Optional[str] = None,
) -> npt.NDArray[Any]:
    """Estimate Ritz values for Hermitian A with a fixed positive definite inverse M."""
    start = rhs(v0)
    m = min(iteration_limit(m, "m", 0), len(start))
    dtype = working_dtype(A, start, M)
    compiled = _backend._use_compiled(dtype, backend)
    if m == 0:
        return np.empty(0, dtype=np.finfo(dtype).dtype)
    start, _ = scaled_vector(start.astype(dtype, copy=False))
    runtime = None
    if isinstance(A, _ParallelPlan) and A._matrix is not None:
        # Multiply by the plan's matrix in native code on its thread pool.
        runtime, A = A._executor, A._matrix
    A, a_exp = lift_matrix(A, dtype)
    m_runtime = None
    if isinstance(M, _ParallelPlan) and M._matrix is not None:
        lifted, m_exp = lift_matrix(M._matrix, dtype)
        if m_exp:
            m_runtime, M = M._executor, lifted
    else:
        M, m_exp = lift_matrix(M, dtype)
    if compiled:
        n = len(start)
        product = native(A, n, dtype, inverse=False)
        if runtime is not None:
            product = ("parallel", runtime, product)
        inverse = native(M, n, dtype)
        if m_runtime is not None:
            inverse = ("parallel", m_runtime, inverse)
        d, e = _backend._core.planczos(product, inverse, np.ascontiguousarray(start), m)
    else:
        d, e = _tridiagonal(A, start, M, m, dtype)
    eigs = np.asarray(d) if len(d) == 1 else eigh_tridiagonal(d, e, eigvals_only=True)
    return np.ldexp(eigs, a_exp + m_exp)


def _tridiagonal(A, v0, M, m, dtype):
    matvec, psolve = operators(A, M, len(v0), dtype)
    if not np.any(v0):
        raise ValueError("v0 must be nonzero")
    q, z, _ = _weighted_direction(v0, psolve)

    Q, Z = [], []
    diagonal = []
    offdiag: list[float] = []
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

        if not np.any(w):
            break
        q, z, beta = _weighted_direction(w, psolve)
        eps = np.finfo(q.dtype).eps
        if beta <= eps * abs(alpha) + (eps * offdiag[-1] if j else 0):
            break
        offdiag.append(beta)

    return diagonal, offdiag
