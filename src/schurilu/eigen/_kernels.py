# SPDX-License-Identifier: LGPL-2.1-only
"""Numerical kernels with a pure-Python and an optional C++ implementation.

Both implementations do the same floating-point operations in the same order,
so ``backend="python"`` and ``backend="cpp"`` agree to rounding. Each function
takes ``backend`` (``None`` = the context default, see :mod:`schurilu.backend`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

from schurilu import backend as _backend

__all__ = ["csr_matvec", "cheb_apply"]


def _block(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim not in (1, 2):
        raise ValueError("X must be 1-D or 2-D")
    return np.ascontiguousarray(X)


def csr_matvec(A: sp.csr_matrix, X: np.ndarray, backend: Optional[str] = None) -> np.ndarray:
    """``A @ X`` for a real CSR matrix and a 1-D or 2-D float64 block."""
    if _backend._resolve(backend) == "python":
        return A @ X
    X = _block(X)
    if X.shape[0] != A.shape[1]:
        raise ValueError(f"X has {X.shape[0]} rows, A has {A.shape[1]} columns")
    Y = np.empty((A.shape[0],) + X.shape[1:], dtype=np.float64)
    indptr, indices, data = _backend._csr_args(A.astype(np.float64, copy=False))
    _backend._core.csr_matmat(indptr, indices, data, A.shape[0], A.shape[1], X, Y)
    return Y


def _cheb_python(A, mu, cc, dd, X):
    w0 = X
    y = mu[0] * w0
    if mu.size == 1:
        return y
    w1 = (A @ w0 - cc * w0) / dd
    y = y + mu[1] * w1
    for j in range(2, mu.size):
        w2 = 2.0 / dd * (A @ w1 - cc * w1) - w0
        y += mu[j] * w2
        w0, w1 = w1, w2
    return y


def cheb_apply(A: sp.spmatrix, mu: np.ndarray, cc: float, dd: float, X: np.ndarray,
               backend: Optional[str] = None) -> np.ndarray:
    """``sum_j mu[j] T_j((A - cc I) / dd) X`` for a square sparse ``A``.

    Chebyshev three-term recurrence; ``X`` is 1-D or 2-D.
    """
    mu = np.ascontiguousarray(mu, dtype=np.float64).ravel()
    if mu.size < 1:
        raise ValueError("mu must not be empty")
    if A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    if _backend._resolve(backend) == "python":
        return _cheb_python(A, mu, float(cc), float(dd), np.asarray(X, dtype=np.float64))
    X, A = _block(X), A.tocsr()
    if X.shape[0] != A.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows, A has {A.shape[0]}")
    Y = np.empty_like(X)
    indptr, indices, data = _backend._csr_args(A.astype(np.float64, copy=False))
    _backend._core.cheb_apply(indptr, indices, data, A.shape[0], mu, float(cc), float(dd), X, Y)
    return Y
