# SPDX-License-Identifier: LGPL-2.1-only
"""Argument checks and default tolerances."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

from schurilu._params import check_int as check_int, check_real
from schurilu.utils import ensure_csr

# ``A`` counts as symmetric when ``max |A - A^T| <= SYM_TOL * max |A|``: exact
# symmetry is not required, so matrices assembled in a different summation
# order (asymmetric at rounding level) are accepted.
SYM_TOL = 1e-8


def component_maximum(X: np.ndarray, axis=None):
    """Maximum real or imaginary component, even for a complex value near overflow."""
    peak = np.max(np.abs(X.real), axis=axis, initial=0.)
    if np.iscomplexobj(X):
        peak = np.maximum(peak, np.max(np.abs(X.imag), axis=axis, initial=0.))
    return peak


def as_symmetric_csr(A: Any, name: str = "A") -> sp.csr_matrix:
    """A real symmetric matrix in float64, with its shape and entries checked."""
    A = ensure_csr(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} must be square, got shape {A.shape}")
    if A.shape[0] == 0:
        raise ValueError(f"{name} must be nonempty")
    if A.dtype.kind == "c":
        if np.any(A.data.imag != 0):
            raise TypeError(f"{name} is complex, use method='lobpcg'")
        A = A.real
    if A.dtype.kind not in "fiub":
        raise TypeError(f"{name} must have numeric entries, got dtype {A.dtype}")
    A = sp.csr_matrix(A, dtype=np.float64)
    if not np.all(np.isfinite(A.data)):
        raise ValueError(f"{name} has non-finite entries")
    if A.nnz:
        scale = float(np.max(np.abs(A.data)))
        D = (A - A.T).tocsr()
        asym = float(np.max(np.abs(D.data))) if D.nnz else 0.0
        if asym > SYM_TOL * scale:
            raise ValueError(f"{name} is not symmetric (max difference = {asym:.3g}, "
                             f"max |{name}| = {scale:.3g})")
    return A


# The limit relative to ||A|| for extreme eigenpairs. It stays close to the
# rounding error of a product, so that a few very large entries do not pass
# inaccurate small eigenvalues as converged.
EXTREME_FLOOR = 1e-14


# A residual that has stopped falling is accepted within this many times the
# measured rounding error of a product.
ROUNDING_FACTOR = 30.


def residual_limits(w: Any, size: Any, mass: Any = 1., floor: float = 1e-12,
                    spread: Any = np.inf) -> np.ndarray:
    """Default residual limits ``max(1e-8 |lambda| ||M x||, floor ||A|| ||x||)``.

    ``size`` is ``||A|| ||x||`` and ``mass`` is ``||M x||``. The second term keeps
    eigenvalues small against ``||A||`` within reach of the rounding error.
    Eigenvalues close together far from zero have to be told apart. There the
    width ``spread`` of the spectrum replaces ``|lambda|``, down to a limit of
    ``1e-12 |lambda| ||M x||``.
    """
    w = np.abs(w)
    return np.maximum(1e-8 * np.clip(spread, 1e-4 * w, w) * mass, floor * np.asarray(size))


def extreme_limits(w: Any, size: Any, mass: Any = 1., spread: Any = np.inf,
                   least: float = 10.) -> np.ndarray:
    """:func:`residual_limits` for the extreme eigenvalues of a Hermitian pencil.

    There ``spread`` also bounds the second term, by ``1e-4 spread ||M x||`` or
    ``least`` rounding errors of a product.
    """
    size = np.asarray(size)
    rounding = np.maximum(1e-4 * spread * mass, least * np.finfo(np.float64).eps * size)
    return np.maximum(1e-8 * np.minimum(spread, np.abs(w)) * mass,
                      np.minimum(rounding, EXTREME_FLOOR * size))


def rounding_limits(w: Any, size: Any, mass: Any = 1., spread: Any = np.inf) -> np.ndarray:
    """What :func:`extreme_limits` may grow to where products carry larger rounding errors."""
    return np.maximum(residual_limits(w, size, mass, EXTREME_FLOOR, spread),
                      1e-8 * np.minimum(spread, np.finfo(np.float64).max) * mass)


def check_tol(tol: Optional[float]) -> Optional[float]:
    """An absolute residual limit, or None for residual_limits. Zero selects eps."""
    return None if tol is None else check_nonneg(tol, "tol") or float(np.finfo(np.float64).eps)


def check_positive(value: Any, name: str) -> float:
    value = check_real(value, name)
    if not value > 0:
        raise ValueError(f"{name} must be a positive number, got {value}")
    return value


def check_nonneg(value: Any, name: str) -> float:
    return check_real(value, name)
