# SPDX-License-Identifier: LGPL-2.1-only
"""Argument checks shared by the solvers."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu._operators import scale_power2
from schurilu._params import check_int as check_int, check_real as _check_real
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


def scaled_start(v: np.ndarray, layout=None) -> np.ndarray:
    """Rescale one finite start before taking norms or forming Gram matrices."""
    peak = component_maximum(v)
    if layout is not None:
        peak = layout.max(peak)
    if not peak:
        raise ValueError("v0 must be nonzero")
    return scale_power2(v, -np.frexp(peak)[1])


def is_operator(X: Any) -> bool:
    if X is None or sp.issparse(X) or isinstance(X, np.ndarray):
        return False
    return (isinstance(X, LinearOperator) or callable(X) or
            (hasattr(X, "shape") and (hasattr(X, "matvec") or hasattr(X, "__matmul__"))))


def check_operator_metadata(op: Any, name: str) -> None:
    """Check declared product precision and symmetry before wrapping the operator."""
    dtype = np.dtype(getattr(op, "dtype", None))
    if dtype.kind not in "biufc":
        raise TypeError(f"{name} must have a numeric dtype")
    if dtype.kind in "fc" and dtype.itemsize < (16 if dtype.kind == "c" else 8):
        raise TypeError(f"rebuild {name} in float64 or complex128 for double precision products")
    flag = "is_hermitian" if dtype.kind == "c" else "is_symmetric"
    declared = getattr(op, flag, None)
    if isinstance(declared, (bool, np.bool_)) and not declared:
        required = "Hermitian" if dtype.kind == "c" else "symmetric"
        raise ValueError(f"{name} must be {required}, operator declares {flag}=False")


def as_symmetric_csr(A: Any, name: str = "A", *, hermitian: bool = False) -> sp.csr_matrix:
    """Check shape, finiteness and symmetry or Hermiticity before solving.

    Without explicit Hermitian mode, every imaginary part must be zero.
    """
    if isinstance(A, LinearOperator) or callable(A):
        raise TypeError(f"{name} must be an explicit matrix for this solver. "
                        "For operator products use serial eigen.evsl with a polynomial filter.")
    A = ensure_csr(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} must be square, got shape {A.shape}")
    if A.shape[0] == 0:
        raise ValueError(f"{name} must be nonempty")
    if A.dtype.kind == "c" and not hermitian:
        if np.any(A.data.imag != 0):
            raise TypeError(f"{name} is complex, use hermitian=True with eigen.near or "
                            "a Hermitian interval method")
        A = A.real
    if A.dtype.kind not in "fiubc":
        raise TypeError(f"{name} must have numeric entries, got dtype {A.dtype}")
    A = sp.csr_matrix(A, dtype=np.complex128 if hermitian else np.float64)
    if not np.all(np.isfinite(A.data)):
        raise ValueError(f"{name} has non-finite entries")
    if A.nnz:
        scale = float(np.max(np.abs(A.data)))
        D = (A - A.conj().T).tocsr()
        asym = float(np.max(np.abs(D.data))) if D.nnz else 0.0
        if asym > SYM_TOL * scale:
            kind = "Hermitian" if hermitian else "symmetric"
            raise ValueError(f"{name} is not {kind} (max difference = {asym:.3g}, "
                             f"max |{name}| = {scale:.3g})")
    return A


def check_spd(M: sp.csr_matrix, name: str = "M") -> None:
    """Raise ``ValueError`` when the symmetric ``M`` is clearly not positive definite.

    A positive diagonal is checked exactly.  Then the smallest eigenvalue of
    the diagonally scaled ``D^{-1/2} M D^{-1/2}`` is estimated by a short
    Lanczos run; a Ritz value is never below the true smallest eigenvalue, so
    a non-positive one proves ``M`` is not positive definite.  The test is
    cheap (no factorization) and can miss a tiny negative eigenvalue; solvers
    that factor ``M`` also check the signs of its pivots.
    """
    d = M.diagonal().real
    if np.any(d <= 0):
        j = int(np.flatnonzero(d <= 0)[0])
        raise ValueError(f"{name} must be symmetric positive definite; "
                         f"its diagonal entry {j} is {d[j]:g}")
    n = M.shape[0]
    s = sp.diags(1.0 / np.sqrt(d))
    Ms = (s @ M @ s).tocsr()
    if n <= 200:
        lam = float(np.linalg.eigvalsh(Ms.toarray())[0])
    else:
        from scipy.sparse.linalg import ArpackNoConvergence, eigsh

        v0 = np.random.default_rng(0).standard_normal(n)
        try:
            lam = float(eigsh(Ms, k=1, which="SA", tol=1e-4, maxiter=10, ncv=30, v0=v0,
                              return_eigenvectors=False)[0])
        except ArpackNoConvergence as exc:
            if len(exc.eigenvalues) == 0:
                return
            lam = float(np.min(exc.eigenvalues.real))
    if lam <= 1e-12:
        raise ValueError(f"{name} must be symmetric positive definite; the smallest "
                         f"eigenvalue of its diagonally scaled form is about {lam:.3g}")


def check_pencil(A: Any, M: Optional[Any], mname: str = "M",
                 spd: bool = True, *, hermitian: bool = False
                 ) -> Tuple[sp.csr_matrix, Optional[sp.csr_matrix]]:
    """Explicit symmetric or Hermitian pencil in double precision."""
    A = as_symmetric_csr(A, "A", hermitian=hermitian)
    if M is None:
        return A, None
    M = as_symmetric_csr(M, mname, hermitian=hermitian)
    if M.shape != A.shape:
        raise ValueError(f"{mname} has shape {M.shape}, A has shape {A.shape}")
    if spd:
        check_spd(M, mname)
    return A, M


def check_interval(interval: Any, name: str = "interval") -> Tuple[float, float]:
    try:
        a, b = interval
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a pair (a, b), got {interval!r}") from None
    a, b = check_real(a, name), check_real(b, name)
    if not a < b:
        raise ValueError(f"{name} must satisfy a < b, got ({a}, {b})")
    return a, b


def check_real(value: Any, name: str) -> float:
    # Intervals and shifts can extend below zero.
    return _check_real(value, name, minimum=-np.inf)


def check_positive(value: Any, name: str) -> float:
    value = check_real(value, name)
    if not value > 0:
        raise ValueError(f"{name} must be a positive number, got {value}")
    return value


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


def check_nonneg(value: Any, name: str) -> float:
    value = check_real(value, name)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value
