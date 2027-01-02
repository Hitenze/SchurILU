# SPDX-License-Identifier: LGPL-2.1-only
"""Shared real-coefficient mass approximations for real and complex vectors."""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
from scipy.fft import dct

from schurilu.eigen._evsl._ops import symmetric_lu

PROBE_TOL = 1e-3  # far below the sampling error of a density estimate
PROBE_DEG = 500


def _mass_options(bsolve, bsqrt, matrix_free):
    if bsolve is None:
        bsolve = "poly" if matrix_free else "lu"
    solve = "user" if callable(bsolve) else bsolve
    sqrt = "user" if callable(bsqrt) else "poly" if bsqrt is None else bsqrt
    if solve == "lu" and matrix_free:
        raise ValueError("bsolve='lu' needs an explicit M, use 'poly' or a callback")
    if not callable(bsolve) and solve not in ("lu", "poly"):
        raise ValueError("bsolve must be 'lu', 'poly' or a callback")
    if not callable(bsqrt) and sqrt != "poly":
        raise ValueError("bsqrt must be 'poly' or a callback")
    return solve, sqrt


def factor_probe(M, lu):
    """``g -> M^{-1} C g`` with ``C C^H = M`` from a symmetric LU of ``M``, or ``None``.

    The result ``W`` satisfies ``W W^H = M^{-1}`` for any condition number of ``M``.
    """
    if not np.array_equal(lu.perm_r, lu.perm_c):
        # The accuracy test for solves chose pivoting. An unpivoted
        # factorization is backward stable for a definite M.
        try:
            lu = symmetric_lu(M)
        except RuntimeError:
            return None
    pivots = lu.U.diagonal().real
    if not np.array_equal(lu.perm_r, lu.perm_c) or not np.all(pivots > 0):
        return None
    C = (lu.L @ sp.diags(np.sqrt(pivots))).tocsr()[lu.perm_r]
    return lambda g: lu.solve(C @ g)


def positive_bounds(ends, exponent):
    """Bounds of the spectrum of ``M`` for a polynomial, from its ``Ends``."""
    lo, hi, first = ends[:3]
    if exponent == -.5 and hi > 0 and -1e-3 * hi < lo <= 1e-8 * hi:
        # The lower bound of an ill-conditioned M is lost in its own error margin.
        lo = 1e-8 * hi
    if lo <= 0 < first and np.isfinite(hi):
        raise ValueError(f"the smallest eigenvalue of M lies in [{lo:.2g}, {first:.2g}], not located "
                         f"well enough for a polynomial, the largest is {hi:.2g}. "
                         "Use bsolve='lu' or a function")
    if not (np.isfinite(lo) and np.isfinite(hi) and min(lo, hi) > 0):
        raise ValueError(f"M must be positive definite, estimated bounds [{lo:g}, {hi:g}]")
    return lo, hi


def mass_series(lo, hi, exponent, tol, cap, fallback=True):
    """Coefficients for ``M^{-1}``, or for density probes ``M^{-1/2} g``.

    Probes only set the weights of a stochastic estimate. If ``tol`` is out
    of reach they take the best polynomial of a larger degree, or ``None``
    when a factorization can replace it (``fallback=False``).
    """
    try:
        return interpolate_power(lo, hi, exponent, tol, cap)
    except ValueError:
        if exponent != -.5:
            raise
    if not fallback:
        return None
    return interpolate_power(lo, hi, exponent, max(tol, PROBE_TOL), max(cap, PROBE_DEG), strict=False)


def check_probe(err):
    if err > .05:
        warnings.warn(f"the density of states is approximate, its polynomial for M^(-1/2) has "
                      f"relative error {err:.2g}, pass bsqrt, or an explicit M with bsolve='lu'",
                      RuntimeWarning, stacklevel=2)


def interpolate_power(lo, hi, exponent, tol, cap, strict=True):
    """Chebyshev interpolant of ``t^exponent`` with its largest relative error on a grid.

    Returns ``(coefficients, centre, half width, error)``. The degree is at
    most ``cap``. An error above ``tol`` raises if ``strict``.
    """
    cc, dd = (hi + lo) / 2, (hi - lo) / 2
    if dd <= 32 * np.finfo(float).eps * cc:
        return np.array([cc ** exponent]), cc, 1.0, 0.0
    # Leave a guard band around the Lanczos estimates. Check the endpoints
    # too, where errors in inverse powers are most sensitive to small M.
    lo *= 0.99
    hi *= 1.01
    cc, dd = (hi + lo) / 2, (hi - lo) / 2
    deg = min(8, cap)
    while True:
        nodes = np.cos(np.pi * (np.arange(deg + 1) + 0.5) / (deg + 1))
        c = dct((cc + dd * nodes) ** exponent, type=2) / (deg + 1)
        c[0] *= 0.5
        grid = np.cos(np.linspace(0, np.pi, max(257, 4 * deg + 1)))
        truth = (cc + dd * grid) ** exponent
        err = np.max(np.abs(np.polynomial.chebyshev.chebval(grid, c) / truth - 1))
        if err <= tol:
            return c, cc, dd, float(err)
        if deg == cap and not strict:
            return c, cc, dd, float(err)
        if deg == cap:
            raise ValueError(f"mass polynomial error {err:.3g} exceeds bsolve_tol={tol:g} "
                             f"at bsolve_deg={cap}, increase the degree or supply a callback")
        deg = min(2 * deg, cap)


def apply_series(M: Any, c: np.ndarray, cc: float, dd: float, X: np.ndarray,
                 backend: Optional[str] = None) -> np.ndarray:
    """``sum_j c_j T_j((M - cc)/dd) X`` using only products."""
    compiled = getattr(M, "compiled_series", None)
    if compiled is not None and compiled(X, backend):
        return M.series(c, cc, dd, X)
    w0 = X
    y = c[0] * w0
    if c.size == 1:
        return y
    w1 = (M @ w0 - cc * w0) / dd
    y = y + c[1] * w1
    for j in range(2, c.size):
        w2 = 2.0 / dd * (M @ w1 - cc * w1) - w0
        y += c[j] * w2
        w0, w1 = w1, w2
    return y
