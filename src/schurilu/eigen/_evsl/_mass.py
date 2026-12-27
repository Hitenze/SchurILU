# SPDX-License-Identifier: LGPL-2.1-only
"""Shared real-coefficient mass approximations for real and complex vectors."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.fft import dct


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


def _interpolate(lo, hi, exponent, tol, cap):
    """Relative error on a Chebyshev grid, with an explicit degree limit."""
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
        if deg == cap:
            raise ValueError(f"mass polynomial error {err:.3g} exceeds bsolve_tol={tol:g} "
                             f"at bsolve_deg={cap}, increase the degree or supply a callback")
        deg = min(2 * deg, cap)


def apply_series(M: Any, c: np.ndarray, cc: float, dd: float, X: np.ndarray) -> np.ndarray:
    """``sum_j c_j T_j((M - cc)/dd) X`` using only products."""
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
