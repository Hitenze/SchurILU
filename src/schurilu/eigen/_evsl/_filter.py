# SPDX-License-Identifier: LGPL-2.1-only
"""Polynomial spectral filters.

They follow the construction described in Li, Xi, Erlandson and
Saad, "The Eigenvalues Slicing Library (EVSL)", SISC 41 (2019), and Fang and
Saad, SISC 34 (2012): a damped Chebyshev expansion of a Dirac delta placed so
that the filter takes the same value at both ends of the target interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.fft import dct
from scipy.optimize import brentq

from schurilu.eigen._evsl._mass import apply_series
from schurilu.eigen._evsl._ops import Pencil
from schurilu.eigen._kernels import cheb_apply


def damping_factors(deg: int, kind: int) -> np.ndarray:
    """Damping multipliers ``g_0..g_deg``: 0 none, 1 Jackson, 2 Lanczos sigma."""
    k = np.arange(deg + 1, dtype=np.float64)
    if kind == 0:
        return np.ones(deg + 1)
    th = np.pi / (deg + 1)
    if kind == 1:
        return ((deg + 1 - k) * np.cos(k * th) + np.sin(k * th) / np.tan(th)) / (deg + 1)
    if kind == 2:
        x = k * np.pi / (deg + 1)
        g = np.ones(deg + 1)
        g[1:] = np.sin(x[1:]) / x[1:]
        return g
    raise ValueError("damping must be 0 (none), 1 (Jackson) or 2 (Lanczos sigma)")


def cheb_eval(mu: np.ndarray, t: Any) -> Any:
    """Evaluate ``sum_j mu_j T_j(t)`` for ``t`` in [-1, 1]."""
    t = np.asarray(t, dtype=np.float64)
    th = np.arccos(np.clip(t, -1.0, 1.0))
    j = np.arange(mu.size)
    size = 2**22 // mu.size + 1    # up to 32 MB at a time
    if th.size <= size:
        return np.cos(np.multiply.outer(th, j)) @ mu
    flat = th.ravel()
    parts = [np.cos(np.multiply.outer(flat[i:i + size], j)) @ mu for i in range(0, th.size, size)]
    return np.concatenate(parts).reshape(th.shape)


# Smallest value at the inner end of a slice at an end of the spectrum. The errors of the
# computed eigenvectors grow like its reciprocal, and further products gain nothing.
_MIN_END = 1e-3


@dataclass
class ChebFilter:
    """``p(lambda) = sum_j mu_j T_j((lambda - cc) / dd)``, scaled so its peak is 1.

    ``kind`` is 0 for an interior interval, 1 when the interval holds the left
    end of the spectrum and 2 for the right end; ``bar`` is the filter value at
    the interval ends (Ritz values of ``p`` above ``bar`` belong to the interval).
    """

    mu: np.ndarray
    cc: float
    dd: float
    bar: float
    gam: float
    kind: int

    @property
    def deg(self) -> int:
        return int(self.mu.size - 1)

    def __call__(self, lam: np.ndarray) -> np.ndarray:
        return cheb_eval(self.mu, (np.asarray(lam) - self.cc) / self.dd)

    def apply(self, pencil: Pencil, v: np.ndarray) -> np.ndarray:
        """``p(B^{-1} A) v`` for a vector or a block."""
        cc, dd, mu = self.cc, self.dd, self.mu
        cols = 1 if v.ndim == 1 else v.shape[1]
        if pencil.B is None and pencil.rows is not None:
            pencil.matvecs += cols * self.deg
            return apply_series(pencil.A, mu, cc, dd, v, pencil.backend)
        if pencil.B is None and sp.issparse(pencil.A) and pencil.dtype == np.float64:
            # The whole recurrence is one kernel call.
            pencil.matvecs += cols * self.deg
            return cheb_apply(pencil.A, mu, cc, dd, v, pencil.backend)
        # op() counts one product for a block.
        pencil.matvecs += (cols - 1) * self.deg
        if pencil.B is not None:
            pencil.solves += (cols - 1) * self.deg
        w0, w1 = v, (pencil.op(v) - cc * v) / dd
        y = mu[0] * w0 + mu[1] * w1
        for mu_j in mu[2:]:
            w0, w1 = w1, 2.0 / dd * (pencil.op(w1) - cc * w1) - w0
            y += mu_j * w1
        return y


def _safe_bar(f: "ChebFilter", lo: float, hi: float, npts: int = 2000) -> "ChebFilter":
    """Make sure the filter is at least ``bar`` on the whole slice.

    ``bar`` is the filter value at the slice ends; a filter whose peak is
    narrower than the slice dips below it inside, and eigenvalues there would
    never be wanted.  If that happens, lower ``bar`` to a lower bound of the
    filter on the slice.
    """
    th = np.linspace(np.arccos(min(hi, 1.0)), np.arccos(max(lo, -1.0)), npts)
    p = cheb_eval(f.mu, np.cos(th))
    # A minimum between two samples is lower by at most h^2/8 max|p''| in theta,
    # and |p''| <= deg^2 max|p| (Bernstein).
    dip = (f.deg * (th[1] - th[0])) ** 2 / 8. * max(1., float(np.max(np.abs(p))))
    pmin = float(np.min(p[1:-1])) - dip
    if pmin < f.bar:
        f.bar = pmin - 1e-12 * max(abs(pmin), 1.0)
    return f


def _end_filter(x: float, left: bool, cc: float, dd: float, thresh: float, max_deg: int,
                deg: int) -> "ChebFilter":
    """Filter for a slice that contains one end of the spectrum.

    Classical Chebyshev acceleration (as in the EVSL paper): with the unwanted
    part of ``[-1, 1]`` taken as ``[e0, e1]`` (everything beyond the slice end
    ``x``, minus a small gap ``delta``), the filter is
    ``p(t) = T_k((t - c)/e) / T_k((gam - c)/e)`` with ``c, e`` the centre and
    half width of ``[e0, e1]`` and ``gam = -1`` or ``1`` the spectrum end.
    It is at most ``1 / T_k(...)`` in size on the unwanted part and grows
    monotonically from ``x`` to ``gam``, so the slice is exactly where
    ``p >= p(x) = bar``.  The degree is the smallest with ``p(x) < thresh``, or ``deg``
    unless ``p(x)`` falls below ``_MIN_END`` before.
    """
    gam = -1.0 if left else 1.0
    delta = 0.1 * np.sqrt(abs(gam - x) * 0.5)
    e0, e1 = (x + delta, 1.0) if left else (-1.0, x - delta)
    c, e = 0.5 * (e0 + e1), 0.5 * (e1 - e0)
    if e <= 0:
        # The slice is (almost) the whole spectrum.
        return ChebFilter(np.array([0.0, 1.0]), cc, dd, -np.inf, 0.0, 3)

    thresh = _MIN_END if deg else max(thresh, _MIN_END)

    def scaled_cheb(t: Any, limit: int, search: bool = False) -> Any:
        # Carry the recurrence forward during the degree search, too.
        s1 = e / (gam - c)
        p0 = 1.0
        p1 = s1 * (t - c) / e
        sig = s1
        k = 1
        while k < limit and (not search or p1 >= thresh):
            sig_new = 1.0 / (2.0 / s1 - sig)
            p0, p1 = p1, 2.0 * sig_new / e * (t - c) * p1 - sig * sig_new * p0
            sig = sig_new
            k += 1
        return k, p1

    k, _ = scaled_cheb(x, deg or max_deg, search=True)
    # Exact Chebyshev coefficients of the degree-k polynomial by interpolation
    # at the k + 1 Chebyshev points.
    i = np.arange(k + 1)
    th = (i + 0.5) * np.pi / (k + 1)
    _, fx = scaled_cheb(np.cos(th), k)
    # DCT-II computes twice the cosine sums without a (k+1)^2 matrix.
    mu = dct(fx, type=2) / (k + 1)
    mu[0] *= 0.5
    bar = float(cheb_eval(mu, x))
    return ChebFilter(mu, cc, dd, bar, gam, 1 if left else 2)


def find_pol(a: float, b: float, lmin: float, lmax: float, *, damping: int = 2,
             thresh_int: float = 0.8, thresh_ext: float = 0.2, max_deg: int = 10000,
             min_deg: int = 2, deg: int = 0, intvtol: float = 1e-9) -> ChebFilter:
    """Build the polynomial filter for ``[a, b]`` inside the spectrum ``[lmin, lmax]``."""
    cc = 0.5 * (lmax + lmin)
    dd = 0.5 * (lmax - lmin)
    if not dd > 0:
        raise ValueError(f"the spectrum bounds must satisfy lmin < lmax, got [{lmin}, {lmax}]")
    aa = max((a - cc) / dd, -1.0)
    bb = min((b - cc) / dd, 1.0)
    left = aa - intvtol <= -1.0
    right = bb + intvtol >= 1.0
    if left and right:
        # The interval holds the whole spectrum: every eigenpair is wanted.
        return ChebFilter(np.array([0.0, 1.0]), cc, dd, -np.inf, 0.0, 3)
    if left or right:
        return _end_filter(aa if right else bb, left, cc, dd, thresh_ext, max_deg, deg)
    tha, thb = np.arccos(aa), np.arccos(bb)  # tha > thb
    # Starting degree ~ 1/(half width).  EVSL measures the width in t; we
    # measure it in theta = arccos(t), the variable the Chebyshev series
    # lives in.  Away from the spectrum ends the two agree; near an end the
    # theta-width is much larger, and a t-based start overshoots: the peak
    # becomes narrower than the slice and the filter dips below ``bar``
    # inside it, so eigenvalues there are never wanted.
    low = min(max(min_deg, int(2 + 0.5 / (tha - thb))), (max_deg + 1) // 2)

    def build(d: int) -> Tuple[ChebFilter, bool]:
        """The filter of degree ``d`` and whether it is small enough at both ends."""
        g = damping_factors(d, damping)
        g[0] *= 0.5
        j = np.arange(d + 1)
        vj = g * (np.cos(j * thb) - np.cos(j * tha))

        def balance(th: float) -> float:
            return float(np.cos(j * th) @ vj)

        # Without a sign change no peak gives both ends the same value.
        balanced = balance(thb) * balance(tha) < 0
        thc = brentq(balance, thb, tha, xtol=1e-14) if balanced else 0.5 * (tha + thb)
        mu = g * np.cos(j * thc)
        gam = float(np.cos(thc))
        mu = mu / float(cheb_eval(mu, gam))
        bar, top = np.sort(cheb_eval(mu, np.array([aa, bb])))
        return ChebFilter(mu, cc, dd, float(bar), gam, 0), balanced and top <= thresh_int

    if deg:
        return _safe_bar(build(int(deg))[0], aa, bb)
    d, (f, good) = low, build(low)
    while not good and d < max_deg:
        low, d = d, min(d + max(1, d // 16), max_deg)
        f, good = build(d)
    while good and d - low > 1:
        mid = (low + d) // 2
        g, small = build(mid)
        low, d, f = (low, mid, g) if small else (mid, d, f)
    return _safe_bar(f, aa, bb)
