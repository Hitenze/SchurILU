# SPDX-License-Identifier: LGPL-2.1-only
"""Spectrum bounds, density of states (DOS) and spectrum slicing.

* bounds: Lanczos with thick restart on ``B^{-1} A`` for the two extreme
  eigenvalues, widened by the residual norms so the interval encloses the
  spectrum;
* KPM: Chebyshev moments of the DOS estimated with random vectors
  (Lin, Saad, Yang, "Approximating spectral densities of large matrices",
  SIAM Review 58 (2016));
* slicing: break points where the estimated cumulative count reaches equal
  shares.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, NamedTuple, Optional, Tuple

import numpy as np
from scipy.special import erf

from schurilu._operators import scale_power2
from schurilu.eigen._evsl._ops import EPS, Pencil, borth, norm_estimate, random_bunit
from schurilu.eigen._params import component_maximum


class BoundsError(ValueError):
    """Chebyshev moments beyond the values possible inside the bounds."""


class Ends(NamedTuple):
    """Bounds ``lo, hi`` that enclose the spectrum and the Ritz values at both ends."""

    lo: float
    hi: float
    first: float
    last: float
    point: bool  # errors of the products or of B^{-1} hide the width


# -- extreme eigenvalues -------------------------------------------------------
def _residual(pencil: Pencil, theta: float, x: np.ndarray) -> float:
    """``|A x - theta B x|`` in the ``B^{-1}`` norm. An eigenvalue lies within it of ``theta``.

    Unlike ``B^{-1} A x - theta x`` it does not hide the error of an inexact ``B^{-1}``.
    """
    pencil.matvecs += 1
    r = pencil.A @ x - theta * pencil.bmul(x)
    peak = float(component_maximum(r))
    if not 0. < peak < np.inf:
        return peak
    e = int(np.frexp(peak)[1])
    r = scale_power2(r, -e)
    q = pencil.dot(r, r if pencil.B is None else pencil.solve(r))
    return float(np.ldexp(np.sqrt(abs(q)), e))


def check_callback(pencil: Pencil, rng: np.random.Generator) -> None:
    """Look for a negative eigenvalue of ``B`` and measure the relative error of ``B^{-1}``.

    A factorization or a polynomial does this by itself.
    """
    kind: Any = type(pencil)
    mass = kind(pencil.B)
    x = random_bunit(mass, rng)[0]
    low = _trlan_end(mass, "SA", 30, 1, 1e-8, rng)[0]
    # Rounding errors of the products move the Ritz values by less than this.
    if low < 0. and low < -8 * EPS * np.sqrt(pencil.n) * norm_estimate(pencil.B, x):
        raise ValueError(f"M must be positive definite, it has a Ritz value {low:.3g}")
    pencil.solve_error = solve_error(pencil, rng)
    if not pencil.solve_error < 0.5:
        raise ValueError(f"bsolve does not apply M^-1, its relative error is {pencil.solve_error:.2g}")


def check_sqrt(pencil: Pencil, rng: np.random.Generator) -> None:
    """``W W^H = B^{-1}`` makes ``W^H B W`` the identity, so ``|W g|_B = |g|`` for every ``g``."""
    W = pencil.inv_sqrt
    assert W is not None
    for _ in range(3):
        g = pencil.random(rng)
        v = W(g)
        ratio = pencil.dot(v, pencil.bmul(v)).real / pencil.dot(g, g).real
        if not abs(ratio - 1.) <= .05:
            raise ValueError("bsqrt must return W g with W W^T = M^-1, but |W g|_M^2 is "
                             f"{ratio:.2g} |g|^2 for a random g (L^-T of M = L L^T is such a W, "
                             "L^-1 is not)")


def solve_error(pencil: Pencil, rng: np.random.Generator, steps: int = 40) -> float:
    """Largest eigenvalue in magnitude of ``E = B^{-1} B - I`` with an inexact ``B^{-1}``.

    Lanczos with ``E``. Random vectors alone hardly see an error in directions of
    small mass, which moves the eigenvalues as much as any other.
    """
    m = min(steps, pencil.n)
    V = np.zeros((pencil.n, m + 1), dtype=pencil.dtype, order="F")
    BV = np.zeros_like(V)
    H = np.zeros((m, m), dtype=pencil.dtype)
    V[:, 0], BV[:, 0] = random_bunit(pencil, rng, light=True)
    size, beta, error = m, 0., 0.
    for j in range(m):
        w, Bw, H[:j + 1, j], norm, beta = borth(V[:, :j + 1], BV[:, :j + 1],
                                                pencil.solve(BV[:, j]) - V[:, j], pencil)
        error = max(error, norm)
        if not np.isfinite(norm):
            return np.inf
        if beta <= 1e-3 * error or j + 1 == pencil.n:
            size, beta = j + 1, 0.
            break
        V[:, j + 1], BV[:, j + 1] = w / beta, Bw / beta
    T = np.triu(H[:size, :size], 1)
    values, S = np.linalg.eigh(T + T.conj().T + np.diag(H.diagonal()[:size].real))
    # The Ritz values lie inside the spectrum, by up to about their residuals.
    return max(error, float(np.max(np.abs(values) + beta * np.abs(S[-1]))))


def _trlan_end(pencil: Pencil, which: str, m: int, maxit: int, tol: float,
               rng: np.random.Generator, coarse: bool = False) -> Tuple[float, float, bool]:
    """One extreme eigenvalue of ``B^{-1}A``, its residual norm and whether it converged.

    ``tol`` is relative to the eigenvalue, or to 1e-4 times the largest Ritz
    value for an end closer to zero, but at most to the width of the spectrum,
    or to the width alone if ``coarse``.
    The search also ends when rounding or an inexact solve with ``B`` dominates
    the residual.
    """
    n = pencil.n
    m = min(m, n)
    V = np.zeros((n, m + 1), dtype=pencil.dtype, order="F")
    BV = V if pencil.B is None else np.zeros_like(V)
    H = np.zeros((m, m), dtype=pencil.dtype)
    # A loose tolerance needs a start that sees all eigenvectors alike.
    V[:, 0], BV[:, 0] = random_bunit(pencil, rng, pencil.inv_sqrt if coarse else None,
                                     light=not coarse)
    start = 0
    theta = res = 0.0
    for _ in range(maxit):
        size, beta = m, 0.
        for j in range(start, m):
            w, Bw, H[:j + 1, j], _, beta = borth(V[:, :j + 1], BV[:, :j + 1],
                                                 pencil.op(V[:, j]), pencil)
            if j + 1 == n:
                beta = 0.
                break
            scale = beta
            if not beta:
                # Invariant subspace: continue with a random direction.
                w, Bw, _, _, scale = borth(V[:, :j + 1], BV[:, :j + 1], pencil.random(rng), pencil)
                if not scale:
                    size = j + 1
                    break
            V[:, j + 1], BV[:, j + 1] = w / scale, Bw / scale
        # The columns of H hold V^H A V. Its Ritz values stay inside the spectrum
        # when the vectors come from rounding errors, as for A = c B.
        T = np.triu(H[:size, :size], 1)
        diagonal = H.diagonal()[:size].real
        with np.errstate(over="ignore"):
            shift = float(diagonal[0])
            if not np.isfinite(diagonal - shift).all():
                shift = 0.
            values, S = np.linalg.eigh(T + T.conj().T + np.diag(diagonal - shift))
            width = float(values[-1] - values[0])
        i = 0 if which == "SA" else size - 1
        theta = shift + float(values[i])
        x = V[:, :size] @ S[:, i]
        estimate, res = beta * abs(S[-1, i]), _residual(pencil, theta, x)
        peak = max(abs(shift + values[0]), abs(shift + values[-1]))
        scale = width if coarse else min(max(abs(theta), 1e-4 * peak), width)
        limit = max(tol * scale, 2 * EPS * peak)
        if estimate <= max(limit, 0.7 * res) or size == n:
            return theta, max(res, estimate), True
        # Restart with the wanted Ritz vector and a few neighbours.
        p = min(max(1, m // 4), size - 1)
        idx = np.arange(p) if which == "SA" else np.arange(size - 1, size - 1 - p, -1)
        V[:, :p] = V[:, :size] @ S[:, idx]
        if BV is not V:
            BV[:, :p] = BV[:, :size] @ S[:, idx]
        V[:, p], BV[:, p] = V[:, size], BV[:, size]
        H[:, :] = 0.0
        H[np.arange(p), np.arange(p)] = shift + values[idx]
        start = p
    return theta, res, False


def bounds_or_point(pencil: Pencil, *, lanm: int = 50, maxit: int = 200, tol: float = 1e-8,
                    rng: Optional[np.random.Generator] = None,
                    coarse: bool = False) -> Ends:
    """:func:`lanczos_bounds` with the Ritz values, to ``coarse`` accuracy if asked."""
    rng = rng if rng is not None else np.random.default_rng(0)
    if pencil.n <= max(lanm, 2) and not pencil.matrix_free:
        ends, X = pencil.dense_ends()
        lo, hi = ends
        rlo, rhi = _residual(pencil, lo, X[:, 0]), _residual(pencil, hi, X[:, 1])
        done = True
    else:
        lo, rlo, first = _trlan_end(pencil, "SA", lanm, maxit, tol, rng, coarse)
        hi, rhi, second = _trlan_end(pencil, "LA", lanm, maxit, tol, rng, coarse)
        done = first and second
    with np.errstate(over="ignore"):
        width, peak = hi - lo, max(abs(lo), abs(hi))
    if not done and max(rlo, rhi) > max(tol, 1e-4) * min(width, peak):
        warnings.warn(f"the spectral bounds have not converged after {maxit} Lanczos cycles, "
                      "increase lanm or maxit", RuntimeWarning, stacklevel=3)
    if not np.isfinite([lo, hi, rlo, rhi]).all():
        raise ValueError("the spectrum leaves the range of float64, scale the matrix")
    # With eigenvalues of B^{-1} B in [1 - e, 1 + e] the computed ones are off by
    # at most a factor in the same interval.
    moved = pencil.solve_error / (1 - pencil.solve_error)
    elo, ehi = moved * abs(lo), moved * abs(hi)
    point = done and width <= 8 * (max(rlo, elo) + max(rhi, ehi)) + 32 * EPS * peak
    rlo, rhi = rlo + elo, rhi + ehi
    return Ends(float(min(lo - rlo, hi - rhi)), float(max(lo + rlo, hi + rhi)),
                float(min(lo, hi)), float(max(lo, hi)), bool(point))


def lanczos_bounds(pencil: Pencil, *, lanm: int = 50, maxit: int = 200, tol: float = 1e-8,
                   rng: Optional[np.random.Generator] = None) -> Tuple[float, float]:
    """``(lmin, lmax)`` enclosing the spectrum of the pencil.

    Warns when ``maxit`` leaves a residual above 1e-4 times the width or the
    largest eigenvalue in magnitude, whichever is smaller.
    """
    return bounds_or_point(pencil, lanm=lanm, maxit=maxit, tol=tol, rng=rng)[:2]


# -- density of states ---------------------------------------------------------
def kpm_integral(a: float, b: float, cc: float, dd: float, deg: int) -> np.ndarray:
    """Integrals of the normalized KPM basis on a query interval."""
    t = (np.array([a, b]) - cc) / dd
    lo, hi = np.arccos(np.clip(t, -1., 1.))
    k = np.arange(1, deg + 1)
    return np.r_[lo - hi, 2 * (np.sin(lo * k) - np.sin(hi * k)) / k] / np.pi


def gauss_curves(nodes: np.ndarray, weights: np.ndarray, sigma: float, n: int,
                 lmin: float, lmax: float):
    """Density, count and share of each node up to a point.

    A Gaussian around a node inside ``[lmin, lmax]`` is cut at these ends and
    rescaled, so that the curve holds the whole spectrum between them.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    # A zero spectrum widened by a tiny guard interval can have a valid
    # nonzero width whose square underflows even in double precision.
    width = np.sqrt(2.) * sigma
    nodes = np.where(np.abs(nodes - np.clip(nodes, lmin, lmax)) <= sigma,
                     np.clip(nodes, lmin, lmax), nodes)
    inside = (nodes >= lmin) & (nodes <= lmax)
    first = np.where(inside, erf((lmin - nodes) / width), -1.)
    mass = np.where(inside, erf((lmax - nodes) / width), 1.) - first

    def density(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)[..., None]
        seen = ~inside | ((x >= lmin) & (x <= lmax))
        with np.errstate(over="ignore"):
            z = (x - nodes) / width
            return ((np.exp(-z * z) * seen * 2 / mass) @ weights) / (np.sqrt(np.pi) * width)

    def share(x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)[..., None]
        x = np.where(inside, np.clip(x, lmin, lmax), x)
        return (erf((x - nodes) / width) - first) / mass

    def cumulative(x: np.ndarray) -> np.ndarray:
        return n * (share(x) @ weights)

    return density, cumulative, share


def kpm_interval(lmin: float, lmax: float, deg: int) -> Tuple[float, float]:
    """Centre and half width of the interval mapped to ``[-1, 1]``."""
    cc, dd = 0.5 * lmax + 0.5 * lmin, 0.5 * lmax - 0.5 * lmin
    if deg ** 2 * EPS * (abs(cc) + dd) > 2e-3 * dd:
        # The recurrence amplifies rounding errors by deg^2 at the ends of its interval.
        dd *= 1.01
    return cc, dd


def kpm_curve(c: np.ndarray, first: float, last: float) -> Callable[[np.ndarray], np.ndarray]:
    """Cumulative share of the spectrum from damped moments ``c`` with ``c[0] = 1``.

    The spectrum lies in ``[first, last]`` inside ``[-1, 1]``. The part of the
    smoothed curve outside is reflected, so that the eigenvalues at the ends
    keep their weight.
    """
    k = np.arange(1, len(c))

    def series(s: np.ndarray) -> np.ndarray:
        th = np.arccos(np.clip(s, -1.0, 1.0))
        val = c[0] * (np.pi - th) - 2.0 * (np.sin(np.multiply.outer(th, k)) @ (c[1:] / k))
        return val / np.pi

    return lambda s: series(s) - series(2 * first - s) + 1 - series(2 * last - s)


def kpm_weights(a: float, b: float, lmin: float, lmax: float, cc: float, dd: float,
                deg: int) -> np.ndarray:
    """Weights of the moments in the change of :func:`kpm_curve` from ``a`` to ``b``."""
    a, b = min(max(a, lmin), lmax), max(min(b, lmax), lmin)
    w = kpm_integral(a, b, cc, dd, deg)
    for end in (lmin, lmax):
        w = w + kpm_integral(end - (b - end), end - (a - end), cc, dd, deg)
    return w


def count_stderr(counts: np.ndarray) -> float:
    if len(counts) < 2:
        return float("nan")
    return float(np.std(counts, ddof=1) / np.sqrt(len(counts)))


def _kpm_width(n: int, deg: int) -> int:
    # At most 4 MiB for each block of vectors or moments, or one column.
    return min(16, max(1, (1 << 19) // max(n, deg + 1)))


def _kpm_block(pencil: Pencil, v: np.ndarray, cc: float, dd: float, deg: int) -> np.ndarray:
    """``v^H B T_k((B^{-1} A - cc) / dd) v`` for a probe or for each column of a real block."""
    cols = 1 if v.ndim == 1 else v.shape[1]
    moments = np.empty((cols, deg + 1))
    Bv = pencil.bmul(v).conj()

    def record(k, w):
        moments[:, k] = np.einsum("i...,i...->...", Bv, w).real

    w0 = v
    record(0, w0)
    if deg >= 1:
        w1 = (pencil.op(w0) - cc * w0) / dd
        record(1, w1)
        for k in range(2, deg + 1):
            w2 = 2.0 * ((pencil.op(w1) - cc * w1) / dd) - w0
            record(k, w2)
            w0, w1 = w1, w2
    if not np.all((moments[:, 0] > 0) & np.isfinite(moments[:, 0])):
        raise ValueError("the density needs finite nonzero probes, check bsqrt and M")
    rounding = min(8 * deg * EPS * (abs(cc) / dd + 1.), 0.1)
    if not np.all(np.abs(moments) <= (1.01 + rounding) * moments[:, :1]):
        raise BoundsError(f"bounds [{cc - dd:g}, {cc + dd:g}] do not enclose the spectrum, "
                          "or rounding errors are too large for KPM")
    # op() counts one product for a block.
    pencil.matvecs += (cols - 1) * deg
    if pencil.B is not None:
        pencil.solves += (cols - 1) * deg
    return moments


def kpm_moments(pencil: Pencil, lmin: float, lmax: float, deg: int, nvec: int,
                rng: np.random.Generator) -> np.ndarray:
    """Chebyshev moments, one row per probe. The block width does not change the probes.

    A probe is ``W g`` with Gaussian ``g`` and ``W W^H = B^{-1}``. A Gaussian
    probe itself has a variance that grows with the condition number of ``B``.
    """
    cc, dd = 0.5 * lmax + 0.5 * lmin, 0.5 * lmax - 0.5 * lmin
    W = pencil.inv_sqrt
    width = _kpm_width(pencil.n, deg) if pencil.blocks else 1
    moments = np.empty((nvec, deg + 1))
    for i in range(0, nvec, width):
        probes = [pencil.random(rng) for _ in range(min(width, nvec - i))]
        if W is not None:
            probes = [W(g) for g in probes]
        v = probes[0] if len(probes) == 1 else np.column_stack(probes)
        moments[i:i + len(probes)] = _kpm_block(pencil, v, cc, dd, deg)
    return moments


def slice_interval(dos: Any, a: float, b: float, nslices: int, npts: int,
                   bisect: bool = True) -> np.ndarray:
    """Break points ``a = s_0 < ... < s_nslices = b`` with equal estimated counts.

    ``dos`` is anything with a ``cumulative(x)`` method. ``bisect=False``
    interpolates it between ``npts`` points.
    """
    if nslices == 1:
        return np.array([a, b])
    x = np.linspace(a, b, max(int(npts), 2 * nslices + 1))
    F = dos.cumulative(x)
    target = np.linspace(F[0], np.max(F), nslices + 1)[1:-1]
    if not F[0] < target[0]:
        return np.linspace(a, b, nslices + 1)
    # Look between the first grid point that reaches a target and the one before.
    i = np.argmax(F >= target[:, None], axis=1)
    lo, hi = x[i - 1], x[i]
    if not bisect:
        hi = lo + (target - F[i - 1]) / (F[i] - F[i - 1]) * (hi - lo)
    for _ in range(60 if bisect else 0):
        mid = 0.5 * lo + 0.5 * hi
        below = dos.cumulative(mid) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    s = np.r_[a, hi, b]
    for k in range(1, nslices):              # keep the slices strictly increasing
        s[k] = max(s[k], s[k - 1] + (b - a) * 1e-12, np.nextafter(s[k - 1], np.inf))
    if not np.all(np.diff(s) > 0):
        s = np.linspace(a, b, nslices + 1)
    return s
