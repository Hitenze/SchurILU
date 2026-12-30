# SPDX-License-Identifier: LGPL-2.1-only
"""Spectrum bounds, density of states (DOS) and spectrum slicing.

* bounds: Lanczos with thick restart on ``B^{-1} A`` for the two extreme
  eigenvalues, widened by the residual norms so the interval encloses the
  spectrum;
* KPM: Chebyshev moments of the DOS estimated with random vectors
  (Lin, Saad, Yang, "Approximating spectral densities of large matrices",
  SIAM Review 58 (2016));
* Lanczos DOS: Gauss quadrature nodes and weights from short Lanczos runs,
  smoothed by Gaussians (same paper);
* slicing: break points where the estimated cumulative count reaches equal
  shares.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Iterator, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf

from schurilu import backend as _backend
from schurilu._operators import scale_power2
from schurilu.eigen._evsl._filter import damping_factors
from schurilu.eigen._evsl._ops import EPS, NEG_TOL, Pencil, borth, random_bunit
from schurilu.eigen._kernels import cheb_apply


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
def _residual(pencil: Any, theta: float, x: np.ndarray) -> float:
    """``|A x - theta B x|`` in the ``B^{-1}`` norm. An eigenvalue lies within it of ``theta``.

    Unlike ``B^{-1} A x - theta x`` it does not hide the error of an inexact ``B^{-1}``.
    """
    pencil.matvecs += 1
    r = pencil.A @ x - theta * pencil.bmul(x)
    peak = pencil.peak(r)
    if not 0. < peak < np.inf:
        return peak
    e = int(np.frexp(peak)[1])
    r = scale_power2(r, -e)
    q = pencil.dot(r, pencil.bsolve(r))
    return float(np.ldexp(np.sqrt(abs(q)), e))


def check_callback(pencil: Any, mass: Any, rng: Any) -> None:
    """Look for a negative eigenvalue of ``B`` and measure the relative error of ``B^{-1}``.

    ``mass`` is the pencil ``(B, I)``. A factorization or a polynomial does this by itself.
    """
    x, Bx = random_bunit(mass, rng)
    low = _trlan_end(mass, "SA", 30, 1, 1e-8, rng)[0]
    if low < -NEG_TOL * mass.peak(Bx) / mass.peak(x):
        raise ValueError(f"M must be positive definite, it has a Ritz value {low:.3g}")
    pencil.solve_error = _solve_error(pencil, rng)
    if not pencil.solve_error < 0.5:
        raise ValueError(f"bsolve does not apply M^-1, its relative error is {pencil.solve_error:.2g}")


def check_sqrt(pencil: Any, rng: Any) -> None:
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


def _solve_error(pencil: Any, rng: Any, steps: int = 40) -> float:
    """Largest eigenvalue in magnitude of ``E = B^{-1} B - I`` with an inexact ``B^{-1}``.

    Lanczos with ``E``. Random vectors alone hardly see an error in directions of
    small mass, which moves the eigenvalues as much as any other.
    """
    m = min(steps, pencil.n)
    V = np.zeros((pencil.nloc, m + 1), dtype=pencil.dtype)
    BV = np.zeros((pencil.nloc, m + 1), dtype=pencil.dtype)
    H = np.zeros((m, m), dtype=pencil.dtype)
    V[:, 0], BV[:, 0] = random_bunit(pencil, rng, light=True)
    size, beta, error = m, 0., 0.
    for j in range(m):
        w, Bw, H[:j + 1, j], norm, beta = borth(V[:, :j + 1], BV[:, :j + 1],
                                                pencil.bsolve(BV[:, j]) - V[:, j], pencil)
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


def _trlan_end(pencil: Any, which: str, m: int, maxit: int, tol: float,
               rng: Any, coarse: bool = False) -> Tuple[float, float, bool]:
    """One extreme eigenvalue of ``B^{-1}A``, its residual norm and whether it converged.

    ``tol`` is relative to the eigenvalue, or to 1e-4 times the largest Ritz
    value for an end closer to zero, but at most to the width of the spectrum,
    or to the width alone if ``coarse``.
    The search also ends when rounding or an inexact solve with ``B`` dominates
    the residual. ``pencil`` is the sequential ``Pencil`` or the parallel
    ``DPencil`` (see :mod:`schurilu.eigen._evsl._solvers` for the operations used).
    """
    n = pencil.n
    m = min(m, n)
    V = np.zeros((pencil.nloc, m + 1), dtype=pencil.dtype)
    BV = np.zeros((pencil.nloc, m + 1), dtype=pencil.dtype)
    H = np.zeros((m, m), dtype=pencil.dtype)
    # A loose tolerance needs a start that sees all eigenvectors alike.
    V[:, 0], BV[:, 0] = random_bunit(pencil, rng, W=pencil.inv_sqrt if coarse else None,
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
            values, S = pencil.eigh(T + T.conj().T + np.diag(diagonal - shift))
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
        BV[:, :p] = BV[:, :size] @ S[:, idx]
        V[:, p], BV[:, p] = V[:, size], BV[:, size]
        H[:, :] = 0.0
        H[np.arange(p), np.arange(p)] = shift + values[idx]
        start = p
    return theta, res, False


def bounds_or_point(pencil: Any, *, lanm: int = 50, maxit: int = 200, tol: float = 1e-8,
                    rng: Optional[np.random.Generator] = None,
                    coarse: bool = False) -> Ends:
    """:func:`lanczos_bounds` with the Ritz values, to ``coarse`` accuracy if asked."""
    rng = rng if rng is not None else np.random.default_rng(0)
    if pencil.n <= max(lanm, 2) and not getattr(pencil, "matrix_free", False):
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


def lanczos_bounds(pencil: Any, *, lanm: int = 50, maxit: int = 200, tol: float = 1e-8,
                   rng: Optional[np.random.Generator] = None) -> Tuple[float, float]:
    """``(lmin, lmax)`` enclosing the spectrum of the pencil (sequential or parallel).

    Warns when ``maxit`` leaves a residual above 1e-4 times the width or the
    largest eigenvalue in magnitude, whichever is smaller.
    """
    return bounds_or_point(pencil, lanm=lanm, maxit=maxit, tol=tol, rng=rng)[:2]


# -- density of states ---------------------------------------------------------
@dataclass
class DOS:
    """An estimated cumulative eigenvalue count ``N(x)`` on ``[lmin, lmax]``."""

    n: int
    lmin: float
    lmax: float
    cumulative: Callable[[np.ndarray], np.ndarray]

    def count(self, a: float, b: float) -> float:
        a, b = max(a, self.lmin), min(b, self.lmax)
        if b <= a:
            return 0.0
        return float(self.cumulative(np.array([b]))[0] - self.cumulative(np.array([a]))[0])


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


class ProbeCounts:
    """One scalar per probe for the fixed target of an interval solve.

    KPM uses the same moment sum as the density. Only the query integral is
    saved for each sample, so space stays O(degree + number of probes).
    """

    def __init__(self, n, lmin, lmax, a, b, method, deg, damping, nvec):
        self.n, self.a, self.b = n, a, b
        self.lmin, self.lmax = lmin, lmax
        self.values = np.zeros(nvec)
        if method == "kpm":
            cc, dd = kpm_interval(lmin, lmax, deg)
            self.weights = damping_factors(deg, damping) * kpm_weights(a, b, lmin, lmax, cc, dd, deg)
        else:
            self.sigma = (lmax - lmin) / (2 * min(deg, n))

    def kpm(self, i, moments):
        self.values[i] = self.n * (moments @ self.weights) / moments[0]

    def lanczos(self, i, nodes, weights):
        share = gauss_curves(nodes, weights, self.sigma, self.n, self.lmin, self.lmax)[2]
        self.values[i] = self.n * (weights @ (share(self.b) - share(self.a)))

    def stderr(self):
        return count_stderr(self.values) if self.b > self.a else 0.


def _kpm_width(n: int, deg: int) -> int:
    # Use global sizes so every rank picks the same width, including empty
    # ranks. Limit each new block to 4 MiB unless one column already exceeds it.
    return min(16, max(1, (1 << 19) // max(n, deg + 1)))


def _kpm_block(pencil: Any, v: np.ndarray, cc: float, dd: float, deg: int,
               weighted: bool = False) -> np.ndarray:
    """Local inner products for one probe or a block of independent real probes.

    The left vector of each moment is ``v``, or ``B v`` if ``weighted``.
    """
    cols = 1 if v.ndim == 1 else v.shape[1]
    moments = np.empty((cols, deg + 1))
    left = (pencil.bmul(v) if weighted else v).conj()

    def record(k, w):
        moments[:, k] = np.einsum("i...,i...->...", left, w).real

    w0 = v
    record(0, w0)
    if deg >= 1:
        w1 = (pencil.op(w0) - cc * w0) / dd
        record(1, w1)
        for k in range(2, deg + 1):
            w2 = 2.0 * ((pencil.op(w1) - cc * w1) / dd) - w0
            record(k, w2)
            w0, w1 = w1, w2
    if cols > 1:
        # op() counts one call. Preserve the per-vector DOS work reported
        # before batching, independently of the chosen block width.
        pencil.matvecs += (cols - 1) * deg
        if pencil.generalized:
            pencil.solves += (cols - 1) * deg
    return moments


def _check_moments(moments: np.ndarray, cc: float, dd: float) -> None:
    """``|T_k| <= 1`` on the spectrum if the bounds enclose it."""
    if not np.all((moments[:, 0] > 0) & np.isfinite(moments[:, 0])):
        raise ValueError("the density needs finite nonzero probes, check bsqrt and M")
    rounding = min(8 * moments.shape[1] * EPS * (abs(cc) / dd + 1.), 0.1)
    if not np.all(np.abs(moments) <= (1.01 + rounding) * moments[:, :1]):
        raise BoundsError(f"bounds [{cc - dd:g}, {cc + dd:g}] do not enclose the spectrum, "
                          "or rounding errors are too large for method='kpm'")


def kpm_batches(pencil: Any, lmin: float, lmax: float, deg: int, probes: Sequence[int],
                draw: Callable[[int], np.ndarray], *, weighted: bool = False,
                reduce: Callable[[np.ndarray], np.ndarray] = lambda x: x
                ) -> Iterator[Tuple[Sequence[int], np.ndarray]]:
    """Keep RNG order and individual statistics while sharing sparse products.

    ``weighted`` maps a Gaussian probe ``g`` to ``W g`` with ``W W^H = B^{-1}``
    (``pencil.inv_sqrt``), whose variance does not grow with the condition
    number of ``B``, and checks that the bounds enclose the spectrum.
    ``reduce`` sums the moments over processes.
    """
    cc, dd = 0.5 * lmax + 0.5 * lmin, 0.5 * lmax - 0.5 * lmin
    W = pencil.inv_sqrt if weighted else None

    def probe(i):
        g = draw(i)
        return g if W is None else W(g)

    # Only pencils that provide real block products opt in. Complex probes
    # and vector-only callbacks retain their original call shapes and order.
    width = _kpm_width(pencil.n, deg) if getattr(pencil, "_kpm_blocks", False) else 1
    for offset in range(0, len(probes), width):
        batch = probes[offset:offset + width]
        if len(batch) == 1:
            v = probe(batch[0])
        else:
            v = np.empty((pencil.nloc, len(batch)))
            for j, i in enumerate(batch):
                v[:, j] = probe(i)
        moments = reduce(_kpm_block(pencil, v, cc, dd, deg, weighted))
        if weighted:
            _check_moments(moments, cc, dd)
        yield batch, moments


def kpm_dos(pencil: Pencil, lmin: float, lmax: float, *, deg: int = 300, nvec: int = 60,
            damping: int = 1, rng: Optional[np.random.Generator] = None,
            _counts: Optional[ProbeCounts] = None) -> DOS:
    """Kernel polynomial DOS with ``deg`` Chebyshev moments and ``nvec`` probes."""
    rng = rng if rng is not None else np.random.default_rng(0)
    cc, dd = kpm_interval(lmin, lmax, deg)
    mom = np.zeros(deg + 1)
    for ids, block in kpm_batches(pencil, cc - dd, cc + dd, deg, range(nvec),
                                  lambda i: pencil.random(rng)):
        for i, sample in zip(ids, block):
            mom += sample / sample[0]
            if _counts is not None:
                _counts.kpm(i, sample)
    return moment_dos(pencil.n, lmin, lmax, mom, nvec, damping)


def moment_dos(n: int, lmin: float, lmax: float, mom_sum: np.ndarray, nvec: int,
               damping: int) -> DOS:
    """KPM cumulative count from the sum of the normalized moments of ``nvec`` probes."""
    deg = mom_sum.size - 1
    cc, dd = kpm_interval(lmin, lmax, deg)
    first, last = (lmin - cc) / dd, (lmax - cc) / dd
    below = kpm_curve(damping_factors(deg, damping) * mom_sum / nvec, first, last)

    def cumulative(x: np.ndarray) -> np.ndarray:
        return n * below(np.clip((np.asarray(x, dtype=np.float64) - cc) / dd, first, last))

    return DOS(n, lmin, lmax, cumulative)


class InvSqrtB:
    """``g -> B^{-1/2} g`` by a Chebyshev interpolant of ``x^{-1/2}`` on the spectrum of B."""

    def __init__(self, B, rng: np.random.Generator, tol: float = 1e-10, max_deg: int = 500,
                 backend: Optional[str] = None):
        self.B = B.tocsr()
        self.backend = _backend._resolve(backend)
        lo, hi = lanczos_bounds(Pencil(self.B, backend=self.backend), lanm=50, maxit=200,
                                tol=1e-10, rng=rng)
        lo = max(lo, hi * 1e-14)
        self.cc, self.dd = 0.5 * (hi + lo), 0.5 * (hi - lo)
        if self.dd <= 16 * np.finfo(float).eps * self.cc:
            # A scalar mass matrix has no spectral width. A constant
            # polynomial is exact here, and needs no affine map.
            self.c = np.array([self.cc ** -0.5])
            self.dd = 1.0
            return
        deg = 8
        while True:
            # Chebyshev interpolation at the Chebyshev points of the first kind.
            k = np.arange(deg + 1)
            th = (k + 0.5) * np.pi / (deg + 1)
            fx = (self.cc + self.dd * np.cos(th)) ** -0.5
            c = 2.0 / (deg + 1) * np.cos(np.outer(k, th)) @ fx
            c[0] *= 0.5
            if abs(c[-1]) + abs(c[-2]) <= tol * abs(c[0]) or deg >= max_deg:
                break
            deg *= 2
        self.c = c

    def __call__(self, g: np.ndarray) -> np.ndarray:
        return cheb_apply(self.B, self.c, self.cc, self.dd, g, self.backend)


def lanczos_dos(pencil: Pencil, lmin: float, lmax: float, *, msteps: int = 80, nvec: int = 30,
                rng: Optional[np.random.Generator] = None,
                _counts: Optional[ProbeCounts] = None) -> DOS:
    """Lanczos (Gauss quadrature) DOS with Gaussian smoothing.

    For ``B != I`` the start vectors are ``B^{-1/2} g`` with Gaussian ``g``, so
    each eigenvalue gets the same expected weight in the B inner product.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    n = pencil.n
    m = min(msteps, n)
    isq = getattr(pencil, "inv_sqrt", None)      # user or polynomial W, W W^T = B^{-1}
    if isq is None and pencil.B is not None:
        isq = InvSqrtB(pencil.B, rng, backend=pencil.backend)
    nodes, weights = [], []
    for i in range(nvec):
        V = np.zeros((n, m), dtype=pencil.dtype)
        BV = np.zeros((n, m), dtype=pencil.dtype)
        g = pencil.random(rng)
        v = g if isq is None else isq(g)
        Bv = pencil.bmul(v)
        nv = pencil.sqrt_bnorm(pencil.dot(v, Bv), v, Bv)
        if not np.isfinite(nv) or nv == 0:
            raise ValueError("Lanczos DOS needs a finite nonzero start, check bsqrt and M")
        V[:, 0], BV[:, 0] = v / nv, Bv / nv
        alpha, beta = [], []
        mm = m
        for j in range(m):
            w = pencil.op(V[:, j])
            w, Bw, h, nrm0, bt = borth(V[:, :j + 1], BV[:, :j + 1], w, pencil)
            alpha.append(h[j].real)
            if j + 1 == m or bt <= 2 * EPS * nrm0:
                mm = j + 1
                break
            beta.append(bt)
            V[:, j + 1], BV[:, j + 1] = w / bt, Bw / bt
        T = np.diag(alpha) + np.diag(beta[:mm - 1], 1) + np.diag(beta[:mm - 1], -1)
        th, S = np.linalg.eigh(T)
        nodes.append(th)
        weights.append(S[0, :] ** 2)
        if _counts is not None:
            _counts.lanczos(i, th, weights[-1])
    sigma = (lmax - lmin) / (2.0 * m)
    curves = gauss_curves(np.concatenate(nodes), np.concatenate(weights) / nvec, sigma, n,
                          lmin, lmax)
    return DOS(n, lmin, lmax, curves[1])


def slice_interval(dos: Any, a: float, b: float, nslices: int, npts: int,
                   bisect: bool = False) -> np.ndarray:
    """Break points ``a = s_0 < ... < s_nslices = b`` with equal estimated counts.

    ``dos`` is anything with a ``cumulative(x)`` method (a :class:`DOS`). The
    count is interpolated between ``npts`` points. That keeps the slices of an
    eigenvalue solver from getting much narrower than the grid inside a cluster,
    where they need expensive filters. ``bisect`` finds the exact points.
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
    if bisect:
        for _ in range(60):
            mid = 0.5 * lo + 0.5 * hi
            below = dos.cumulative(mid) < target
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    else:
        hi = lo + (target - F[i - 1]) / (F[i] - F[i - 1]) * (hi - lo)
    s = np.r_[a, hi, b]
    for k in range(1, nslices):              # keep the slices strictly increasing
        s[k] = max(s[k], s[k - 1] + (b - a) * 1e-12, np.nextafter(s[k - 1], np.inf))
    if not np.all(np.diff(s) > 0):
        s = np.linspace(a, b, nslices + 1)
    return s
