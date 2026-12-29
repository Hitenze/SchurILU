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
from typing import Any, Callable, Iterator, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf

from schurilu import backend as _backend
from schurilu.eigen._evsl._filter import damping_factors
from schurilu.eigen._evsl._ops import Pencil, borth, random_bunit
from schurilu.eigen._kernels import cheb_apply


# -- extreme eigenvalues -------------------------------------------------------
def _trlan_end(pencil: Any, which: str, m: int, maxit: int, tol: float,
               rng: Any) -> Tuple[float, float]:
    """One extreme eigenvalue of ``B^{-1}A`` and its residual norm.

    ``tol`` is relative to the eigenvalue, or to 1e-4 times the largest Ritz
    value for an end closer to zero, as in a singular semidefinite matrix.
    ``pencil`` is the sequential ``Pencil`` or the parallel ``DPencil`` (see
    :mod:`schurilu.eigen._evsl._solvers` for the operations used).
    """
    n = pencil.n
    m = min(m, n)
    V = np.zeros((pencil.nloc, m + 1), dtype=pencil.dtype)
    BV = np.zeros((pencil.nloc, m + 1), dtype=pencil.dtype)
    H = np.zeros((m + 1, m + 1), dtype=pencil.dtype)
    V[:, 0], BV[:, 0] = random_bunit(pencil, rng)
    start = 0
    theta = res = 0.0
    for _ in range(maxit):
        for j in range(start, m):
            w = pencil.op(V[:, j])
            w, Bw, h, nrm0, beta = borth(V[:, :j + 1], BV[:, :j + 1], w, pencil)
            H[:j + 1, j] = h
            if j + 1 >= n or beta <= 1e-12 * max(nrm0, 1e-300):
                beta = 0.0
                m = j + 1
                break
            V[:, j + 1], BV[:, j + 1] = w / beta, Bw / beta
            H[j + 1, j] = beta
        T = H[:m, :m]
        T = 0.5 * (T + T.conj().T)
        w_, S = pencil.eigh(T)
        i = 0 if which == "SA" else m - 1
        theta = float(w_[i])
        beta = H[m, m - 1].real if m < n else 0.0
        res = abs(beta * S[m - 1, i])
        size = max(abs(theta), 1e-4 * float(np.max(np.abs(w_))), 1e-300)
        if res <= tol * size or beta == 0.0:
            return theta, res
        # Restart with the wanted Ritz vector and a few neighbours.
        p = min(max(1, m // 4), m - 1)
        idx = np.arange(p) if which == "SA" else np.arange(m - 1, m - 1 - p, -1)
        V[:, :p] = V[:, :m] @ S[:, idx]
        BV[:, :p] = BV[:, :m] @ S[:, idx]
        V[:, p], BV[:, p] = V[:, m], BV[:, m]
        H[:, :] = 0.0
        H[np.arange(p), np.arange(p)] = w_[idx]
        H[p, :p] = beta * S[m - 1, idx]
        H[:p, p] = H[p, :p].conj()
        start = p
    return theta, res


def lanczos_bounds(pencil: Any, *, lanm: int = 50, maxit: int = 200, tol: float = 1e-8,
                   rng: Optional[np.random.Generator] = None) -> Tuple[float, float]:
    """``(lmin, lmax)`` enclosing the spectrum of the pencil (sequential or parallel).

    Warns when ``maxit`` leaves a residual above 1e-4 times the spectral radius.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    if pencil.n <= max(lanm, 2) and not getattr(pencil, "matrix_free", False):
        return pencil.dense_bounds()
    lo, rlo = _trlan_end(pencil, "SA", lanm, maxit, tol, rng)
    hi, rhi = _trlan_end(pencil, "LA", lanm, maxit, tol, rng)
    if max(rlo, rhi) > max(tol, 1e-4) * max(abs(lo), abs(hi)):
        warnings.warn(f"the spectral bounds have not converged after {maxit} Lanczos cycles, "
                      "increase lanm or maxit", RuntimeWarning, stacklevel=2)
    return lo - rlo, hi + rhi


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


def count_stderr(counts: np.ndarray) -> float:
    if len(counts) < 2:
        return float("nan")
    return float(np.std(counts, ddof=1) / np.sqrt(len(counts)))


class ProbeCounts:
    """One scalar per probe for the fixed target of an interval solve.

    KPM uses the same moment sum as before. Only the query integral is
    saved for each sample, so space stays O(degree + number of probes).
    """

    def __init__(self, n, lmin, lmax, a, b, method, deg, damping, nvec):
        self.n, self.a, self.b = n, a, b
        self.values = np.zeros(nvec)
        if method == "kpm":
            cc, dd = (lmin + lmax) * .5, (lmax - lmin) * .5
            self.weights = damping_factors(deg, damping) * kpm_integral(a, b, cc, dd, deg)
        else:
            self.width = np.sqrt(2.) * ((lmax - lmin) / (2 * min(deg, n)))

    def kpm(self, i, moments):
        self.values[i] = moments @ self.weights

    def lanczos(self, i, nodes, weights):
        delta = erf((self.b - nodes) / self.width) - erf((self.a - nodes) / self.width)
        self.values[i] = self.n * .5 * (delta @ weights)

    def stderr(self):
        return count_stderr(self.values) if self.b > self.a else 0.


def _kpm_width(n: int, deg: int) -> int:
    # Use global sizes so every rank picks the same width, including empty
    # ranks. Limit each new block to 4 MiB unless one column already exceeds it.
    return min(16, max(1, (1 << 19) // max(n, deg + 1)))


def _kpm_block(pencil: Any, v: np.ndarray, cc: float, dd: float, deg: int) -> np.ndarray:
    """Local inner products for one probe or a block of independent real probes."""
    cols = 1 if v.ndim == 1 else v.shape[1]
    moments = np.empty((cols, deg + 1))

    def record(k, w):
        if v.ndim == 1:
            moments[0, k] = np.vdot(v, w).real
        else:
            np.einsum("ij,ij->j", v, w, out=moments[:, k])

    w0 = v
    record(0, w0)
    if deg >= 1:
        w1 = (pencil.op(w0) - cc * w0) / dd
        record(1, w1)
        for k in range(2, deg + 1):
            w2 = 2.0 / dd * (pencil.op(w1) - cc * w1) - w0
            record(k, w2)
            w0, w1 = w1, w2
    if cols > 1:
        # op() counts one call. Preserve the per-vector DOS work reported
        # before batching, independently of the chosen block width.
        pencil.matvecs += (cols - 1) * deg
        if pencil.generalized:
            pencil.solves += (cols - 1) * deg
    return moments


def kpm_batches(pencil: Any, lmin: float, lmax: float, deg: int, probes: Sequence[int],
                draw: Callable[[int], np.ndarray]) -> Iterator[Tuple[Sequence[int], np.ndarray]]:
    """Keep RNG order and individual statistics while sharing sparse products."""
    cc, dd = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
    # Only pencils that provide real block products opt in. Complex probes
    # and vector-only callbacks retain their original call shapes and order.
    width = _kpm_width(pencil.n, deg) if getattr(pencil, "_kpm_blocks", False) else 1
    for offset in range(0, len(probes), width):
        batch = probes[offset:offset + width]
        if len(batch) == 1:
            v = draw(batch[0])
        else:
            v = np.empty((pencil.nloc, len(batch)))
            for j, i in enumerate(batch):
                v[:, j] = draw(i)
        yield batch, _kpm_block(pencil, v, cc, dd, deg)


def kpm_dos(pencil: Pencil, lmin: float, lmax: float, *, deg: int = 300, nvec: int = 60,
            damping: int = 1, rng: Optional[np.random.Generator] = None,
            _counts: Optional[ProbeCounts] = None) -> DOS:
    """Kernel polynomial DOS with ``deg`` Chebyshev moments and ``nvec`` probes."""
    rng = rng if rng is not None else np.random.default_rng(0)
    n = pencil.n
    cc, dd = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
    mom = np.zeros(deg + 1)
    for ids, block in kpm_batches(pencil, lmin, lmax, deg, range(nvec), lambda i: pencil.random(rng)):
        for i, sample in zip(ids, block):
            mom += sample
            if _counts is not None:
                _counts.kpm(i, sample)
    mom /= nvec * n                      # mom[k] ~ trace(T_k) / n
    g = damping_factors(deg, damping)
    c = g * mom
    kk = np.arange(1, deg + 1)

    def cumulative(x: np.ndarray) -> np.ndarray:
        t = np.clip((np.asarray(x, dtype=np.float64) - cc) / dd, -1.0, 1.0)
        th = np.arccos(t)
        # integral from -1 to t of the DOS: (1/pi)[c0 (pi - th) - 2 sum c_k sin(k th)/k]
        val = c[0] * (np.pi - th) - 2.0 * (np.sin(np.multiply.outer(th, kk)) @ (c[1:] / kk))
        return n * val / np.pi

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
            if j + 1 == m or bt <= 1e-12 * max(nrm0, 1e-300):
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
    xs = np.concatenate(nodes)
    ws = np.concatenate(weights) / nvec
    sigma = (lmax - lmin) / (2.0 * m)

    def cumulative(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        z = (np.subtract.outer(x, xs)) / (np.sqrt(2.0) * sigma)
        return n * (0.5 * (1.0 + erf(z))) @ ws

    return DOS(n, lmin, lmax, cumulative)


def slice_interval(dos: Any, a: float, b: float, nslices: int, npts: int) -> np.ndarray:
    """Break points ``a = s_0 < ... < s_nslices = b`` with equal estimated counts.

    ``dos`` is anything with a ``cumulative(x)`` method (a :class:`DOS`).
    """
    if nslices == 1:
        return np.array([a, b])
    npts = max(int(npts), 2 * nslices + 1)
    x = np.linspace(a, b, npts)
    F = np.maximum.accumulate(dos.cumulative(x))
    F = F - F[0]
    total = F[-1]
    if total <= 0:
        return np.linspace(a, b, nslices + 1)
    s = np.empty(nslices + 1)
    s[0], s[-1] = a, b
    for k in range(1, nslices):
        target = total * k / nslices
        i = int(np.searchsorted(F, target))
        i = min(max(i, 1), npts - 1)
        f0, f1 = F[i - 1], F[i]
        t = 0.0 if f1 == f0 else (target - f0) / (f1 - f0)
        s[k] = x[i - 1] + t * (x[i] - x[i - 1])
    for k in range(1, nslices + 1):          # keep the slices strictly increasing
        if s[k] <= s[k - 1]:
            s[k] = s[k - 1] + (b - a) * 1e-12
    s[-1] = b
    return s
