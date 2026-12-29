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
from typing import Any, Optional, Tuple

import numpy as np

from schurilu.eigen._evsl._ops import Pencil, borth, random_bunit


# -- extreme eigenvalues -------------------------------------------------------
def _trlan_end(pencil: Pencil, which: str, m: int, maxit: int, tol: float,
               rng: Any) -> Tuple[float, float]:
    """One extreme eigenvalue of ``B^{-1}A`` and its residual norm.

    ``tol`` is relative to the eigenvalue, or to 1e-4 times the largest Ritz
    value for an end closer to zero, as in a singular semidefinite matrix.
    """
    n = pencil.n
    m = min(m, n)
    V = np.zeros((n, m + 1), dtype=pencil.dtype)
    BV = np.zeros((n, m + 1), dtype=pencil.dtype)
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
        w_, S = np.linalg.eigh(T)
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


def lanczos_bounds(pencil: Pencil, *, lanm: int = 50, maxit: int = 200, tol: float = 1e-8,
                   rng: Optional[np.random.Generator] = None) -> Tuple[float, float]:
    """``(lmin, lmax)`` enclosing the spectrum of the pencil.

    Warns when ``maxit`` leaves a residual above 1e-4 times the spectral radius.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    if pencil.n <= max(lanm, 2) and not pencil.matrix_free:
        return pencil.dense_bounds()
    lo, rlo = _trlan_end(pencil, "SA", lanm, maxit, tol, rng)
    hi, rhi = _trlan_end(pencil, "LA", lanm, maxit, tol, rng)
    if max(rlo, rhi) > max(tol, 1e-4) * max(abs(lo), abs(hi)):
        warnings.warn(f"the spectral bounds have not converged after {maxit} Lanczos cycles, "
                      "increase lanm or maxit", RuntimeWarning, stacklevel=2)
    return lo - rlo, hi + rhi


# -- density of states ---------------------------------------------------------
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


def _kpm_width(n: int, deg: int) -> int:
    # At most 4 MiB for each block of vectors or moments, or one column.
    return min(16, max(1, (1 << 19) // max(n, deg + 1)))


def _kpm_block(pencil: Pencil, v: np.ndarray, cc: float, dd: float, deg: int) -> np.ndarray:
    """``v^H T_k((B^{-1} A - cc) / dd) v`` for a probe or for each column of a real block."""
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
    # op() counts one product for a block.
    pencil.matvecs += (cols - 1) * deg
    if pencil.B is not None:
        pencil.solves += (cols - 1) * deg
    return moments


def kpm_moments(pencil: Pencil, lmin: float, lmax: float, deg: int, nvec: int,
                rng: np.random.Generator) -> np.ndarray:
    """Chebyshev moments, one row per probe. The block width does not change the probes."""
    cc, dd = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
    width = _kpm_width(pencil.n, deg) if pencil.blocks else 1
    moments = np.empty((nvec, deg + 1))
    for i in range(0, nvec, width):
        probes = [pencil.random(rng) for _ in range(min(width, nvec - i))]
        v = probes[0] if len(probes) == 1 else np.column_stack(probes)
        moments[i:i + len(probes)] = _kpm_block(pencil, v, cc, dd, deg)
    return moments


def slice_interval(dos: Any, a: float, b: float, nslices: int, npts: int) -> np.ndarray:
    """Break points ``a = s_0 < ... < s_nslices = b`` with equal estimated counts.

    ``dos`` is anything with a ``cumulative(x)`` method.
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
