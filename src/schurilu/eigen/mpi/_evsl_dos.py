# SPDX-License-Identifier: LGPL-2.1-only
"""Spectrum bounds and density of states (DOS) on distributed vectors.

The bounds come from thick-restart Lanczos run by one group (the sequential
:func:`schurilu.eigen._evsl._dos.lanczos_bounds` on the group's ``DPencil``).  The DOS probes
(random vectors) are independent, so they are dealt out to the groups; probe
``i`` always uses the random stream ``(seed, tag, i)``, which makes the
estimate independent of the number of processes and groups (up to rounding).
Methods: kernel polynomial method and Lanczos quadrature, both from Lin, Saad,
Yang, "Approximating spectral densities of large matrices", SIAM Review 58
(2016).
"""

from __future__ import annotations

from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf

from schurilu.eigen._evsl._dos import DOS, ProbeCounts, kpm_batches
from schurilu.eigen._evsl._filter import damping_factors
from schurilu.eigen._evsl._ops import borth
from schurilu.eigen.mpi._evsl_comm import allsum, root_eigh
from schurilu.eigen.mpi._evsl_ops import DPencil, cheb_apply_dist, cheb_interp


# -- density of states ----------------------------------------------------------------
def kpm_samples(dp: DPencil, lmin: float, lmax: float, deg: int, probes: Sequence[int],
                seed: int) -> Iterator[Tuple[Sequence[int], np.ndarray]]:
    """Reduce all local moments of a batch in a single collective."""
    def draw(i):
        return dp.random(np.random.default_rng([seed, 1, int(i)]))

    for ids, local in kpm_batches(dp, lmin, lmax, deg, probes, draw):
        yield ids, allsum(dp.comm, local)


def kpm_moments(dp: DPencil, lmin: float, lmax: float, deg: int, probes: Sequence[int],
                seed: int, counts: Optional[ProbeCounts] = None) -> np.ndarray:
    """Sum over the given probes of ``v^T T_k(op) v``, ``k = 0..deg``."""
    mom = np.zeros(deg + 1)
    for ids, block in kpm_samples(dp, lmin, lmax, deg, probes, seed):
        for i, sample in zip(ids, block):
            mom += sample
            if counts is not None:
                counts.kpm(i, sample)
    return mom


def kpm_dos(n: int, lmin: float, lmax: float, mom_sum: np.ndarray, nvec: int,
            damping: int) -> DOS:
    """KPM cumulative count from the moment sums of ``nvec`` probes."""
    deg = mom_sum.size - 1
    cc, dd = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
    mom = mom_sum / (nvec * n)
    c = damping_factors(deg, damping) * mom
    k = np.arange(1, deg + 1)

    def cumulative(x: np.ndarray) -> np.ndarray:
        t = np.clip((np.asarray(x, dtype=np.float64) - cc) / dd, -1.0, 1.0)
        th = np.arccos(t)
        val = c[0] * (np.pi - th) - 2.0 * (np.sin(np.multiply.outer(th, k)) @ (c[1:] / k))
        return n * val / np.pi

    return DOS(n, lmin, lmax, cumulative)


class DistInvSqrtB:
    """``g -> B^{-1/2} g`` by a Chebyshev interpolant of ``t^{-1/2}`` (distributed products)."""

    def __init__(self, dp: DPencil, bbounds: Tuple[float, float], tol: float = 1e-10,
                 max_deg: int = 500) -> None:
        lo, hi = bbounds
        lo = max(lo, hi * 1e-14)
        assert dp.B is not None
        self.B = dp.B
        self.cc, self.dd = 0.5 * (hi + lo), 0.5 * (hi - lo)
        if self.dd <= 16 * np.finfo(float).eps * self.cc:
            self.c = np.array([self.cc ** -0.5])
            self.dd = 1.0
        else:
            self.c, _ = cheb_interp(lambda t: t ** -0.5, lo, hi, tol, max_deg)

    def __call__(self, g: np.ndarray) -> np.ndarray:
        return cheb_apply_dist(self.B, self.c, self.cc, self.dd, g)


def lanczos_quadrature(dp: DPencil, msteps: int, probes: Sequence[int], seed: int,
                       isq: Optional[Callable], counts: Optional[ProbeCounts] = None
                       ) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Gauss quadrature ``(probe, nodes, weights)`` of each given probe."""
    n = dp.n
    m = min(msteps, n)
    nl = dp.nloc
    out = []
    for i in probes:
        rng = np.random.default_rng([seed, 3, int(i)])
        V = np.zeros((nl, m), dtype=dp.dtype)
        BV = np.zeros((nl, m), dtype=dp.dtype)
        g = dp.random(rng)
        v = g if isq is None else isq(g)
        Bv = dp.bmul(v)
        nv = dp.sqrt_bnorm(dp.dot(v, Bv), v, Bv)
        if not np.isfinite(nv) or nv == 0:
            raise ValueError("Lanczos DOS needs a finite, nonzero start vector, check bsqrt and M")
        V[:, 0], BV[:, 0] = v / nv, Bv / nv
        alpha, beta = [], []
        mm = m
        for j in range(m):
            w = dp.op(V[:, j])
            w, Bw, h, nrm0, bt = borth(V[:, :j + 1], BV[:, :j + 1], w, dp)
            alpha.append(h[j].real)
            if j + 1 == m or bt <= 1e-12 * max(nrm0, 1e-300):
                mm = j + 1
                break
            beta.append(bt)
            V[:, j + 1], BV[:, j + 1] = w / bt, Bw / bt
        T = np.diag(alpha) + np.diag(beta[:mm - 1], 1) + np.diag(beta[:mm - 1], -1)
        th, S = root_eigh(dp.comm, T)
        out.append((int(i), th, S[0, :] ** 2))
        if counts is not None:
            counts.lanczos(i, th, out[-1][2])
    return out


def lanczos_dos(n: int, lmin: float, lmax: float, msteps: int,
                quad: List[Tuple[int, np.ndarray, np.ndarray]]) -> DOS:
    """Cumulative count from the quadrature rules of all probes, smoothed by Gaussians."""
    quad = sorted(quad, key=lambda t: t[0])
    nvec = len(quad)
    nodes = np.concatenate([q[1] for q in quad])
    weights = np.concatenate([q[2] for q in quad]) / nvec
    m = min(msteps, n)
    sigma = (lmax - lmin) / (2.0 * m)

    def cumulative(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        z = (np.subtract.outer(x, nodes)) / (np.sqrt(2.0) * sigma)
        return n * (0.5 * (1.0 + erf(z))) @ weights

    return DOS(n, lmin, lmax, cumulative)
