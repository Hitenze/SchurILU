# SPDX-License-Identifier: LGPL-2.1-only
"""Least-squares rational filters (EVSL's default rational filter).

Follows Y. Xi and Y. Saad, "Computing partial spectra with least-squares
rational filters", SIAM J. Sci. Comput. 38(5) (2016), and the description in
the EVSL paper (Li, Xi, Erlandson, Saad, SISC 2019, section 2.2.2, eqs.
(2.9)-(2.13)).  On the normalized variable ``t = (lambda - c) / h`` (the target
interval becomes ``[-1, 1]``):

* poles ``sigma_j``, ``j = 1..num``, are quadrature nodes on the upper half of
  the unit circle: the mid-point rule (``theta_j = (2j - 1) pi / (2 num)``) or
  the Gauss-Legendre rule in ``theta`` on ``[0, pi]``; each pole is repeated
  ``pw`` times;
* ``rho(t) = 2 Re sum_j sum_{k=1..pw} alpha_jk / (t - sigma_j)^k``; the
  coefficients minimize ``int w(t) (h(t) - rho(t))^2 dt`` over the real line,
  with ``h`` the indicator of ``[-1, 1]`` and ``w = beta`` inside, ``1``
  outside (``beta = 0.01`` by default);
* the filter is then scaled so that ``rho(-1) = rho(1) = 1/2`` (= ``bar``).

The integrals are computed by Gauss-Legendre quadrature: composite on
``[-1, 1]`` and, after ``t = 1/s``, on the two outer half lines.  The
filter is applied to ``B^{-1}A`` with one complex sparse LU of ``A - z_j B``
per pole, ``z_j = c + h sigma_j``; the powers of a repeated pole reuse it.
"""

from __future__ import annotations

from typing import Any, List

import numpy as np
from scipy.sparse.linalg import splu

from schurilu.eigen._evsl._ops import Pencil

__all__ = ["LSRatFilter", "ls_rational_coefficients"]


def _poles(num: int, rule: str) -> np.ndarray:
    if rule == "midpoint":
        th = (2.0 * np.arange(1, num + 1) - 1.0) * np.pi / (2.0 * num)
    elif rule == "gauss":
        x, _ = np.polynomial.legendre.leggauss(num)
        th = 0.5 * np.pi * (x + 1.0)
    else:
        raise ValueError("pole_rule must be 'midpoint' or 'gauss'")
    return np.exp(1j * th)


def _quadrature(poles: np.ndarray, beta: float):
    """Nodes ``t`` and weights ``w(t) dt`` on the real line, plus ``h(t)``."""
    gx, gw = np.polynomial.legendre.leggauss(16)
    # inside [-1, 1]: panels fine enough for the narrowest pole (width Im sigma)
    width = max(float(np.min(poles.imag)), 1e-3)
    npan = int(min(max(64, 16.0 / width), 4000))
    edges = np.linspace(-1.0, 1.0, npan + 1)
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    t_in = (mid[:, None] + half[:, None] * gx[None, :]).ravel()
    w_in = (half[:, None] * gw[None, :]).ravel() * beta
    # outside: t = +-1/s, s in (0, 1], dt = ds / s^2
    edges = np.linspace(0.0, 1.0, 65)
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    s = (mid[:, None] + half[:, None] * gx[None, :]).ravel()
    ws = (half[:, None] * gw[None, :]).ravel() / s ** 2
    t = np.concatenate([t_in, 1.0 / s, -1.0 / s])
    w = np.concatenate([w_in, ws, ws])
    h = np.concatenate([np.ones(t_in.size), np.zeros(2 * s.size)])
    return t, w, h


def _basis(t: np.ndarray, poles: np.ndarray, pw: int) -> np.ndarray:
    """Columns ``2 Re g`` and ``-2 Im g`` for ``g = (t - sigma_j)^-k``."""
    cols = []
    for sg in poles:
        g = 1.0 / (t - sg)
        gk = np.ones_like(g)
        for _ in range(pw):
            gk = gk * g
            cols.append(2.0 * gk.real)
            cols.append(-2.0 * gk.imag)
    return np.stack(cols, axis=1)


def ls_rational_coefficients(num: int = 1, pw: int = 2, pole_rule: str = "midpoint",
                             beta: float = 0.01):
    """Poles ``sigma_j`` and coefficients ``alpha[j, k-1]`` on ``[-1, 1]``, scaled to ``1/2`` at the ends."""
    if num < 1 or pw < 1:
        raise ValueError("num and pw must be >= 1")
    if not beta > 0:
        raise ValueError("beta must be positive")
    poles = _poles(int(num), pole_rule)
    t, w, h = _quadrature(poles, float(beta))
    sw = np.sqrt(w)
    P = _basis(t, poles, int(pw))
    c, *_ = np.linalg.lstsq(P * sw[:, None], h * sw, rcond=None)
    end = float((_basis(np.array([1.0]), poles, int(pw)) @ c)[0])
    c = c / (2.0 * end)
    alpha = (c[0::2] + 1j * c[1::2]).reshape(int(num), int(pw))
    return poles, alpha


class LSRatFilter:
    """Least-squares rational filter for ``[a, b]`` (EVSL ``find_ratf``, its default kind).

    ``num`` poles from ``pole_rule`` (``"midpoint"``, EVSL method 1, default;
    ``"gauss"``), each repeated ``pw`` times; ``beta`` is the L-S weight inside
    the interval.  ``bar = 1/2`` is the filter value at ``a`` and ``b``.
    """

    def __init__(self, a: float, b: float, num: int = 1, pw: int = 2,
                 pole_rule: str = "midpoint", beta: float = 0.01):
        self.a, self.b = float(a), float(b)
        self.num, self.pw, self.pole_rule, self.beta = int(num), int(pw), pole_rule, float(beta)
        self.bar = 0.5
        self.unit_poles, self.alpha = ls_rational_coefficients(num, pw, pole_rule, beta)
        self.c, self.h = 0.5 * (self.a + self.b), 0.5 * (self.b - self.a)
        self.poles = self.c + self.h * self.unit_poles          # z_j in the lambda plane
        self._lus: List = []
        self._factored_for: Any = None

    @property
    def deg(self) -> int:
        return 0

    def __call__(self, lam: Any) -> Any:
        t = (np.asarray(lam, dtype=np.float64) - self.c) / self.h
        tt = np.atleast_1d(t).ravel()
        val = _basis(tt, self.unit_poles, self.pw) @ np.column_stack(
            [self.alpha.real.ravel(), self.alpha.imag.ravel()]).ravel()
        return val.reshape(np.shape(t)) if np.ndim(t) else float(val[0])

    def factor(self, pencil: Pencil) -> None:
        import scipy.sparse as sp

        A = pencil.A.astype(np.complex128)
        B = sp.identity(pencil.n, format="csr") if pencil.B is None else pencil.B
        self._lus = [splu((A - z * B).tocsc()) for z in self.poles]
        self._factored_for = pencil

    def apply(self, pencil: Pencil, v: np.ndarray) -> np.ndarray:
        """``rho(B^{-1} A) v``: ``(t - sigma)^-k = h^k (lambda - z)^-k`` and
        ``(B^{-1}A - z)^{-1} = (A - z B)^{-1} B``."""
        shift = pencil.shift_solver
        if shift is not None:
            shift.prepare(self.poles)
        elif self._factored_for is not pencil or not self._lus:
            self.factor(pencil)
        paired = np.iscomplexobj(v)
        y = np.zeros(v.shape, dtype=complex if paired else float)
        for j, z in enumerate(self.poles):
            w = v.astype(np.complex128)
            lower = w
            for k in range(self.pw):
                if shift is None:
                    w = self._lus[j].solve(np.ascontiguousarray(pencil.bmul(w)))
                else:
                    w = shift.solve(z, shift.mass(w))
                weight = self.alpha[j, k] * self.h ** (k + 1)
                if paired:
                    # Each half-plane has its own sequence of inverse powers.
                    lower = (self._lus[j].solve(pencil.bmul(lower), trans="H") if shift is None
                             else shift.solve(z.conjugate(), shift.mass(lower)))
                    y += weight * w + weight.conjugate() * lower
                else:
                    y += 2.0 * (weight * w).real
            pencil.solves += self.pw * (2 if paired else 1)
        return y
