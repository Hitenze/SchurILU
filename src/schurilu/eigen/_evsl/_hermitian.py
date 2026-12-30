# SPDX-License-Identifier: LGPL-2.1-only
"""Complex Hermitian EVSL pencil in its original mass inner product."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from schurilu.eigen._evsl._dos import Ends, bounds_or_point
from schurilu.eigen._evsl._mass import (_mass_options, apply_series, check_probe, factor_probe,
                                        mass_series, positive_bounds)
from schurilu.eigen._evsl._operators import _columnwise
from schurilu.eigen._evsl._ops import EPS, NEG_TOL, NotPositiveDefiniteError, Pencil, _factor_spd


def norm_estimate(M, x, norm=np.linalg.norm):
    """Euclidean norm of ``M`` from below, by a few power steps."""
    size = 0.
    for _ in range(10):
        x = M @ (x / norm(x))
        size = max(size, float(norm(x)))
        if not size or not np.isfinite(size):
            break
    return size


def complex_norm(q, x, Bx, n, size, layout=None):
    """Accept only roundoff-size violations of a real nonnegative xᴴ M x.

    Forming M x commits errors of order eps ||M|| ||x||, which can exceed
    ||M x|| when M is ill-conditioned. ``size()`` returns ||M||.
    """
    if not np.isfinite(q):
        raise ValueError("nonfinite mass inner product")
    if q.real < 0 or abs(q.imag) > NEG_TOL * q.real:
        norm = np.linalg.norm if layout is None else layout.norm
        nx, nb = norm(x), norm(Bx)
        floor = NEG_TOL * nx * nb
        if max(abs(q.imag), -q.real) > floor:
            floor = max(floor, 8 * EPS * np.sqrt(n) * size() * nx * nx)
        if abs(q.imag) > floor:
            raise ValueError("M is not Hermitian, xᴴ M x has a nonzero imaginary part")
        if q.real < -floor:
            raise NotPositiveDefiniteError("M is not positive definite")
    return float(np.sqrt(max(0., q.real)))


class HermitianPencil(Pencil):
    """A prevalidated complex pencil with exact, user or polynomial mass solves."""

    dtype = np.dtype(np.complex128)

    def __init__(self, A, M=None, *, bsolve=None, bsqrt=None, tol=1e-12, cap=200, seed=0):
        self.A, self.B = A, M
        self.n, self.backend = A.shape[0], "python"
        self.matrix_free = not sp.issparse(A) or (M is not None and not sp.issparse(M))
        self.seed, self._tol, self._cap = seed, tol, cap
        self.matvecs = self.solves = 0
        self.bsolve_kind = "none"
        self._solve: Any = None
        self._sqrt: Any = None
        self._lu: Any = None
        self._size: Optional[float] = None
        self._ends: Optional[Ends] = None
        self.stats: dict[str, Any] = {}
        if M is not None:
            self.bsolve_kind, sqrt = _mass_options(bsolve, bsqrt, not sp.issparse(M))
            if self.bsolve_kind == "lu":
                lu = _factor_spd(M)
                self._solve = lu.solve
                self._lu = lu if bsqrt is None else None
            elif self.bsolve_kind == "user":
                self._solve = _columnwise(bsolve, hermitian=True)
            if sqrt == "user":
                self._sqrt = _columnwise(bsqrt, hermitian=True)

    def _polynomial(self, name, exponent, fallback=True):
        if "mass_bounds" not in self.stats:
            mass = HermitianPencil(self.B)
            rng = np.random.default_rng([self.seed, 8])
            self._ends = bounds_or_point(mass, lanm=100, rng=rng)
            self.stats.update(mass_bounds=self._ends[:2], mass_bound_matvecs=mass.matvecs)
        lo, hi = positive_bounds(self._ends, exponent)
        series = mass_series(lo, hi, exponent, self._tol, self._cap, fallback)
        if series is None:
            return None
        c, cc, dd, err = series
        self.stats[name + "_deg"] = len(c) - 1
        self.stats[name + "_err"] = err
        return lambda x: apply_series(self.B, c, cc, dd, x)

    @property
    def inv_sqrt(self):
        if self.B is not None and self._sqrt is None:
            self._sqrt = self._polynomial("bsqrt", -0.5, self._lu is None)
            if self._sqrt is None:
                self._sqrt = factor_probe(self.B, self._lu)
            if self._sqrt is None:
                self._sqrt = self._polynomial("bsqrt", -0.5)
            check_probe(self.stats.get("bsqrt_err", 0.))
        return self._sqrt

    def bsolve(self, x):
        if self.B is None:
            return x
        if self._solve is None:
            self._solve = self._polynomial("bsolve", -1.)
            self.solve_error = self.stats["bsolve_err"]
        self.solves += 1
        return self._solve(x)

    def op(self, x):
        self.matvecs += 1
        return self.bsolve(self.A @ x)

    def random(self, rng: Any, k: Optional[int] = None) -> np.ndarray:
        size = self.n if k is None else (self.n, k)
        source = rng._rng if hasattr(rng, "with_start") else rng
        v = (source.standard_normal(size) + 1j * source.standard_normal(size)) / np.sqrt(2.)
        return rng.with_start(v) if hasattr(rng, "with_start") else v

    def dot(self, X, Y):
        return X.conj().T @ Y

    def _mass_norm(self):
        if self._size is None:
            self._size = norm_estimate(self.B, self.random(np.random.default_rng([self.seed, 9])))
        return self._size

    def sqrt_bnorm(self, xBx, x, Bx):
        return complex_norm(xBx, x, Bx, self.n, self._mass_norm)

    def bnorm(self, x):
        Bx = self.bmul(x)
        return self.sqrt_bnorm(self.dot(x, Bx), x, Bx)

    def eigh(self, G, H=None):
        return sla.eigh(G, H)
