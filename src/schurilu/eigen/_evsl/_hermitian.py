# SPDX-License-Identifier: LGPL-2.1-only
"""Complex Hermitian EVSL pencil in its original mass inner product."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from schurilu.eigen._evsl._dos import lanczos_bounds
from schurilu.eigen._evsl._mass import _interpolate, _mass_options, apply_series
from schurilu.eigen._evsl._operators import _columnwise
from schurilu.eigen._evsl._ops import NEG_TOL, NotPositiveDefiniteError, Pencil, _factor_spd


def complex_norm(q, x, Bx, layout=None):
    """Accept only roundoff-size violations of a real nonnegative xᴴ M x."""
    if not np.isfinite(q):
        raise ValueError("nonfinite mass inner product")
    if q.real < 0 or abs(q.imag) > NEG_TOL * q.real:
        norm = np.linalg.norm if layout is None else layout.norm
        floor = NEG_TOL * norm(x) * norm(Bx)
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
        self.stats: dict[str, Any] = {}
        if M is not None:
            self.bsolve_kind, sqrt = _mass_options(bsolve, bsqrt, not sp.issparse(M))
            if self.bsolve_kind == "lu":
                self._solve = _factor_spd(M).solve
            elif self.bsolve_kind == "user":
                self._solve = _columnwise(bsolve, hermitian=True)
            if sqrt == "user":
                self._sqrt = _columnwise(bsqrt, hermitian=True)

    def _polynomial(self, name, exponent):
        if "mass_bounds" not in self.stats:
            mass = HermitianPencil(self.B)
            rng = np.random.default_rng([self.seed, 8])
            lo, hi = lanczos_bounds(mass, rng=rng, tol=1e-10)
            if not (np.isfinite(lo) and np.isfinite(hi) and min(lo, hi) > 0):
                raise ValueError(f"M must be positive definite, estimated bounds [{lo:g}, {hi:g}]")
            self.stats.update(mass_bounds=(lo, hi), mass_bound_matvecs=mass.matvecs)
        lo, hi = self.stats["mass_bounds"]
        c, cc, dd, err = _interpolate(lo, hi, exponent, self._tol, self._cap)
        self.stats[name + "_deg"] = len(c) - 1
        self.stats[name + "_err"] = err
        return lambda x: apply_series(self.B, c, cc, dd, x)

    @property
    def inv_sqrt(self):
        if self.B is not None and self._sqrt is None:
            self._sqrt = self._polynomial("bsqrt", -0.5)
        return self._sqrt

    def bsolve(self, x):
        if self.B is None:
            return x
        if self._solve is None:
            self._solve = self._polynomial("bsolve", -1.)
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

    def sqrt_bnorm(self, xBx, x, Bx):
        return complex_norm(xBx, x, Bx)

    def bnorm(self, x):
        Bx = self.bmul(x)
        return complex_norm(self.dot(x, Bx), x, Bx)

    def eigh(self, G, H=None):
        return sla.eigh(G, H)
