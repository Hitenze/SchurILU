from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.sparse.linalg import LinearOperator, SuperLU

from schurilu import backend as _backend
from schurilu._operators import (
    action, apply_native, csr, described, native, native_solve, permutation, solve_columns, vector,
    vectors,
)


def _solves_by(owner, method):
    solve = getattr(owner, "solve", None)
    return callable(solve) and bool(solve == method)


@native_solve
class TwoLevel:

    def __init__(self, factors, solver, *, p=None, q=None):
        if factors.S is None or factors.E is None or factors.F is None:
            raise ValueError("a partial ILU with a Schur complement is required")
        self._solver = solver
        owner = getattr(solver, "__self__", None)
        if _solves_by(owner, solver):
            solver = owner
        self.factors = factors
        self.schur_solver = self._owner = solver
        action(solver)    # raises if it cannot be applied
        self.n = factors.n
        m = self.n - factors.nB
        if getattr(solver, "shape", (m, m)) != (m, m) or getattr(solver, "n", m) != m:
            raise ValueError(f"Schur solver must have shape ({m}, {m})")
        dtype = solver.L.dtype if isinstance(solver, SuperLU) else getattr(solver, "dtype", factors.dtype)
        self.dtype = np.result_type(factors.dtype, dtype)
        self.backend = factors.backend
        self.p = None if p is None else permutation(p, self.n)
        self.q = self.p if q is None else permutation(q, self.n, "q")

    def _inner(self):
        """The Schur solver. A given method G.solve stays the same if G.solve is replaced later."""
        owner, given = self.schur_solver, self._solver
        if owner is given or owner is not self._owner or _solves_by(owner, given):
            return owner
        return given

    def _native(self, dtype):
        f = self.factors
        inner = native(self._inner(), self.n - f.nB, dtype)
        # A two-level solve does not go through the complete solves of the factors.
        ignore = ("solve", "__call__", "_solve_compiled", "_compiled_factors")
        block = ("schur", described(f, dtype, ignore), csr(f.E, dtype), csr(f.F, dtype), inner)
        return ("permute", self.p, self.q, block) if self.q is not None else block

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        b = vectors(b, self.n)
        dtype = np.result_type(b.dtype, self.dtype)
        if self.backend == "cpp" and dtype in _backend._SUPPORTED:
            return apply_native(self._native(dtype), np.ascontiguousarray(b, dtype=dtype))

        if b.ndim == 2:
            return solve_columns(self.solve, b, dtype)
        f = self.factors
        k = f.nB
        rhs = b.astype(dtype, copy=False)
        if self.p is not None:
            rhs = rhs[self.p]
        z = rhs[:k].copy()
        f._forward(z)
        y = vector(action(self._inner())(rhs[k:] - f.E @ z), self.n - k, "Schur solver output")
        if not np.isfinite(y).all():
            raise ValueError("Schur solver returned NaN or Inf")
        if np.iscomplexobj(y) and dtype.kind != "c":
            raise TypeError("Schur solver returned complex values in a real solve; use a complex LinearOperator")
        x = np.concatenate((z - f.F @ y, y))
        f._backward(x)
        if self.q is None:
            return x
        out = np.empty_like(x)
        out[self.q] = x
        return out

    __call__ = solve

    def to_linear_operator(self) -> LinearOperator:
        return LinearOperator((self.n, self.n), matvec=self.solve, dtype=self.dtype)
