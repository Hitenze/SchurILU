"""Two-level solves using the transformed couplings of a partial ILU."""

import numpy as np
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend
from schurilu._operators import action, csr, native, permutation, vector


class TwoLevel:
    """Apply a partial ILU and a user-supplied solver for its Schur complement.

    The solver applies an approximate inverse to a vector. It may be a
    factorization with a solve method, a LinearOperator, or a callable.
    The factors and transformed couplings are shared across solvers.
    """

    def __init__(self, factors, solver, *, p=None, q=None):
        if factors.S is None or factors.E is None or factors.F is None:
            raise ValueError("a partial ILU with a Schur complement is required")
        self.factors = factors
        self.schur_solver = solver
        self._apply = action(solver)
        self.n = factors.n
        m = self.n - factors.nB
        if getattr(solver, "shape", (m, m)) != (m, m) or getattr(solver, "n", m) != m:
            raise ValueError(f"Schur solver must have shape ({m}, {m})")
        self.dtype = np.result_type(factors.dtype, getattr(solver, "dtype", factors.dtype))
        self.backend = factors.backend
        self.p = None if p is None else permutation(p, self.n)
        self.q = self.p if q is None else permutation(q, self.n, "q")

    def _native(self, dtype):
        f = self.factors
        inner = native(self.schur_solver, self.n - f.nB, dtype)
        block = ("schur", f._native(dtype), csr(f.E, dtype), csr(f.F, dtype), inner)
        return ("permute", self.p, self.q, block) if self.q is not None else block

    def solve(self, b):
        """Apply the block triangular solves in the original ordering."""
        b = vector(b, self.n)
        dtype = np.result_type(b.dtype, self.dtype)
        if self.backend == "cpp" and dtype in _backend._SUPPORTED:
            return _backend._core.apply(self._native(dtype), np.ascontiguousarray(b, dtype=dtype))

        f = self.factors
        k = f.nB
        rhs = b.astype(dtype, copy=False)
        if self.p is not None:
            rhs = rhs[self.p]
        z = f._forward_solve_block(rhs[:k], k)
        y = vector(self._apply(rhs[k:] - f.E @ z), self.n - k, "Schur solver output")
        if not np.isfinite(y).all():
            raise ValueError("Schur solver returned NaN or Inf")
        x = np.concatenate((f._backward_solve_block(z - f.F @ y, k), y))
        if self.q is None:
            return x
        out = np.empty_like(x)
        out[self.q] = x
        return out

    __call__ = solve

    def to_linear_operator(self):
        """Return the inverse action as a SciPy LinearOperator."""
        return LinearOperator((self.n, self.n), matvec=self.solve, dtype=self.dtype)
