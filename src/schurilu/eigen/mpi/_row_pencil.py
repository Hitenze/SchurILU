# SPDX-License-Identifier: LGPL-2.1-only
"""Distributed symmetric products, mass solves and layout-independent probes."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy.special import ndtri

from schurilu import backend as _backend
from schurilu.distributed import RowOperator
from schurilu.eigen._evsl._dos import lanczos_bounds
from schurilu.eigen._evsl._filter import RatFilter
from schurilu.eigen._evsl._hermitian import complex_norm, norm_estimate
from schurilu.eigen._evsl._lsrat import LSRatFilter
from schurilu.eigen._evsl._mass import (_mass_options, check_probe, factor_probe,
                                        mass_series, positive_bounds)
from schurilu.eigen._evsl._operators import _columnwise
from schurilu.eigen._evsl._ops import _factor_spd
from schurilu.eigen._params import check_int, check_positive
from schurilu.eigen._shift import ShiftSolver
from schurilu.eigen.mpi._evsl_comm import root_call
from schurilu.eigen.mpi._evsl_ops import DPencil, cheb_apply_dist
from schurilu.eigen.mpi._inputs import collective_hermitian, explicit_rows, input_layout, row_pencil
from schurilu.eigen.mpi._near import _RootShift


def _root_operation(layout, callback):
    # Explicit inputs retain the root matrix. Only this path gathers RHSs.
    def apply(x):
        rhs = layout.gather(x)
        y = root_call(layout.comm, lambda: callback(rhs))
        return layout.scatter(y)
    return apply


class RowPencil(DPencil):
    """Use DPencil's group reductions, with no copies of the global matrices."""

    matrix_free = True
    dist: Any
    A: Any
    B: Any

    def __init__(self, A: RowOperator, M: Optional[RowOperator], seed: int):
        self.layout = A.layout
        self.dist, self.comm, self.n = A.layout, A.layout.comm, A.layout.n
        self.A, self.B = A, M
        self.dtype = np.dtype(A.dtype)
        self._kpm_blocks = self.dtype.kind == "f" and M is None and A.has_matmat
        self.matvecs = self.solves = 0
        self.seed, self.backend = seed, "python"
        self.row_input = True
        self.residual_scale = None
        self.shift_solver = None
        self.bsolve_mode = "none"
        self._solve: Any = None
        self._sqrt: Any = None
        self._binv = None
        self._factor: Any = None
        self._exact = False
        self._size: Optional[float] = None
        self.stats: Dict[str, Any] = {}

    def setup_mass(self, root, bsolve, bsqrt, tol, cap):
        if self.B is None:
            return
        self.mass_tol, self.mass_cap = tol, cap
        if self.row_input:
            modes = self.layout.checked("mass options", _mass_options, bsolve, bsqrt, True)
            self.layout.require_same(modes, "mass options")
        else:
            modes = root_call(self.comm, lambda: _mass_options(bsolve, bsqrt, False))
            modes = self.comm.bcast(modes, root=0)
        self.bsolve_mode, sqrt_mode = modes
        self._kpm_blocks = (self.dtype.kind == "f" and self.A.has_matmat and
                            self.B.has_matmat and self.bsolve_mode != "user")
        if self.bsolve_mode == "lu":
            lu = root_call(self.comm, lambda: _factor_spd(root[1]))
            self._solve = _root_operation(self.layout, lambda x: lu.solve(x))
            self._factor = None if lu is None else (root[1], lu)
            self._exact = bool(self.comm.bcast(bsqrt is None, root=0))
        elif self.bsolve_mode == "user":
            self._solve = self._callback(bsolve)
        if sqrt_mode == "user":
            self._sqrt = self._callback(bsqrt)

    def setup_shift(self, root, solve_shift, shift_tol):
        """Row input solves collectively, explicit input solves on the leader."""
        tol = 1e-8 if shift_tol is None else shift_tol
        if self.row_input:
            self.shift_solver = self.layout.checked(
                "shifted solver", ShiftSolver, self.A, self.B, solve_shift, tol, self.layout)
        else:
            local = root_call(self.comm, lambda: ShiftSolver(root[0], root[1], solve_shift, tol))
            self.shift_solver = _RootShift(self.A, self.B, local)

    def _callback(self, func):
        if not self.row_input:
            return _root_operation(self.layout, _columnwise(func, hermitian=self.dtype.kind == "c"))
        # Column fallback validates, copies and exchanges failures before
        # another call. In particular a callback may reuse its work buffer.
        op = RowOperator(self.layout, func, dtype=self.dtype)
        return op.__matmul__

    def _polynomial(self, name, exponent, fallback=True):
        if "mass_bounds" not in self.stats:
            mass = RowPencil(self.B, None, self.seed)
            rng = np.random.default_rng([self.seed, 8])
            lo, hi = lanczos_bounds(mass, rng=rng, tol=1e-10)
            self.stats.update(mass_bounds=(lo, hi), mass_bound_matvecs=mass.matvecs)
        lo, hi = positive_bounds(self.stats["mass_bounds"], exponent)
        coeff = root_call(self.comm, lambda: mass_series(lo, hi, exponent, self.mass_tol,
                                                         self.mass_cap, fallback))
        series = self.comm.bcast(coeff, root=0)
        if series is None:
            return None
        c, cc, dd, err = series
        if name == "bsolve":
            self._binv = c, cc, dd
        self.stats[name + "_deg"] = len(c) - 1
        self.stats[name + "_err"] = err
        return lambda x: cheb_apply_dist(self.B, c, cc, dd, x)

    @property
    def inv_sqrt(self):
        if self.B is not None and self._sqrt is None:
            self._sqrt = self._polynomial("bsqrt", -0.5, not self._exact)
            if self._sqrt is None:
                probe = root_call(self.comm, lambda: factor_probe(*self._factor))
                if self.comm.bcast(probe is not None, root=0):
                    self._sqrt = _root_operation(self.layout, lambda g: probe(g))
            if self._sqrt is None:
                self._sqrt = self._polynomial("bsqrt", -0.5)
            check_probe(self.stats.get("bsqrt_err", 0.))
        return self._sqrt

    def bsolve(self, X: np.ndarray) -> np.ndarray:
        if self.B is None:
            return X
        self.solves += 1
        if self._solve is None:
            self._solve = self._polynomial("bsolve", -1.0)
        return self._solve(X)

    def apply_filter(self, f: Any, X: np.ndarray) -> np.ndarray:
        if isinstance(f, (RatFilter, LSRatFilter)):
            # The filter calls this pencil's collective shifted solve.
            pencil: Any = self
            return f.apply(pencil, X)
        return super().apply_filter(f, X)

    def dot(self, X, Y):
        if self.dtype.kind == "c":
            return self.layout.dot(X, Y)
        return super().dot(X, Y)

    def colnorms(self, R):
        if self.dtype.kind == "c":
            return self.layout.column_norms(R)
        return super().colnorms(R)

    def _mass_norm(self):
        if self._size is None:
            x = self.random(np.random.default_rng([self.seed, 9]))
            self._size = norm_estimate(self.B, x, self.layout.norm)
        return self._size

    def sqrt_bnorm(self, xBx, x, Bx):
        if self.dtype.kind == "c":
            return complex_norm(xBx, x, Bx, self.n, self._mass_norm, self.layout)
        return super().sqrt_bnorm(xBx, x, Bx)

    def random(self, rng: Any, k: Optional[int] = None) -> np.ndarray:
        """Inverse Gaussian CDF on skip-ahead uniforms for just the local rows."""
        def draw():
            u = self.layout.random(int(rng.integers(2 ** 63 - 1)), k)
            return ndtri(np.maximum(u, np.finfo(float).tiny))

        v = (draw() + 1j * draw()) / np.sqrt(2.) if self.dtype.kind == "c" else draw()
        return rng.with_start(v) if hasattr(rng, "with_start") else v


def make_pencil(A, M, comm, n, seed, backend, bsolve, bsqrt, bsolve_tol, bsolve_deg,
                hermitian=False):
    """Use a distributed operator as-is or scatter an explicit root pencil."""
    world, layout = input_layout(A, comm)
    hermitian = collective_hermitian(world, hermitian)
    rows = layout is not None
    if layout is not None:
        A, M = row_pencil(A, M, layout, hermitian=hermitian)
        root = None
    else:
        A, M, root = explicit_rows(A, M, world, hermitian=hermitian)
        layout = A.layout

    def validate():
        if layout.n == 0 or (n is not None and check_int(n, "n", 1) != layout.n):
            raise ValueError("n must match the nonempty operator shape")
        if backend is not None:
            _backend._resolve(backend)
        return (check_int(seed, "seed"), check_positive(bsolve_tol, "bsolve_tol"),
                check_int(bsolve_deg, "bsolve_deg", 1))

    options = layout.checked("pencil options", validate)
    layout.require_same(options, "pencil options")
    dp = RowPencil(A, M, options[0])
    dp.row_input = rows
    dp.setup_mass(root, bsolve, bsqrt, options[1], options[2])
    return dp, root
