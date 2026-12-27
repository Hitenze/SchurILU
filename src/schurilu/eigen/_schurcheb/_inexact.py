# SPDX-License-Identifier: LGPL-2.1-only
"""Inexact interior solves for SchurCheb: ILU, alone or as a GMRES preconditioner.

Each product with the shifted Schur complement ``S(sigma)`` and each
eigenvector extension needs a solve with the block-diagonal interior matrix
``B - sigma MB``.  The default is an exact sparse LU.  For large subdomains
(3D problems) its fill can dominate memory; here the solve is replaced by

* ``interior_solver="ilu"``: GMRES preconditioned by a threshold ILU with
  column pivoting (``schurilu.ilutp``; ``B - sigma MB`` is indefinite), run to
  a relative residual ``interior_tol`` (default ``1e-12``), so ``S(sigma)`` is
  applied to about that accuracy;
* ``interior_tol=None``: one application of the ILU, no iteration (cheapest;
  ``S(sigma)`` is then only approximated, so accuracy depends on ``ilu_droptol``).

The final Rayleigh-Ritz step and residuals always use the exact pencil, so
eigenpairs returned are exact for the search space; inexact solves can only
make the search space, and hence the accuracy, worse.  Not in the original
Schurcheb (its interior solves are LU or MKL Pardiso, both exact).
Inexact Krylov solves inside eigensolvers: Y. Saad, *Numerical Methods for
Large Eigenvalue Problems*, 2nd ed., SIAM (2011), chapter 8; ILU and GMRES:
Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM (2003).
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu

from schurilu import backend as _backend
from schurilu.eigen._schurcheb._schur import ShiftedSchur, SplitLike
from schurilu.eigen._params import check_int, check_positive

__all__ = ["InexactShiftedSchur", "INTERIOR_SOLVERS"]

INTERIOR_SOLVERS = ("lu", "ilu")

_LO = np.sqrt(np.finfo(float).tiny)
_HI = np.sqrt(np.finfo(float).max)


def _ordinary_scale(data):
    # Column pivoting can leave explicit zeros in the strict upper triangle.
    mag = np.abs(data)
    return ((mag == 0.) | ((mag >= _LO) & (mag <= _HI))).all()


def _upper(matrix):
    # Both inputs are already upper triangular. Natural order, no pivoting
    # and no relaxed supernodes leave just the unit lower diagonal to add.
    # A single-column panel also avoids wide dense temporary buffers.
    factor = splu(matrix, permc_spec="NATURAL", diag_pivot_thresh=0., relax=1,
                  panel_size=1, options={"Equil": False})
    n = matrix.shape[0]
    order = np.arange(n)
    if (factor.nnz != matrix.nnz + n or not np.array_equal(factor.perm_r, order)
            or not np.array_equal(factor.perm_c, order)):
        raise ValueError("unexpected fill or permutation of a triangular factor")
    return factor


def _prepare_ilu(ilu):
    """Reuse two sparse triangular solves for one fixed Python ILUTP only."""
    n = ilu.n
    if (ilu.backend != "python" or not n or ilu.nB != n
            or ilu.n_pivot_replaced or ilu.dtype != np.float64
            or max(ilu.L.nnz, ilu.U.nnz) + 2 * n > np.iinfo(np.intc).max):
        return ilu

    try:
        # Stay with multiplication by stored inverse pivots near the limits
        # of double precision. Forming the reciprocal again can overflow.
        arrays = (ilu.D, ilu.L.data, ilu.U.data)
        if np.any(ilu.D == 0.) or not all(_ordinary_scale(v) for v in arrays):
            return ilu

        # Complete one triangle at a time to limit peak storage. Never form
        # L @ U or refactor the original shifted matrix.
        with np.errstate(all="ignore"):
            upper = ilu.U.tocsc() + diags(1. / ilu.D, format="csc")
            threshold = np.sqrt(np.finfo(float).eps)
            # max |T_ij| times max |1 / T_ii| is a lower bound on cond_inf(T).
            if max(np.max(np.abs(ilu.L.data), initial=1.),
                   np.max(np.abs(upper.data)) * np.max(np.abs(ilu.D))) > 1. / threshold:
                return ilu
            # Also check an irregular known solution for loss of accuracy
            # through substitution, even when individual entries are modest.
            probe = np.sin(np.arange(n) + .5)
            rhs = upper @ probe
            u = _upper(upper)
            del upper
            lower_t = ilu.L.T + eye(n, format="csc")
            rhs = lower_t.T @ rhs
            lt = _upper(lower_t)
            trial = u.solve(lt.solve(rhs, trans="T"))
            if not np.all(np.abs(trial - probe) <= threshold):
                return ilu
    except (RuntimeError, ValueError, OverflowError, MemoryError):
        # Preparing the optional cache must not prevent reference solves.
        return ilu

    def apply(b):
        if not _ordinary_scale(b):
            return ilu.solve(b)
        try:
            z = u.solve(lt.solve(b, trans="T"))
        except (RuntimeError, MemoryError):
            return ilu.solve(b)
        if not np.isfinite(z).all():
            return ilu.solve(b)
        # ILUTP factors the columns in pivoted order. Undo just that
        # permutation after solving both triangular systems.
        return z[ilu.iperm]

    return apply


def interior_options(solver, tol, maxiter, restart, droptol, fill):
    """Validate identical per-right-hand-side budgets on both solver paths."""
    if solver not in INTERIOR_SOLVERS:
        raise ValueError(f"interior_solver must be one of {INTERIOR_SOLVERS}")
    return dict(solver=solver, tol=None if tol is None else check_positive(tol, "interior_tol"),
                maxiter=check_int(maxiter, "interior_maxiter", 1),
                restart=check_int(restart, "interior_restart", 1),
                droptol=check_positive(droptol, "ilu_droptol"),
                lfil=check_int(fill, "ilu_fill", 1))


class InexactShiftedSchur(ShiftedSchur):
    """``S(sigma)`` with ILU(-preconditioned GMRES) interior solves.  See the module docstring."""

    def __init__(self, split: SplitLike, sigma: float, backend: Optional[str] = None, *,
                 tol: Optional[float] = 1e-12, droptol: float = 1e-2, lfil: int = 100,
                 permtol: float = 0.1, maxiter: int = 500, restart: int = 50):
        import schurilu

        self.sigma = float(sigma)
        self.backend = _backend._resolve(backend)
        Bs = split.structure.interior(split, self.sigma)
        if np.any(Bs.data == 0):
            # ILUTP's dropping thresholds use the stored row lengths.
            Bs = Bs.copy()
            Bs.eliminate_zeros()
        self.Bs = Bs
        self.Fs = split.structure.F.at(self.sigma)
        self.FsT = split.structure.Ft.at(self.sigma)
        self.Cs = split.structure.C.at(self.sigma)
        self.n = self.Cs.shape[0]
        self.lu = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.ilu = schurilu.ilutp(Bs, droptol=droptol, lfil=lfil, permtol=permtol,
                                      backend=self.backend)
        split.structure.factorizations += 1
        if self.ilu.n_pivot_replaced:
            warnings.warn(f"ILU of B - sigma*MB at sigma = {self.sigma:g} replaced "
                          f"{self.ilu.n_pivot_replaced} zero pivots; lower ilu_droptol",
                          RuntimeWarning, stacklevel=3)
        self.tol = tol
        self._precondition = _prepare_ilu(self.ilu)
        self.maxiter, self.restart = int(maxiter), int(restart)
        self.matvecs = 0
        self.stats: Dict[str, Any] = dict(solves=0, iterations=0, failures=0,
                                          ilu_nnz=int(self.ilu.L.nnz + self.ilu.U.nnz
                                                      + self.ilu.n))

    def _solve1(self, b: np.ndarray) -> np.ndarray:
        import schurilu

        self.stats["solves"] += 1
        if self.tol is None:
            return np.asarray(self._precondition(b), dtype=np.float64)
        nb = float(np.linalg.norm(b))
        if nb == 0.0:
            return np.zeros_like(b)
        its = [0]

        def count(_r: float) -> None:
            its[0] += 1

        x, info = schurilu.fgmres(self.Bs, b, M=self._precondition, tol=self.tol, maxiter=self.maxiter,
                                  restart=self.restart, callback=count, backend=self.backend)
        self.stats["iterations"] += its[0]
        if info != 0:
            self.stats["failures"] += 1
        return np.asarray(x, dtype=np.float64)

    def solve_B(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            return self._solve1(X)
        Y = np.empty_like(X)
        for j in range(X.shape[1]):
            Y[:, j] = self._solve1(np.ascontiguousarray(X[:, j]))
        return Y


def make_shifted(split: SplitLike, sigma: float, backend: Optional[str],
                 opts: Optional[Dict[str, Any]]) -> ShiftedSchur:
    """``S(sigma)`` with the interior solver chosen by ``opts`` (``None`` = exact LU)."""
    if not opts or opts.get("solver", "lu") == "lu":
        return ShiftedSchur(split, sigma, backend)
    return InexactShiftedSchur(split, sigma, backend, tol=opts.get("tol", 1e-12),
                               maxiter=opts.get("maxiter", 500), restart=opts.get("restart", 50),
                               droptol=opts.get("droptol", 1e-2), lfil=opts.get("lfil", 100))
