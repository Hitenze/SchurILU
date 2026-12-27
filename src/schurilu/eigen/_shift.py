# SPDX-License-Identifier: LGPL-2.1-only
"""Checked applications of (A - z M)^{-1} on symmetric and Hermitian pencils."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from schurilu.eigen._params import check_positive


def shift_options(method: str, solve_shift: Any, shift_tol: Optional[float]) -> Optional[float]:
    """Choose checked solves for an explicit tolerance or a supplied solver."""
    if solve_shift is None and shift_tol is None:
        return None
    if not method.startswith("R"):
        raise ValueError("solve_shift and shift_tol require a rational filter")
    if solve_shift is not None and not callable(solve_shift):
        raise TypeError("solve_shift must be a callable solve_shift(z, rhs)")
    return 1e-8 if shift_tol is None else check_positive(shift_tol, "shift_tol")


def _real_product(op: Any, X: np.ndarray) -> np.ndarray:
    """Apply a real-only operator to complex data without discarding a component."""
    if op is None:
        return X
    if np.iscomplexobj(X) and not sp.issparse(op) and np.dtype(op.dtype).kind != "c":
        real = np.array(op @ X.real, copy=True)
        return real + 1j * (op @ X.imag)
    return np.array(op @ X, copy=True)


class ShiftSolver:
    """LU factors scoped to a filter or an application-supplied solve.

    Every call verifies the original shifted equation for each column.
    Layouts pass local right hand sides and reduce the norms collectively.
    """

    def __init__(self, A: Any, M: Any, callback: Any, tol: float, layout: Any = None):
        if callback is None and (not sp.issparse(A) or (M is not None and not sp.issparse(M))):
            raise ValueError("solve_shift is required for a matrix-free shifted system")
        if callback is not None and not callable(callback):
            raise TypeError("solve_shift must be a callable solve_shift(z, rhs)")
        self.A, self.M, self.callback, self.layout = A, M, callback, layout
        self.hermitian = np.dtype(A.dtype).kind == "c"
        self.tol = check_positive(tol, "shift_tol")
        self.records: Dict[complex, Dict[str, Any]] = {}
        self._factors: Dict[complex, Any] = {}
        # Row sums bound the 2-norm of a Hermitian matrix.
        self._size = None if callback is not None else tuple(
            1. if X is None else float(np.max(np.asarray(abs(X).sum(axis=1)), initial=0.))
            for X in (A, M))

    def prepare(self, poles: np.ndarray) -> None:
        """Release any sparse factors from previous slices."""
        if self._factors:
            keep = set(poles)
            self._factors = {z: lu for z, lu in self._factors.items() if z in keep}

    def mass(self, X: np.ndarray) -> np.ndarray:
        return _real_product(self.M, X)

    def _apply(self, z: complex, B: np.ndarray, rec: Dict[str, Any]) -> np.ndarray:
        complex_rhs = self.hermitian or np.iscomplexobj(z) or np.iscomplexobj(B)
        dtype = np.complex128 if complex_rhs else np.float64
        rhs = np.array(B, dtype=dtype, copy=True, order="C")
        if self.callback is None:
            adjoint = self.hermitian and z not in self._factors and z.conjugate() in self._factors
            if not adjoint and z not in self._factors:
                M = self.M if self.M is not None else sp.eye(self.A.shape[0], format="csr")
                try:
                    self._factors[z] = splu((self.A - z * M).tocsc())
                except RuntimeError as exc:
                    raise ValueError(f"could not factor A - z M at z={z}: {exc}") from exc
                rec["factorizations"] += 1
            if adjoint:
                # A - conj(z) M is the adjoint of A - z M.
                sol = self._factors[z.conjugate()].solve(rhs, trans="H")
                rec["adjoint_of"] = z.conjugate()
            else:
                sol = self._factors[z].solve(rhs)
        else:
            sol = self.callback(z, rhs)
        X = np.asarray(sol)
        if X.shape != B.shape or X.dtype.kind not in "iufc":
            raise ValueError(f"solve_shift must return a numeric array of shape {B.shape}")
        if not complex_rhs and np.iscomplexobj(X):
            if np.any(X.imag != 0):
                raise ValueError("solve_shift must return real values at a real shift")
            X = X.real
        X = np.array(X, dtype=dtype, copy=True)
        if not np.all(np.isfinite(X)):
            raise ValueError(f"solve_shift returned non-finite values at z={z}")
        return X

    def _norms(self, X: np.ndarray) -> np.ndarray:
        block = np.abs(X[:, None] if X.ndim == 1 else X)
        if self.layout is not None:
            return self.layout.column_norms(block)
        return np.hypot.reduce(block, axis=0)

    def solve(self, z: complex, B: np.ndarray) -> np.ndarray:
        # A previous mass callback may have returned a borrowed workspace
        # which the residual calculation below will reuse.
        B = np.array(B, copy=True)
        rec = self.records.setdefault(z, dict(shift=z, solves=0, factorizations=0,
                                              max_relative_residual=0.))
        if self.layout is None:
            X = self._apply(z, B, rec)
        else:
            X = self.layout.checked("solve_shift", self._apply, z, B, rec)
        R = _real_product(self.A, X) - z * self.mass(X) - B
        num, den = self._norms(R), self._norms(B)
        # Use the absolute residual on a zero right hand side.
        den = np.where(den > 0, den, 1.)
        rel = num / den
        limit = self.tol * den
        if self._size is not None:
            # Close to an eigenvalue the solution is large. A backward stable
            # factorization then cannot reduce the residual below this size.
            limit = limit + (128 * np.finfo(float).eps * (self._size[0] + abs(z) * self._size[1])
                             * self._norms(X))
        if not np.all(num <= limit) or not np.all(np.isfinite(den)):
            raise ValueError(f"solve_shift at z={z} failed the residual check "
                             f"({np.max(rel):.3g} > shift_tol={self.tol:.3g})")
        rec["solves"] += 1
        rec["max_relative_residual"] = max(rec["max_relative_residual"], float(np.max(rel)))
        return X

    def report(self) -> Dict[str, Any]:
        return dict(method="callback" if self.callback is not None else "sparse_lu",
                    tolerance=self.tol, shifts=list(self.records.values()))
