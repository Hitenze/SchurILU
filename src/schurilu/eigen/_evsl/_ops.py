# SPDX-License-Identifier: LGPL-2.1-only
"""The pencil ``(A, B)`` seen as the operator ``B^{-1} A`` with the B inner product.

For the standard problem ``B = I`` and every B product is skipped.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from scipy.sparse.linalg import splu

from schurilu import backend as _backend
from schurilu._operators import scale_power2
from schurilu.eigen._kernels import csr_matvec
from schurilu.eigen._params import component_maximum

EPS = float(np.finfo(np.float64).eps)
# ``x^T B x`` below ``-NEG_TOL * |x| |Bx|`` is not rounding: B is not positive definite.
NEG_TOL = 1e-10
REORTH_TOL = 1. / np.sqrt(2.)
SQUARES = 1e-200, 1e250  # range of a squared norm without lost digits


def column_norms(R: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(R, axis=0)
    if np.all((np.sqrt(SQUARES[0]) < norms) & (norms < np.sqrt(SQUARES[1]))):
        return norms
    peaks = component_maximum(R, axis=0)
    e = np.frexp(np.where(np.isfinite(peaks), peaks, 0.))[1]
    return np.ldexp(np.linalg.norm(scale_power2(R, -e), axis=0), e)


def small_tridiagonal(d: np.ndarray, e: np.ndarray, eigvals_only: bool = False) -> Any:
    try:
        return sla.eigh_tridiagonal(d, e, eigvals_only=eigvals_only)
    except np.linalg.LinAlgError:
        # MRRR in some LAPACK versions fails for many equal eigenvalues.
        return sla.eigh_tridiagonal(d, e, eigvals_only=eigvals_only, lapack_driver="stev")


class NotPositiveDefiniteError(ValueError):
    """``B`` (the mass matrix ``M``) turned out not to be positive definite."""


def bnorm_from(xBx: float, x: np.ndarray, Bx: np.ndarray) -> float:
    """``sqrt(x^T B x)``; rounding-level negative values count as 0.

    A clearly negative ``x^T B x`` proves that ``B`` is not positive definite
    (EVSL needs an SPD ``B``), and raises instead of being cut to 0.
    """
    if xBx >= 0.0:
        return float(np.sqrt(xBx))
    if xBx < -NEG_TOL * float(np.linalg.norm(x)) * float(np.linalg.norm(Bx)):
        raise NotPositiveDefiniteError(
            f"B (the matrix M) is not positive definite: x^T B x = {xBx:.3g} < 0")
    return 0.0


def symmetric_lu(B: sp.spmatrix):
    return splu(B.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                options=dict(SymmetricMode=True))


def _factor_spd(B: sp.csr_matrix):
    """Sparse LU of an SPD matrix, ordered for symmetric matrices.

    For SPD ``B`` no pivoting is needed, so SuperLU's symmetric mode with a
    minimum-degree ordering of ``B + B^T`` keeps far less fill than its
    default column ordering (EVSL's B.mtx: 1.2M instead of 3.4M nonzeros,
    solves 2.4x faster).  The factor is checked on a random right-hand side;
    if it is not accurate (``B`` not SPD enough), the default pivoting LU is used.
    """
    try:
        lu = symmetric_lu(B)
        if np.array_equal(lu.perm_r, lu.perm_c):
            # Symmetric permutation, no pivoting: B = L U with U = D L^T, and
            # the pivots D are positive exactly when B is positive definite.
            piv = lu.U.diagonal().real
            if np.any(piv <= 0):
                raise NotPositiveDefiniteError(
                    "B (the matrix M) is not positive definite: its LDL^T factorization "
                    f"has {int(np.sum(piv <= 0))} non-positive pivot(s)")
        x = np.random.default_rng(12345).standard_normal(B.shape[0])
        r = np.linalg.norm(B @ lu.solve(x) - x)
        if np.isfinite(r) and r <= 1e-10 * np.linalg.norm(x):
            return lu
    except RuntimeError:
        pass
    try:
        return splu(B.tocsc())
    except RuntimeError as exc:
        raise ValueError("B is singular; EVSL needs an SPD B") from exc


class Pencil:
    shift_solver: Any = None
    dtype: Any = np.dtype(np.float64)
    # Relative error of a polynomial or callback for B^{-1}.
    solve_error = 0.
    # Original residual = D^{-1} times the residual of (D A D, D B D).
    residual_scale: Optional[np.ndarray] = None

    def __init__(self, A: sp.csr_matrix, B: Optional[sp.csr_matrix] = None,
                 backend: Optional[str] = None):
        self.A = A.tocsr()
        self._kpm_blocks = True
        self.backend = _backend._resolve(backend)
        self.B = None if B is None else B.tocsr()
        self.n = A.shape[0]
        self._lu = None
        if self.B is not None:
            self._lu = _factor_spd(self.B)
        self.matvecs = 0
        self.solves = 0

    @property
    def generalized(self) -> bool:
        return self.B is not None

    def op(self, x: np.ndarray) -> np.ndarray:
        """``B^{-1} A x``."""
        self.matvecs += 1
        y = csr_matvec(self.A, x, self.backend)
        if self._lu is None:
            return y
        self.solves += 1
        return self._lu.solve(y)

    def bmul(self, x: np.ndarray) -> np.ndarray:
        return x if self.B is None else self.B @ x

    def bsolve(self, x: np.ndarray) -> np.ndarray:
        if self._lu is None:
            return x
        self.solves += 1
        return self._lu.solve(x)

    def bnorm(self, x: np.ndarray) -> float:
        Bx = self.bmul(x)
        return bnorm_from(float(x @ Bx), x, Bx)

    # -- what the solvers need beyond products (the parallel DPencil provides
    # the same with global sums; this class is the one-process case) --------
    @property
    def nloc(self) -> int:
        return self.n

    def dot(self, X: np.ndarray, Y: np.ndarray) -> Any:
        """``X^T Y`` (a float for two vectors)."""
        r = X.T @ Y
        return float(r) if np.ndim(r) == 0 else r

    def sqrt_bnorm(self, xBx: float, x: np.ndarray, Bx: np.ndarray) -> float:
        return bnorm_from(xBx, x, Bx)

    def colnorms(self, R: np.ndarray) -> np.ndarray:
        if self.residual_scale is not None:
            R = R * self.residual_scale[:, None]
        return column_norms(R)

    def peak(self, x: np.ndarray) -> float:
        return float(component_maximum(x))

    def eigh(self, G: np.ndarray, H: Optional[np.ndarray] = None) -> Any:
        """Symmetric (``H=None``) or symmetric-definite small dense eigenproblem."""
        return np.linalg.eigh(G) if H is None else sla.eigh(G, H)

    def eigh_tridiagonal(self, d: np.ndarray, e: np.ndarray, eigvals_only: bool = False) -> Any:
        return small_tridiagonal(d, e, eigvals_only)

    def random(self, rng: Any, k: Optional[int] = None) -> np.ndarray:
        """A Gaussian vector, or ``n x k`` block."""
        return rng.standard_normal(self.n if k is None else (self.n, k))

    def apply_filter(self, f: Any, X: np.ndarray) -> np.ndarray:
        return f.apply(self, X)

    def dense(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """``(A, B)`` as dense arrays (``B`` is ``None`` for the standard problem); small n only."""
        return self.A.toarray(), (None if self.B is None else self.B.toarray())

    def dense_ends(self) -> Tuple[Tuple[float, float], np.ndarray]:
        """Both extreme eigenpairs by a dense solve (small n only)."""
        w, X = sla.eigh(*self.dense())
        return (float(w[0]), float(w[-1])), X[:, [0, -1]]


def borth(Q: np.ndarray, BQ: np.ndarray, x: np.ndarray, pencil: Any,
          scaled: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Gram-Schmidt of ``x`` against B-orthonormal ``Q`` (``BQ = B Q``).

    Repeats a pass that removes more than about a third of the vector. The norm
    is 0 if every pass does, so ``x`` depends on ``Q``. Whether the remainder is
    small compared with ``x`` does not matter.

    Returns ``(x, Bx, coefficients, norm_before, norm_after)`` (B norms).
    Works on any pencil with ``bmul``, ``dot`` and ``sqrt_bnorm`` (sequential
    or row-distributed vectors).
    """
    Bx = pencil.bmul(x)
    with np.errstate(over="ignore", invalid="ignore"):
        q = pencil.dot(x, Bx)
    if not (SQUARES[0] < abs(q) < SQUARES[1] or scaled):
        # Squares of a vector in extreme units leave the floating point range.
        peak = pencil.peak(x)
        if 0. < peak < np.inf:
            e = int(np.frexp(peak)[1])
            x, Bx, h, before, after = borth(Q, BQ, scale_power2(x, -e), pencil, True)
            return (scale_power2(x, e), scale_power2(Bx, e), scale_power2(h, e),
                    float(np.ldexp(before, e)), float(np.ldexp(after, e)))
    nrm0 = nrm = pencil.sqrt_bnorm(q, x, Bx)
    h = np.zeros(Q.shape[1], dtype=pencil.dtype)
    if not h.size:
        return x, Bx, h, nrm0, nrm
    for _ in range(5):
        c = np.atleast_1d(pencil.dot(BQ, x))
        x = x - Q @ c
        h += c
        Bx = pencil.bmul(x)
        last, nrm = nrm, pencil.sqrt_bnorm(pencil.dot(x, Bx), x, Bx)
        if nrm > REORTH_TOL * last:
            return x, Bx, h, nrm0, nrm
    return x, Bx, h, nrm0, 0.


def random_bunit(pencil: Any, rng: Any, Q: Optional[np.ndarray] = None,
                 BQ: Optional[np.ndarray] = None, W: Optional[Callable] = None,
                 light: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """A random B-unit vector, B-orthogonal to ``Q`` when given, or ``W`` times one.

    A Gaussian vector has hardly any components of small mass and ``B^{-1}`` times it
    hardly any others. ``light`` adds both.
    """
    def unit(x):
        Bx = pencil.bmul(x)
        return x / pencil.sqrt_bnorm(pencil.dot(x, Bx), x, Bx)

    for _ in range(5):
        x = pencil.random(rng)
        if W is not None:
            x = W(x)
        elif light and pencil.B is not None:
            x = unit(x) + unit(pencil.bsolve(x))
        if Q is not None and Q.shape[1]:
            x, Bx, _, before, nrm = borth(Q, pencil.bmul(Q) if BQ is None else BQ, x, pencil)
        else:
            Bx = pencil.bmul(x)
            before = nrm = pencil.sqrt_bnorm(pencil.dot(x, Bx), x, Bx)
        # Dependence is measured relative to the original B-norm. Scaling
        # A and B together leaves the available directions unchanged.
        if np.isfinite(nrm) and nrm > 1e-10 * before:
            return x / nrm, Bx / nrm
    raise RuntimeError("could not find a new direction (the space is exhausted)")
