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

from schurilu._operators import scale_power2
from schurilu.eigen._params import component_maximum

EPS = np.finfo(np.float64).eps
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


def explicit(X: Any) -> bool:
    """Whether the entries of ``X`` are known."""
    return sp.issparse(X) or isinstance(X, np.ndarray) or getattr(X, "explicit", False)


def norm_estimate(product, x, norms=column_norms):
    """Euclidean norm of a matrix from below, by a few power steps."""
    size, norm = 0., norms(x[:, None])[0]
    for _ in range(10):
        x = product(x / norm)
        norm = float(norms(x[:, None])[0])
        size = max(size, norm)
        if not norm or not np.isfinite(norm):
            break
    return size


class NotPositiveDefiniteError(ValueError):
    """``B`` (the mass matrix ``M``) turned out not to be positive definite."""


def bnorm_from(xBx: float, x: np.ndarray, Bx: np.ndarray, norms: Callable) -> float:
    """``sqrt(x^T B x)``; rounding-level negative values count as 0.

    A clearly negative ``x^T B x`` proves that ``B`` is not positive definite
    (an SPD ``B`` is required), and raises instead of being cut to 0.
    """
    if xBx >= 0.0:
        return float(np.sqrt(xBx))
    if xBx < -NEG_TOL * float(np.prod(norms(np.column_stack([x, Bx])))):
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
        raise ValueError("B (the matrix M) is singular, an SPD M is required") from exc


class Pencil:
    """What the estimates and solvers need from ``(A, B)``. ``op`` applies ``B^{-1} A``."""

    dtype: Any = np.dtype(np.float64)
    A: Any
    B: Any
    n: int
    matrix_free: bool
    # Whether op() takes a block of real vectors.
    blocks = False
    matvecs = 0
    solves = 0
    # Backend of the Chebyshev kernel, None for the current default.
    backend: Optional[str] = None
    # Relative error of a polynomial or callback for B^{-1}, or of an ill-conditioned factorization.
    solve_error = 0.
    # Whether it comes from a factorization. The errors of the eigenvalues are then relative to the
    # spectral radius and not to each eigenvalue.
    rounding = False
    # Whether ``inv_sqrt`` is a polynomial that misses parts of the spectrum of B.
    rough_sqrt = False
    # The caller's residual is D^{-1} times the residual of (D A D, D B D).
    residual_scale: Optional[np.ndarray] = None
    # Other groups of processes that take a part of the work, see _rows.Groups.
    groups: Any = None
    # The RowLayout of vectors distributed by rows, see _rows.RowPencil. The methods below hide it.
    rows: Any = None

    @property
    def nloc(self) -> int:
        """Rows of a vector on this process."""
        return self.n

    def total(self, x: Any) -> Any:
        """Sum over the processes."""
        return x

    def small(self, f: Callable, *args: Any, **options: Any) -> Any:
        """``f`` of small arrays that all processes have, with the same result on all."""
        return f(*args, **options)

    def inner(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """``x^H y`` for each pair of columns."""
        return self.total(np.einsum("ij,ij->j", X.conj(), Y))

    def norms(self, X: np.ndarray) -> np.ndarray:
        """Euclidean norm of each column."""
        return column_norms(X)

    def peak(self, X: np.ndarray, axis: Optional[int] = None) -> Any:
        return component_maximum(X, axis=axis)

    def first(self, f: Callable) -> Any:
        """``f()``. All groups of processes take the result of the first one."""
        return f() if self.groups is None else self.groups.share([()], lambda _: f())[0]

    def probes(self, f: Callable, count: int, width: int, rng: np.random.Generator) -> list:
        """``f`` of each list of at most ``width`` random vectors, ``count`` vectors in all."""
        def draw(i: int) -> list:
            return [self.random(rng) for _ in range(min(width, count - i))]

        starts = range(0, count, width)
        if self.groups is None:
            return [f(draw(i)) for i in starts]
        return self.groups.share([draw(i) for i in starts], f)

    @property
    def inv_sqrt(self) -> Optional[Callable]:
        """``W`` with ``W W^H = B^{-1}``, or ``None`` for the standard problem."""
        raise NotImplementedError

    def op(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def solve(self, x: np.ndarray) -> np.ndarray:
        """``B^{-1} x``."""
        raise NotImplementedError

    def bmul(self, x: np.ndarray) -> np.ndarray:
        return x if self.B is None else self.B @ x

    def dot(self, X: np.ndarray, Y: np.ndarray) -> Any:
        """``X^T Y`` (a float for two vectors)."""
        r = X.T @ Y
        return float(r) if np.ndim(r) == 0 else r

    def sqrt_bnorm(self, xBx: float, x: np.ndarray, Bx: np.ndarray) -> float:
        return bnorm_from(xBx, x, Bx, self.norms)

    def random(self, rng: np.random.Generator, k: Optional[int] = None) -> np.ndarray:
        """A Gaussian vector or ``n x k`` block."""
        return rng.standard_normal(self.n if k is None else (self.n, k))

    def residual_norms(self, R: np.ndarray) -> np.ndarray:
        return self.norms(R if self.residual_scale is None else R * self.residual_scale[:, None])

    def dense_ends(self) -> Tuple[Tuple[float, float], np.ndarray]:
        """Both extreme eigenpairs of an explicit pencil by a dense solve."""
        w, X = sla.eigh(self.A.toarray(), None if self.B is None else self.B.toarray())
        return (float(w[0]), float(w[-1])), X[:, [0, -1]]


def borth(Q: np.ndarray, BQ: np.ndarray, x: np.ndarray, pencil: Pencil,
          scaled: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Gram-Schmidt of ``x`` against B-orthonormal ``Q`` (``BQ = B Q``).

    The last two columns come first. In a Lanczos process they hold almost all that is
    removed, and one pass over ``Q`` is then enough.

    Repeats a pass that removes more than about a third of the vector. The norm
    is 0 if every pass does, so ``x`` depends on ``Q``. Whether the remainder is
    small compared with ``x`` does not matter.

    Returns ``(x, Bx, coefficients, norm_before, norm_after)`` (B norms).
    """
    Bx = pencil.bmul(x)
    with np.errstate(over="ignore", invalid="ignore"):
        q = pencil.dot(x, Bx)
    if not (SQUARES[0] < abs(q) < SQUARES[1] or scaled):
        # Squares of a vector in extreme units leave the floating point range.
        peak = float(pencil.peak(x))
        if 0. < peak < np.inf:
            e = int(np.frexp(peak)[1])
            x, Bx, h, before, after = borth(Q, BQ, scale_power2(x, -e), pencil, True)
            return (scale_power2(x, e), scale_power2(Bx, e), scale_power2(h, e),
                    float(np.ldexp(before, e)), float(np.ldexp(after, e)))
    nrm0 = nrm = pencil.sqrt_bnorm(q, x, Bx)
    h = np.zeros(Q.shape[1], dtype=pencil.dtype)
    if not h.size:
        return x, Bx, h, nrm0, nrm
    last_two, whole = slice(-2, None), slice(None)
    for part in [last_two] * (h.size > 2) + [whole] * 5:
        c = np.atleast_1d(pencil.dot(BQ[:, part], x))
        x = x - Q[:, part] @ c
        h[part] += c
        Bx = pencil.bmul(x)
        last, nrm = nrm, pencil.sqrt_bnorm(pencil.dot(x, Bx), x, Bx)
        if part is whole and nrm > REORTH_TOL * last:
            return x, Bx, h, nrm0, nrm
    return x, Bx, h, nrm0, 0.


def _unit(pencil: Pencil, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``x`` with ``x^H B x = 1`` and ``B x``."""
    Bx = pencil.bmul(x)
    nrm = pencil.sqrt_bnorm(pencil.dot(x, Bx), x, Bx)
    if not (np.isfinite(nrm) and nrm > 0):
        raise ValueError("M must be positive definite and finite")
    return x / nrm, Bx / nrm


def random_bunit(pencil: Pencil, rng: np.random.Generator,
                 W: Optional[Callable] = None,
                 light: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """A random vector ``x``, or ``W x``, with ``x^H B x = 1``, and ``B x``.

    A Gaussian vector has hardly any components of small mass and ``B^{-1}`` times it
    hardly any others. ``light`` adds both.
    """
    x = pencil.random(rng)
    if W is not None:
        x = W(x)
    elif light and pencil.B is not None:
        return _unit(pencil, _unit(pencil, x)[0] + _unit(pencil, pencil.solve(x))[0])
    return _unit(pencil, x)


def random_start(pencil: Pencil, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """A random ``x`` with ``x^H B x = 1`` and similar components along all eigenvectors.

    These are Gaussian for ``W g`` with ``W W^H = B^{-1}``. The small second part keeps the
    components of the largest and smallest masses if ``W`` is a polynomial with small errors
    there. With large errors only that part is used.
    """
    x, Bx = random_bunit(pencil, rng, light=True)
    W = pencil.inv_sqrt
    if W is None or pencil.rough_sqrt:
        return x, Bx
    return _unit(pencil, random_bunit(pencil, rng, W)[0] + .1 * x)


def random_direction(pencil: Pencil, rng: np.random.Generator, Q: np.ndarray,
                     BQ: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A random B-unit vector that is B-orthogonal to ``Q``, and ``B`` times it."""
    for _ in range(5):
        x, Bx, _, before, after = borth(Q, BQ, random_start(pencil, rng)[0], pencil)
        if after > 1e-10 * before:
            return x / after, Bx / after
    raise RuntimeError("could not find a direction outside the basis")
