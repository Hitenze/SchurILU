# SPDX-License-Identifier: LGPL-2.1-only
"""Shift-and-invert Lanczos for eigenpairs nearest a real shift."""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from schurilu._operators import scale_power2
from schurilu.eigen._accurate import AccurateResidual, shifted
from schurilu.eigen._evsl._operators import as_operator
from schurilu.eigen._hermitian import (check_products, complex_output, hermitian_mode,
                                       hermitian_pencil)
from schurilu.eigen._params import (check_int, check_positive, check_real, check_spd,
                                    component_maximum, residual_limits)
from schurilu.eigen._result import EigResult
from schurilu.eigen.linalg import trlan
from schurilu.krylov._vectors import require_serial

# Lanczos accepts an inverse Ritz value at this error relative to its magnitude.
INVERSE_TOL = 1e-12
# Rounding errors of the solves can keep the residuals above that. After this
# many cycles they are measured, and raise the tolerance up to a limit.
PATIENCE = 5
WORST_TOL = 1e-6
# Rows of very different size: the largest residual in a row relative to its size.
ROW_TOL = 1e-4
# Smaller inverse Ritz values, relative to the largest, wait for a search in the
# complement of the pairs already found.
DEFER = 1e-3
# The smallest square root of a mass, relative to the largest one, that a random vector
# takes into account. The squares of its entries must not overflow.
LIGHTEST = 1e-145
# Added to the diagonal next to an eigenvalue, in rounding errors of each row.
LEVELS = (0., 2., -2., 8., -8., 32., -32., 128.)
# Errors that move a distance from sigma by less than this part of it do not matter.
SAME = 1e-7
# A shift this many widths of the spectrum away needs more digits than INVERSE_TOL.
FAR = 1e4
# Further pairs to look at when these errors have moved the k-th one closer.
EXTRA = 31


class _SolveFailed(ValueError):
    """A solve with a large residual."""


class _ShiftedSolver:
    """Checked solves with A - sigma M, by an LU or by the caller's function."""

    def __init__(self, A, M, sigma, callback, tol):
        if callback is None and not (sp.issparse(A) and (M is None or sp.issparse(M))):
            raise ValueError("solve_shift is required for a matrix-free shifted system")
        if callback is not None and not callable(callback):
            raise TypeError("solve_shift must be a callable solve_shift(z, rhs)")
        self.A, self.M, self.sigma, self.callback, self.tol = A, M, sigma, callback, tol
        self.dtype = np.dtype(A.dtype)
        self.solves, self.worst = 0, 0.
        self.absolute, self.signs = {}, np.random.default_rng(0)
        # A diagonal added to A - sigma M, in rounding errors of its rows.
        self.errors, self.level, self.moved_by = 0., 0, 0.
        self.softest = 0.
        self.failure = ""
        self.explicit = sp.issparse(A) and (M is None or sp.issparse(M))
        if self.explicit:
            self.shifted, error = shifted(A, M, sigma)
            self.inexact = error / np.finfo(float).eps
            self.accurate: Optional[AccurateResidual] = None
            # The LU makes rounding errors in the rows of A - sigma M, which has some itself.
            self.sizes, self.weights, self.units, self.own = _row_sizes(
                A, M, sigma, self.shifted, error)
            self.rows = np.finfo(float).eps * self.sizes
            self.least = float(np.min(self.own[self.own > 0], initial=np.inf))
            self.width = 0.    # of the spectrum
            self.precise = True    # residuals in twice the precision
            self.least = self.least if np.isfinite(self.least) else 1.
            self.diagonals = (A.diagonal().real, np.ones(A.shape[0]) if M is None
                              else M.diagonal().real)
            # Relative to the largest one, without underflow of their squares.
            self.roots = np.sqrt(self.weights) / np.sqrt(np.max(self.weights))
            self.softest = float(np.min(self.units))
        if callback is None:
            if not self._factor():
                raise ValueError(f"could not factor A - sigma M at sigma={sigma}: "
                                 f"{self.failure}")

    def _factor(self):
        """Factor A - sigma M, away from an eigenvalue at sigma.

        There the matrix is singular, or the solves have no digits left for the
        other eigenvalues. A diagonal of a few rounding errors of each row moves
        the eigenvalue off sigma. Moving sigma instead would shift all
        eigenvalues by what the stiffest row needs.
        """
        S = self.shifted
        while self.level < len(LEVELS):
            self.errors = LEVELS[self.level]
            self.level += 1
            try:
                self.lu = _lu(S + sp.diags(self.errors * self.rows) if self.errors else S,
                              self.sizes)
            except (RuntimeError, la.LinAlgWarning) as exc:
                self.failure = str(exc)
                continue
            if self.errors or self._distance() > 8:
                return True
        return False

    def _distance(self):
        """Distance of the closest eigenvalue in rounding errors of its vector."""
        x = (self.signs.random(self.A.shape[0]) - .5).astype(self.dtype)
        ratio = 0.
        # A random vector may contain little of the eigenvector.
        for margin in (1e3 * np.sqrt(x.size), 1., 1.):
            x = np.array(self.lu(np.array(self.mass(x), dtype=self.dtype)))
            if not np.isfinite(x).all():
                return 0.
            x = scale_power2(x, -int(np.frexp(component_maximum(x))[1]))
            error = np.finfo(float).eps * self._absolute("shifted", x[:, None])[0]
            ratio = float(la.norm(self.residual(0., x)) / error)
            if ratio > 8 * margin:
                break
        return ratio

    def move(self):
        """Factor with larger errors in the rows."""
        return self.callback is None and self._factor()

    def rounding(self, U):
        """Rounding errors of (A - sigma M) u in units of eps."""
        if self.explicit:
            return np.maximum(self._absolute("shifted", U), self._absolute("inexact", U))
        return np.maximum(self._absolute("A", U), abs(self.sigma) * self._absolute("M", U))

    def difference(self, X, s=None):
        """(A - s M) X with s = sigma by default."""
        s = self.sigma if s is None else s
        if self.explicit and self.precise:
            if self.accurate is None:
                self.accurate = AccurateResidual(self.A, self.M)
            return self.accurate(X, s)
        return np.array(self.A @ X) - self.mass(X) * s

    def misfits(self, R, w, U):
        """Lengths of the residuals R, and how far these pass what the soft rows allow.

        In a vector that is small in the stiff rows, rounding errors there hide
        an error in the soft ones. Above one the pair is wrong.
        """
        lengths = _lengths(R)
        if not self.explicit:
            return lengths, np.zeros(R.shape[1])
        eps, distance = np.finfo(float).eps, np.abs(w - self.sigma)
        root = np.sqrt(self.weights)[:, None]
        R, size = R / root, _lengths(root * U)
        # Neither an offset next to sigma nor a far sigma is part of the size of a row.
        value = np.maximum(np.abs(w), self.least)
        # A shift that is as far as the spectrum is wide does not excuse an error in the
        # first three digits of a value.
        spacing = eps * np.minimum(distance, self.width)
        spacing = np.where(distance < .1 * self.width, spacing, np.minimum(spacing, 1e-3 * value))
        rows = np.minimum(self.units[:, None] + distance,
                          self.own[:, None] + np.abs(w) + 1e-8 * self.least + 2.5 * spacing / ROW_TOL)
        # A residual in a row changes the value by its square over the size of the row.
        # Rounding errors of the residual are another part.
        change = (_lengths(R / np.sqrt(rows)) / size)**2
        change += 4 * eps * (lengths + 4 * eps * self._absolute("A", U)) / _lengths(self.mass(U))
        value = 1e-6 * value + spacing
        return lengths, np.maximum(_lengths(R / rows) / size / ROW_TOL, change / value)

    def _absolute(self, matrix, U):
        """Norms of |A| |u| or |M| |u|."""
        return _lengths(self.products(matrix, U))

    def products(self, matrix, U):
        """|A| |u| or |M| |u|.

        A few huge entries set the norm of A. They only count where they meet
        entries of u that are not small, so that an error there shows.
        """
        X = getattr(self, matrix)
        if X is None:
            return np.abs(U)
        if not sp.issparse(X):
            # Random signs prevent cancellation in the rows of an operator.
            signs = self.signs.choice([-1., 1.], size=U.shape)
            return np.abs(np.array(X @ (signs * U)))
        if matrix not in self.absolute:
            self.absolute[matrix] = abs(X)
        return self.absolute[matrix] @ np.abs(U)

    def _backward_stable(self, x, error):
        return error <= 128 * np.finfo(float).eps * self.rounding(x[:, None])[0]

    def mass(self, X):
        return X if self.M is None else np.array(self.M @ X)

    def _once(self, b):
        rhs = np.array(b, dtype=self.dtype)
        self.solves += 1
        x = np.asarray(self.lu(rhs) if self.callback is None
                       else self.callback(self.sigma, rhs))
        if x.shape not in (b.shape, (b.size, 1)) or x.dtype.kind not in "iufc":
            raise ValueError(f"solve_shift must return a numeric array of shape {b.shape}")
        if self.dtype.kind == "f" and np.iscomplexobj(x):
            if x.imag.any():
                raise ValueError("solve_shift must return real values")
            x = x.real
        x = np.array(x.ravel(), dtype=self.dtype)
        if not np.isfinite(x).all():
            raise ValueError("solve_shift returned non-finite values")
        return x

    def residual(self, b, x):
        r = b - (self.shifted @ x if self.explicit else self.difference(x))
        return r - self.errors * self.rows * x if self.errors else r

    def error(self, b, x):
        """Estimate the error of a solution by one more solve."""
        return self._once(self.residual(b, x))

    def solve(self, b):
        x = self._once(b)
        r = self.residual(b, x)
        error, size = la.norm(r), la.norm(b)
        # A zero right-hand side has an absolute residual.
        relative = error / size if size else error
        # Close to an eigenvalue the solution is large. A backward stable solve
        # then leaves a residual of the size of the rounding errors.
        if not error <= self.tol * (size or 1.) and not self._backward_stable(x, error):
            raise _SolveFailed(f"solve_shift at sigma={self.sigma} failed the residual check "
                               f"({relative:.3g} > shift_tol={self.tol:.3g})")
        # The eigenvalues need more digits than the caller's solver may have.
        for _ in range(3):
            if self.callback is None or relative <= INVERSE_TOL:
                break
            y = x + self._once(r)
            r = self.residual(b, y)
            reduced = la.norm(r) / (size or 1.)
            if not reduced < .1 * relative:
                break
            x, relative = y, reduced
        self.worst = max(self.worst, float(relative))
        return x

    def report(self):
        return dict(method="sparse_lu" if self.callback is None else "callback",
                    tolerance=self.tol, solves=self.solves, moved_by=self.moved_by,
                    max_relative_residual=self.worst)


def _row_sizes(A, M, sigma, S, error):
    """Sizes of the rows of S = A - sigma M and of M, and the former as a change of sigma.

    The size of a row is the sum of its entries, or less if they are large only because the
    unknowns of other rows have a larger mass. Rounding errors in S count as well.
    """
    n = A.shape[0]
    mass = np.ones(n) if M is None else np.real(M.diagonal())
    root = np.sqrt(mass)

    def size(X):
        X = abs(X)
        return np.minimum(X @ np.ones(n), root * (X @ (1 / root)))

    rows = np.maximum(size(S), size(error) / np.finfo(float).eps)
    own, moves = size(A), rows / mass
    # A row that vanishes belongs to an eigenvalue at sigma. Any number will do whose rounding
    # error is small next to the other rows. A tiny one would cost the solves their digits.
    whole = np.maximum(own, abs(sigma) * (mass if M is None else size(M))) / mass
    least = np.min(moves[rows > 0]) if rows.any() else 1.
    moves[rows == 0] = np.where(whole > 0, np.minimum(whole, 1e14 * least), 1e5 * least)[rows == 0]
    return np.where(rows > 0, rows, moves * mass), mass, moves, own / mass


def _lu(S, rows):
    """The solve with S. Many entries are faster as a dense matrix."""
    # Pivots are chosen among rows of similar size.
    exponents = np.zeros(len(rows), dtype=np.int64)
    if np.max(rows) > 1e6 * np.min(rows):
        exponents -= np.frexp(np.sqrt(rows))[1]
    S = sp.coo_matrix(S)
    S = sp.csr_matrix((scale_power2(S.data, exponents[S.row] + exponents[S.col]),
                       (S.row, S.col)), shape=S.shape)
    # Some BLAS libraries divide by |pivot|**2 in complex arithmetic. The scaling
    # keeps the squares of the entries finite.
    exponent = 500 - int(np.frexp(np.max(np.abs(S.data), initial=0.))[1])
    S.data = scale_power2(S.data, exponent)
    if S.nnz < .2 * S.shape[0]**2:
        solve = splu(S.tocsc()).solve
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", la.LinAlgWarning)
            factors = la.lu_factor(S.toarray(), overwrite_a=True)

        def solve(b):
            return la.lu_solve(factors, b)

    return lambda b: scale_power2(solve(scale_power2(b, exponents)), exponents + exponent)


class _ShiftSpace:
    """Use the M inner product and order inverse Ritz values by magnitude.

    Vectors stay M-orthogonal to the pairs in ``locked``.
    """

    def __init__(self, solver, n, seed):
        self.solver, self.nloc = solver, n
        self.rng = np.random.default_rng(seed)
        self.dtype = np.dtype(solver.A.dtype)
        self.locked = np.zeros((self.nloc, 0), dtype=self.dtype)
        self.cycles, self.noise, self.drift = 0, 0., 0.    # of the current search
        # The errors of a product with a unit vector, across and along the
        # result. The latter move an eigenvalue by drift.
        self.measure = lambda: (0., 0.)
        self.tol = INVERSE_TOL
        self.suspect = np.inf    # an inverse value above this may be inexact

    def limits(self, theta, largest):
        """Residual limits in the inverse equation, and how far errors move theta.

        A shift close to an eigenvalue gives inverse values of very different
        size. The largest hide the digits of the small ones.
        """
        size = np.abs(theta)
        self.cycles += 1
        if self.cycles == PATIENCE or self.cycles == 1 and largest > self.suspect:
            self.noise, self.drift = self.measure()
        late = size < DEFER * largest
        moves = np.minimum(self.drift * size, .1)
        error = np.where(late, DEFER * largest,
                         np.clip(self.noise, self.tol * size,
                                 np.maximum(WORST_TOL, moves) * size))
        return error, np.maximum(error, moves * size)

    def random(self):
        x = self.rng.random(self.nloc) - .5
        if self.dtype.kind == "c":
            x = x + 1j * (self.rng.random(self.nloc) - .5)
        if self.solver.explicit and self.solver.M is not None:
            # The part in a few huge masses would hide the rest.
            x = x / np.maximum(self.solver.roots, LIGHTEST)
        if self.locked.shape[1]:
            for _ in range(2):
                x = x - self.locked @ (self.locked.conj().T @ self.solver.mass(x))
        return x

    def norm(self, x):
        q = np.real(np.vdot(x, self.solver.mass(x)))
        if not np.isfinite(q) or q < 0:
            raise ValueError("M must be positive definite with finite products")
        return np.sqrt(q)

    def orth(self, Q, x):
        Mx = self.solver.mass(x)
        before = np.real(np.vdot(x, Mx))
        if not np.isfinite(before) or before < 0:
            raise ValueError("M must be positive definite with finite products")
        norm = np.sqrt(before)
        h = np.zeros(Q.shape[1], dtype=self.dtype)
        after = norm
        # Usually two passes suffice. When A is close to a multiple of M the
        # rest consists of rounding errors and takes a few more.
        for _ in range(5):
            last = after
            if self.locked.shape[1]:
                x = x - self.locked @ (self.locked.conj().T @ Mx)
                Mx = self.solver.mass(x)
            correction = Q.conj().T @ Mx
            x = x - Q @ correction
            h = h + correction
            Mx = self.solver.mass(x)
            after = np.sqrt(max(0., np.real(np.vdot(x, Mx))))
            if not after < last / np.sqrt(2.):
                break
        return x, h, norm, after

    def eigh(self, H):
        # TRLan keeps the leading columns. A deterministic tie break avoids
        # oscillating between ±theta when the shift bisects two eigenvalues.
        w, Z = la.eigh(H)
        # Copies of an eigenvalue emerge from rounding errors one by one. Any
        # basis of their space will do. Take the one where a single vector
        # carries the coupling to the next Lanczos vector, so that a new copy
        # leaves the converged ones as they are.
        eps = np.finfo(float).eps
        width = 128 * eps * np.abs(w) + 4 * eps * np.max(np.abs(w))
        first = 0
        for last in range(1, w.size + 1):
            if last == w.size or w[last] - w[first] > width[last]:
                if last > first + 1:
                    Z[:, first:last] = _last_row_in_one_column(Z[:, first:last])
                first = last
        # Merge the two ends of the spectrum. The negative one goes first in a tie.
        order, low, high = [], 0, w.size - 1
        while low <= high:
            if w[high] > -w[low] * (1. + 64 * eps) or w[low] >= 0:
                order.append(high)
                high -= 1
            else:
                order.append(low)
                low += 1
        return w[order], Z[:, order]


def _last_row_in_one_column(Z):
    """Rotate orthonormal columns by a reflection that leaves one last entry."""
    z = Z[-1].conj()
    size = la.norm(z)
    if not size:
        return Z
    u = z.copy()
    phase = u[-1] / abs(u[-1]) if u[-1] else 1.
    u[-1] += phase * size
    return Z - np.outer(Z @ u, 2 / np.vdot(u, u).real * u.conj())


def _near_options(n, k, sigma, m, tol, shift_tol, maxiter, seed, check_multiplicity, eigvecs):
    k = check_int(k, "k", 1)
    if k >= n:
        raise ValueError("near requires 1 <= k < n")
    if m is None:
        m = min(n - 1, max(20, 2 * k + 1))
    m = check_int(m, "m", k)
    if m >= n:
        raise ValueError("near requires k <= m < n to avoid assembling the operator")
    for name, val in [("check_multiplicity", check_multiplicity), ("eigvecs", eigvecs)]:
        if not isinstance(val, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean")
    return (k, check_real(sigma, "sigma"), m,
            None if tol is None else check_positive(tol, "tol"),
            check_positive(shift_tol, "shift_tol"), check_int(maxiter, "maxiter", 1),
            check_int(seed, "seed", 0), bool(check_multiplicity), bool(eigvecs))


def _lengths(X):
    """Euclidean column norms."""
    return np.hypot.reduce(np.abs(X), axis=0)


def _start(v0, n, dtype):
    if dtype.kind == "c":
        v = complex_output(v0, "v0", n)
    else:
        v = np.asarray(v0)
        if (v.shape not in ((n,), (n, 1)) or v.dtype.kind not in "iuf"
                or not np.isfinite(v).all()):
            raise ValueError(f"v0 must be a finite real vector of length {n}")
        v = np.array(v.ravel(), dtype=np.float64)
    if not v.any():
        raise ValueError("v0 must be nonzero")
    return scale_power2(v, -int(np.frexp(component_maximum(v))[1]))


def _extract(solver, V, mix=True):
    """Ritz values, distances from sigma, vectors, true residuals, and these relative to the rows.

    With mix=False each column of V is a Ritz vector on its own.
    """
    sigma = solver.sigma
    MV = solver.mass(V)
    B = np.array(solver.A @ V)
    # An offset common to all eigenvalues hides their differences in the projection.
    quotients = np.sum(V.conj() * B, axis=0).real / np.sum(V.conj() * MV, axis=0).real
    shift = float(np.median(quotients))
    if 2 * la.norm(_lengths(B - shift * MV)) >= la.norm(_lengths(B)):
        shift = 0.
    B = solver.difference(V, shift)
    H = V.conj().T @ B
    G = V.conj().T @ MV
    if mix:
        w, Z = la.eigh(.5 * H + .5 * H.conj().T, .5 * G + .5 * G.conj().T)
    else:
        w = np.diagonal(H).real / np.diagonal(G).real
        Z = np.diag(1 / np.sqrt(np.diagonal(G).real))[:, np.argsort(w, kind="stable")]
        w = np.sort(w)
    distance, U = np.abs(w + (shift - sigma)), V @ Z
    return (w + shift, distance, U) + solver.misfits(B @ Z - MV @ Z * w, w + shift, U)


def _merge(*groups):
    """Join pairs from :func:`_extract` in ascending order."""
    order = np.argsort(np.concatenate([pairs[0] for pairs in groups]), kind="stable")
    return tuple(np.concatenate(x, axis=-1)[..., order] for x in zip(*groups))


def _near(solver, options, v0):
    """Return only verified pairs."""
    k, sigma, m, tol, shift_tol, maxiter, seed, check, eigvecs = options
    n = solver.A.shape[0]
    space = _ShiftSpace(solver, n, seed)
    if v0 is not None:
        v0 = _start(v0, n, space.dtype)
    exact = False    # Is v0 an eigenvector? Then it says nothing about the others.

    # A change of spectral units scales the inverse in the opposite
    # direction. Estimate its scale from the first solve, then keep the
    # same power of two for every product, including independent restarts.
    # This needs no extra solve and leaves the order by magnitude unchanged.
    exponent = None
    products = restarts = 0

    def apply(x):
        nonlocal exponent, products
        y = solver.solve(solver.mass(x))
        products += 1
        if exponent is None:
            powers = np.frexp([component_maximum(x), component_maximum(y)])[1]
            exponent = int(powers[0] - powers[1])
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                space.suspect = float(np.ldexp(1. / rounding, exponent))
        return scale_power2(y, exponent)

    # The solves only see values next to sigma. One product with a random
    # vector supplies the size of the rounding errors.
    x = space.random()[:, None]
    Ax, Mx = np.array(solver.A @ x), solver.mass(x)
    inside = np.vdot(x, Ax).real / max(np.vdot(x, Mx).real, np.finfo(float).tiny)
    # A few huge entries need not harm the others. Compare typical components.
    tiny = np.finfo(float).tiny
    size, mass = (float(np.median(y[y > 0])) if y.any() else 0. for y in (np.abs(Ax), np.abs(Mx)))
    if solver.explicit:    # an offset next to sigma cancels
        y = np.abs(solver.shifted @ x)
        size = min(size, float(np.median(y[y > 0]))) if y.any() else 0.
    rounding = 64 * np.finfo(float).eps * (size / max(mass, tiny) + abs(sigma))
    ratio = size / max(mass, tiny)
    size /= float(np.median(np.abs(x)))
    # The width of the spectrum, also relative to its distance from sigma. A few huge masses
    # hide it from the norm and many equal eigenvalues from the median.
    if solver.explicit:
        Ax, Mx = (y / solver.roots[:, None] for y in (Ax, Mx))
    width = reach = 0.
    ratios = (Ax[Mx != 0] / Mx[Mx != 0]).real
    for typical, center in (
            (la.norm, np.vdot(Mx, Ax).real / max(np.vdot(Mx, Mx).real, tiny)),
            (lambda y: np.median(np.abs(y)), np.median(ratios) if ratios.size else 0.)):
        wide = float(typical(Ax - center * Mx)) / max(float(typical(Mx)), tiny)
        width = max(width, wide)
        with np.errstate(over="ignore"):
            reach = max(reach, wide / max(abs(center - sigma), tiny))
    solver.width = width
    # Rounding errors of A X would hide a cluster far from zero, or soft parts next to very stiff ones.
    solver.precise = solver.explicit and (
        max(np.max(solver.own), abs(sigma)) >= 1e3 * width
        or np.max(solver.own) >= 1e12 * solver.least)
    # From far away the inverse values differ little. Pairs that fail may need more digits.
    strict = min(INVERSE_TOL, max(4 * np.finfo(float).eps, 1e-5 * reach),
                    max(1e-14, INVERSE_TOL * 100 * reach))

    def measure():
        nonlocal products
        if products + 3 > maxiter * m:
            return 0., 0.

        def unit(x):
            x, _, _, after = space.orth(none, x)
            return x / after if after else x

        products += 3
        none = space.locked[:, :0]
        # The first product turns x towards the eigenvector next to sigma.
        x = solver.solve(solver.mass(unit(space.random())))
        x = unit(scale_power2(x, exponent))
        b = solver.mass(x)
        y = solver.solve(b)
        error = scale_power2(solver.error(b, y), exponent)
        y, _, _, length = space.orth(none, scale_power2(y, exponent))
        if not length:
            return 0., 0.
        # An error along the solution only rescales it.
        _, along, _, across = space.orth(y[:, None] / length, error)
        return 4 * float(across), 4 * float(abs(along[0])) / length**2

    space.measure = measure

    def limits(w, distance, U, far=True):
        if tol is not None and far:
            return np.full(len(w), tol)
        # The second term is for rows that vanish next to the others.
        mass = _lengths(solver.mass(U))
        typical = np.minimum(size * _lengths(U), ratio * mass)
        own = 1e-12 * np.maximum(solver._absolute("A", U), typical)
        # Errors must not reach the differences between the eigenvalues.
        own = np.maximum(1e-8 * np.minimum(np.abs(w), distance) * mass, own)
        # The solves lose digits with the distance.
        soft = solver.least if solver.explicit else width
        own = np.maximum(np.minimum(1e-12 * distance, 1e-8 * soft) * mass, own)
        least = 64 * np.finfo(float).eps * np.maximum(solver.rounding(U), typical)
        # Far from sigma the solves cannot tell the eigenvalues apart.
        least = np.minimum(least, 1e6 * own) if far else 0.
        # A dense M can hide most of the spectrum from a product with a random vector.
        wide = np.maximum(width, np.abs(w - inside))
        most = np.minimum(np.maximum(own, least), 1e-5 * wide * mass)
        # Rounding of the eigenvalue and of the shift is no fault of the vector.
        spacing = np.maximum(np.abs(w), np.minimum(distance, width))
        return np.maximum(most, 4 * np.finfo(float).eps * spacing * mass)

    def blur(U, res):
        """Rounding errors of the values."""
        eps = np.finfo(float).eps
        return 4 * eps * (res + 4 * eps * solver._absolute("A", U))

    def misfit(pairs, limit):
        """Above one if a pair fails."""
        with np.errstate(over="ignore"):
            part = pairs[3] / np.maximum(limit, tiny)
        return part if tol is not None else np.maximum(part, pairs[4])

    def with_limits(pairs):
        return pairs, limits(*pairs[:3])

    def refine(pairs):
        # A small residual in the inverse equation may still be magnified by
        # A - sigma M. Improve the pairs that fail by inverse iteration in the
        # complement of the others, within the solve budget.
        space.locked = space.locked[:, :0]    # these are among the pairs
        limit = limits(*pairs[:3])
        while True:
            pairs = sweep(pairs, limit)
            U, part = pairs[2], misfit(pairs, limit)
            bad = part > 1
            if not bad.any() or products + bad.sum() > maxiter * m:
                break
            Y = U[:, ~bad]
            for x in U[:, bad].T:
                y, _, before, after = space.orth(Y, apply(x))
                if after > 1e-10 * before:
                    Y = np.column_stack((Y, y / after))
            if not Y.shape[1]:
                break
            kept = np.count_nonzero(~bad)
            trial = _extract(solver, Y)
            bound = limits(*trial[:3])
            if kept and Y.shape[1] > kept and np.any(misfit(trial, bound) > 1):
                # Those that passed can lose digits in a projection with the others.
                apart = _merge(tuple(y[..., ~bad] for y in pairs), _extract(solver, Y[:, kept:]))
                most = limits(*apart[:3])
                if np.sum(misfit(apart, most) <= 1) > np.sum(misfit(trial, bound) <= 1):
                    trial, bound = apart, most
            new = misfit(trial, bound)
            gain = np.max(new) / np.max(part)
            if np.count_nonzero(new <= 1) < kept or gain >= 1:
                break
            pairs, limit = trial, bound
            if gain > .7:
                break
        return pairs, limit

    def sweep(pairs, limit):
        # The entries of a vector in rows with a large mass are tiny, and rounding errors of
        # the larger ones spoil them. One Jacobi step sets them from their own row.
        w, distance, U, res = pairs[:4]
        bad = np.flatnonzero(misfit(pairs, limit) > 1)
        if solver.M is None or not solver.explicit or not bad.size:
            return pairs
        root = np.sqrt(solver.weights)[:, None]
        step = np.zeros_like(U[:, bad])
        R = solver.difference(U[:, bad], w[bad])
        D = solver.diagonals[0][:, None] - solver.diagonals[1][:, None] * w[bad]
        np.divide(R, D, out=step, where=np.abs(D) * 1e-8 > np.abs(R) * root)
        trial = U.copy()
        trial[:, bad] -= step
        better = _lengths(solver.difference(trial[:, bad], w[bad])) < res[bad]
        trial[:, bad[~better]] = U[:, bad[~better]]
        return (w, distance, trial) + solver.misfits(solver.difference(trial, w), w, trial)

    def rest(size, count):
        """The closest pairs when so few vectors are left that a cycle would contain them all."""
        Y = space.locked[:, :0]
        for _ in range(size + 20):
            y, _, before, after = space.orth(Y, space.random())
            if after > 1e-8 * before:
                Y = np.column_stack((Y, y / after))
                if Y.shape[1] == size:
                    break
        else:
            raise la.LinAlgError("could not find a direction outside the eigenvectors")
        # Next to sigma the solves have no digits left for the others. A itself may serve.
        pairs = _extract(solver, Y)
        w, distance, U = pairs[:3]
        order = np.argsort(distance, kind="stable")[:count]
        if np.all(misfit(*with_limits(pairs))[order] <= 1) and distance[order[0]] > 0:
            return scale_power2(1. / distance[order], exponent or 0), U[:, order]
        T = Y.conj().T @ solver.mass(np.column_stack([apply(y) for y in Y.T]))
        theta, Z = space.eigh(.5 * (T + T.conj().T))
        return theta[:count], Y @ Z[:, :count]

    def correct(pairs, limit):
        """Up to two steps with the residuals of A itself for pairs above their limit."""
        nonlocal products
        space.locked = space.locked[:, :0]
        for _ in range(2):
            w, _, U, _, _ = pairs
            old = np.max(misfit(pairs, limit))
            if old <= 1 or products + w.size > maxiter * m:
                break
            MU = solver.mass(U)
            products += w.size
            Y = U
            try:
                steps = [solver.solve(r) for r in solver.difference(U, w).T]
            except _SolveFailed:
                break
            for y in steps:
                y, _, before, after = space.orth(Y, scale_power2(y, exponent))
                if after > 1e-10 * before:
                    Y = np.column_stack((Y, y / after))
            V = _extract(solver, Y)[2]
            same = np.argsort(-_lengths(MU.conj().T @ V), kind="stable")[:w.size]
            # The corrections can be stiff and spoil the small eigenvalues of
            # the large projection. Project once more without them.
            trial = _extract(solver, V[:, np.sort(same)])
            bound = limits(*trial[:3])
            if np.max(misfit(trial, bound)) > max(1., .5 * old):
                break
            pairs, limit = trial, bound
        return pairs, limit

    def inverse(b):
        nonlocal products
        products += 1
        return solver.solve(b)

    def rivals(U, part):
        """The vectors outside U whose distance from sigma the rounding errors blur.

        Lanczos for x* E x / x* (A - sigma M) x with the errors E in the rows. Where that
        is above ``part``, x can be closer to sigma than the solves show. None if some are
        left after m steps.
        """
        # The LU makes errors of its own.
        errors = 2 * (abs(solver.errors) or 2.) * solver.rows
        root = np.sqrt(errors)
        steps = min(m, n - U.shape[1])
        Q = np.zeros((n, steps), dtype=space.dtype)
        T = np.zeros((steps, steps), dtype=space.dtype)
        MU = solver.mass(U)

        def outside(x):
            return x - U @ (MU.conj().T @ x)

        y = outside(space.random() * (np.max(root) / root))
        for j in range(steps):
            Q[:, j] = y / la.norm(root * y)
            y = errors * Q[:, j]
            y = outside(inverse(y - MU @ (U.conj().T @ y)))
            length = la.norm(root * y)
            for _ in range(2):
                h = Q[:, :j+1].conj().T @ (errors * y)
                y = y - Q[:, :j+1] @ h
                T[:j+1, j] += h
            H = np.triu(T[:j+1, :j+1])
            theta, Z = la.eigh(H + np.triu(H, 1).conj().T)
            rest = la.norm(root * y)
            left, theta = rest * np.abs(Z[-1]), np.abs(theta)
            blurred = theta + left > part
            if j > 1 and np.all(left[blurred] <= .01 * theta[blurred]) or rest <= 1e-12 * length:
                break
            if products >= maxiter * m:
                return None
        else:
            if n > U.shape[1] + steps:
                return None
        Y = Q[:, :j+1] @ Z[:, blurred]
        if not blurred.any():
            return Y
        if products + Y.shape[1] > maxiter * m:
            return None
        # Take out what the weights let in of the stiff eigenvectors.
        found = Y[:, :0]
        for y in Y.T:
            y, _, before, after = space.orth(found, outside(inverse(errors * (y / la.norm(y)))))
            if after > 1e-10 * before:
                found = np.column_stack((found, y / after))
        return found if found.shape[1] else None

    def slack(value, distance, u):
        """Up to this difference it does not matter which of two eigenvalues is closer."""
        if solver.explicit:
            # A mean of the rows of A that the stiff ones do not raise.
            part = solver.weights * np.abs(u[:, 0])**2
            rows = np.maximum(solver.own, max(abs(value), solver.least))
            with np.errstate(over="ignore"):
                own = np.sum(part) / np.sum(part / rows)
        else:
            own = solver._absolute("A", u)[0] / _lengths(solver.mass(u))[0]
        return float(min(1e-8 * own, 1e-5 * width)
                     + 10 * np.finfo(float).eps * max(min(distance, width), .4 * abs(value)))

    def uniform(w):
        """Whether all eigenvalues are equal up to rounding."""
        worst = (2 * (abs(solver.errors) or 2.) * float(np.max(solver.units))
                 if solver.explicit else 0.)
        most = np.max(np.abs(w))
        return width <= np.finfo(float).eps * max(4 * most, min(worst, 64 * most))

    def far(pairs):
        """Whether the distance from sigma leaves the solves few digits for the eigenvalues."""
        w, distance = pairs[:2]
        wide = max(width, float(np.max(np.abs(w - inside))))
        if np.max(distance) <= FAR * wide:
            return False
        # A solve shows the eigenvalues that an ill-conditioned M hides from a product.
        y = inverse(space.rng.random(n) - .5)[:, None]
        value = np.vdot(y, solver.A @ y).real / max(np.vdot(y, solver.mass(y)).real, tiny)
        return bool(np.max(distance) > FAR * max(wide, abs(value - inside)))

    def resolved(pairs, tied):
        """Whether pairs with the same inverse value are no mixtures of closer eigenvectors."""
        if products + 2 > maxiter * m:
            return False
        w, distance, U = pairs[:3]
        if uniform(w):
            return True
        last = np.argsort(distance, kind="stable")[-1]
        V = np.column_stack((U, tied[2]))
        MV = solver.mass(V)
        u = U[:, last:last+1]
        size = max(slack(w[last], distance[last], u),
                   slack(tied[0][0], tied[1][0], tied[2][:, :1]))
        for y, value in ((u, w[last]), (tied[2][:, :1], tied[0][0])):
            # The parts of the residual far from sigma do not change the value.
            x = inverse(solver.difference(y, value)[:, 0])
            for _ in range(2):
                x = x - V @ (MV.conj().T @ x)
            if distance[last] * la.norm(solver.mass(x)) > size * la.norm(solver.mass(y)):
                return False
        return bool(tied[1][0] >= distance[last] - size)

    def separate(pairs, tied):
        """Project on both together."""
        both = _extract(solver, np.hstack((pairs[2], tied[2])))
        order = np.argsort(both[1], kind="stable")
        inner, outer = (tuple(x[..., i] for x in both)
                        for i in (np.sort(order[:pairs[0].size]), order[pairs[0].size:]))
        return inner, limits(*inner[:3]), outer

    def reach_of(pairs):
        """Lower bounds of the distances from sigma, or None without budget."""
        w, distance, U, res = pairs[:4]
        if products + w.size > maxiter * m:
            return None
        # The residual r changes the vector by x and the value by r* x, both little if r
        # lies far from sigma.
        changes = []
        for r, d in zip(solver.difference(U, w).T, distance):
            x = inverse(r)
            changes.append(abs(np.vdot(r, x)) + d * la.norm(solver.mass(x)))
        mass = _lengths(solver.mass(U))
        return distance - np.minimum(res, changes + blur(U, res)) / mass

    def unmoved(pairs, joint, error):
        """Whether the closest ones of a larger projection are not closer than these."""
        old, new = (np.sort(x[1])[:k] for x in (pairs, joint))
        return bool(np.all(new >= old - error))

    def settle(pairs, limit, frontier, following):
        """Is another eigenvalue closer than the k-th?

        ``frontier`` is the distance at which the solves see the next one outside the
        pairs, and ``following`` its vector. Returns the pairs, and "done", "more" to
        search on, or "open".
        """
        eps = np.finfo(float).eps
        for _ in range(8):
            w, distance, U = pairs[:3]
            mass = _lengths(solver.mass(U))
            last = np.argsort(distance, kind="stable")[k - 1]
            least = float(distance[last])
            allowed = max(min(slack(w[last], least, U[:, last:last+1]), 1e-8 * least),
                          1e-12 * min(least, width), 4 * eps * abs(w[last]))
            # From far away the solves cannot tell the next one from the k-th.
            blind = 64 * eps * least
            lost = solver.explicit and least >= width and (
                blind > 1e-3 * max(abs(w[last]), solver.least))
            if (w.size < n and frontier - least <= blind and (blind > 100 * allowed or lost)
                    and not uniform(w)):
                return pairs, limit, "open"
            if w.size == n or not solver.explicit:
                return pairs, limit, "done"
            level = abs(solver.errors) or 2.
            if solver.errors:
                solver.moved_by = level * float(np.max(_lengths(solver.rows[:, None] * U) / mass))
            worst = 2 * level * eps * float(np.max(solver.units))
            if uniform(w):
                return pairs, limit, "done"
            # The errors would have to move another one across this gap.
            gap = frontier - least
            if not least or worst <= allowed:
                return pairs, limit, "done"
            if worst <= gap:
                return pairs, limit, "done"
            if gap < 1e-3 * least:
                # If the next one is a copy of the k-th, a search would only find more copies.
                same = 16 * eps * max(solver.least, abs(w[last]))
                if not following.shape[1] or np.any(
                        np.abs(_extract(solver, following)[0] - w[last]) > same):
                    return pairs, limit, "more"
            if products + 3 > maxiter * m:
                return pairs, limit, "open"
            others = rivals(U, max(SAME, .5 * min(gap / least, 1.)))
            if others is None:
                return pairs, limit, "open"
            if not others.shape[1]:
                return pairs, limit, "done"
            others = _extract(solver, others)
            reached = reach_of(others)
            if reached is None:
                return pairs, limit, "open"
            closer = reached < least - allowed
            if not closer.any():
                return pairs, limit, "done"
            joint = _extract(solver, np.hstack((U, others[2][:, closer])))
            joint = with_limits(joint)
            if unmoved(pairs, joint[0], allowed):
                # They are not closer, and a smaller projection is more accurate.
                others = tuple(x[..., np.argsort(joint[0][1], kind="stable")[w.size:]]
                               for x in joint[0])
                reached = reach_of(others) if others[0].size else others[0]
                sure = reached is not None and np.all(reached >= least - allowed)
                return pairs, limit, "done" if sure else "open"
            pairs, limit = joint
        return pairs, limit, "open"

    # The inverse equation and the original pencil have independent residual
    # tests, and only the latter uses the requested tol. Each search returns the
    # pairs whose inverse values are comparable, and the next one looks for the
    # rest in their complement.
    refinements = searches = 0
    peak = 0.
    wanted, extra, complete, undecided = k, 1, None, False
    while True:
        found = space.locked.shape[1]
        steps = min(m, n - found - 1)
        space.cycles, space.noise, space.drift = 0, 0., 0.
        budget = maxiter * m - products
        if budget >= 2 * steps:
            budget -= 3 if budget < PATIENCE * steps else 6    # for measure()
        if found and n - found <= min(m, budget):
            values, vectors = rest(n - found, wanted - found + 1)
            exhausted = False
        else:
            out = trlan(apply, n - found, wanted - found, which="SA", m=steps,
                        nreturn=wanted - found + 1, maxiter=max(1, budget // steps),
                        v0=None if searches else v0, space=space, check_multiplicity=check)
            restarts += out.restarts
            values, vectors, exhausted = out.eigenvalues, out.eigenvectors, not out.converged
        exact = (v0 is not None and not searches and not check
                 and bool(np.all(misfit(*with_limits(_extract(solver, v0[:, None]))) <= 1)))
        searches += 1
        magnitudes = np.abs(values)
        peak = max(peak, magnitudes[0])
        vectors, guard = np.split(vectors, [wanted - found], axis=1)
        magnitudes, behind = np.split(magnitudes, [wanted - found])
        good = int(np.count_nonzero(magnitudes >= DEFER * magnitudes[0]))
        # The values behind the closest ones have not converged yet.
        kept = vectors if exhausted else vectors[:, :good]
        tied, alone = None, False
        if not exhausted and good == wanted - found:
            # Values that agree up to the errors of the search have a tie. Quotients decide.
            close = 1 - 4 * max(space.tol, 64 * np.finfo(float).eps)
            alone = not guard.shape[1] or exact
            if not alone and behind >= magnitudes[-1] * close:
                trial = _extract(solver, np.hstack((kept, guard)))
                order = np.argsort(trial[1], kind="stable")
                inner, tied = (tuple(x[..., i] for x in trial)
                               for i in (np.sort(order[:good]), order[good:]))
                kept = inner[2]
        pairs = _extract(solver, np.hstack((space.locked, kept)))
        if found:
            # Eigenvalues of very different size spoil the small ones in one projection.
            apart = _merge(_extract(solver, space.locked, mix=False), _extract(solver, kept))
            if np.sum(misfit(*with_limits(apart)) <= 1) > np.sum(misfit(*with_limits(pairs)) <= 1):
                pairs = apart
        if exhausted:
            limit = limits(*pairs[:3])
            break
        locked = space.locked
        before = products
        pairs, limit = refine(pairs)
        if solver.explicit and np.any(misfit(pairs, limit) > 1):
            # Rounding errors of the residuals may be all that fails.
            solver.precise = True
            pairs, limit = correct(*with_limits(_extract(solver, pairs[2])))
        w, distance, U, res, _ = pairs
        fine = misfit(pairs, limit) <= 1
        refinements += products - before
        if exact and k == 1 and fine.all() and not res.any() and distance[0] <= 10 * width:
            complete = pairs, limit
            break
        if space.tol > strict and not uniform(w) and maxiter * m - products > steps and far(pairs):
            space.tol, space.locked = strict, locked
            continue
        if w.size == wanted and fine.all():
            # A rounding error among the inverse values can lead to any eigenvalue.
            seen = float(np.ldexp(1. / magnitudes[-1], exponent or 0)) if magnitudes[-1] else np.inf
            true = distance <= max(10 * seen, 1e-8 * width)
            if found < np.count_nonzero(true) < wanted and (
                    maxiter * m - products >= min(m, n - np.count_nonzero(true) - 1)):
                space.locked = U[:, true]
                continue
            # Nothing is closer than sigma itself.
            if np.max(distance) <= 1e-12 * solver.softest:
                complete = pairs, limit
                break
            if alone and wanted < n - 1 and not uniform(w):
                # The start led to an invariant subspace without the next one.
                space.locked, wanted = U, wanted + 1
                if maxiter * m - products >= min(m, n - wanted):
                    continue
                complete, undecided = (pairs, limit), True
                break
            before = products
            # The distance of the next one in the solves.
            edge = behind[0] if behind.size else magnitudes[-1]
            frontier = float(np.ldexp(1. / edge, exponent or 0)) if edge else np.inf
            # A tie farther away than the k-th does not matter.
            reaches = frontier <= 1.001 * np.sort(distance)[k - 1]
            state = "open"
            try:
                if tied is not None and reaches and not resolved(pairs, tied):
                    inner, bound, tied = separate(pairs, tied)
                    i = np.argmax(distance)
                    if not resolved(inner, tied):
                        raise _SolveFailed
                    if not unmoved(pairs, inner, slack(w[i], distance[i], U[:, i:i+1])):
                        pairs, limit = inner, bound
                pairs, limit, state = settle(
                    pairs, limit, frontier, guard if tied is None else tied[2])
            except (_SolveFailed, la.LinAlgError):
                pass
            refinements += products - before
            complete, undecided = (pairs, limit), state != "done"
            count = pairs[0].size
            if state != "more" or count > k + EXTRA:
                break
            wanted = min(count + extra, n - 1)
            extra *= 2
            space.locked = pairs[2]
            if wanted <= count or maxiter * m - products < min(m, n - count - 1):
                break
            continue
        if not fine.all():
            space.tol = strict
        # A residual larger than the distance leaves the order next to sigma open.
        order = np.lexsort((~fine,
                            np.where(distance * _lengths(solver.mass(U)) <= res, 0., distance)))
        passed = np.cumprod(fine[order]).sum()
        if passed > found:
            space.locked = U[:, order[:passed]]
        else:
            # An eigenvalue so close to sigma leaves the solves no digits.
            space.locked = locked
            space.drift = space.drift or measure()[1]
            if space.drift * peak <= 1e-2 or not solver.move():
                break
        if maxiter * m - products < min(m, n - space.locked.shape[1] - 1):
            break
    if solver.explicit and np.min(solver.roots) < LIGHTEST:
        undecided = True
    if complete is not None:
        pairs, limit = complete
    order = np.sort(np.argsort(pairs[1], kind="stable")[:k])
    pairs, limit = tuple(x[..., order] for x in pairs), limit[order]
    w, distance, U = pairs[:3]
    if solver.explicit and any(np.max(x) >= 1e3 * np.min(x) for x in (solver.own, solver.weights)):
        # Rounding errors of large rows would take digits from the small eigenvalues.
        solver.precise = True

    def verdict(pairs, limit):
        """The values, vectors and residuals to return, and which pairs pass."""
        w, distance, U = pairs[:3]
        R, MU = solver.difference(U, w), solver.mass(U)
        move = np.sum(U.conj() * R, axis=0).real / np.sum(U.conj() * MU, axis=0).real
        plain, ok = (misfit((w, distance, U) + solver.misfits(R - MU * x, w, U), limit) <= 1
                     for x in (0. * move, move))
        # With M the residual of the Rayleigh quotient can be the larger one.
        value = np.where(ok | ~plain, w + move, w)
        res = _lengths(R - MU * (value - w))
        return value, U, res, limit, (ok | plain) & (res <= limit)

    # Rounding has changed the pairs since the projection. It shows in rows with a large mass.
    pairs = sweep((w, distance, U) + solver.misfits(solver.difference(U, w), w, U), limit)
    result = verdict(pairs, limit)
    if complete is not None and not result[4].all():
        # The residuals of the search were less accurate, so a last step may be missing.
        before = products
        solver.precise = solver.explicit
        try:
            pairs = pairs[:3] + solver.misfits(solver.difference(pairs[2], w), w, pairs[2])
            last, bound = refine(pairs)
            # A value that changes more belongs to another eigenvalue. Dependent vectors drop out.
            if last[0].size == w.size and np.all(
                    np.abs(last[0] - w) <= 1e-8 * distance + 1e-12 * solver.softest):
                result = max(verdict(last, bound), verdict(pairs, limit), key=lambda x: x[4].sum())
        except la.LinAlgError:
            pass
        except _SolveFailed:
            if solver.callback is not None:
                raise
        refinements += products - before
    w, U, res, limit, ok = result
    order = np.argsort(w, kind="stable")
    w, U, res, limit, ok = w[order], U[:, order], res[order], limit[order], ok[order]
    finished = complete is not None
    spent = not finished and (exhausted or (w.size < k and bool(ok.all())))
    converged = finished and not undecided and bool(ok.all())
    info = dict(method="shift-invert", sigma=sigma, k=k, seed=seed,
                tol=float(np.max(limit, initial=0.)), m=m,
                shift_solver=solver.report(), inverse_tol=float(space.tol),
                inverse_scale_exponent=exponent, nconv=int(ok.sum()),
                converged=converged, matvecs=products, restarts=restarts,
                searches=searches, refinement_solves=refinements,
                check_multiplicity=check, generalized=solver.M is not None,
                hermitian=space.dtype.kind == "c", dtype=space.dtype.name,
                status="converged" if converged else
                ("order_open" if undecided else "budget_exhausted" if spent
                 else "residual_rejected"))
    return w[ok], U[:, ok] if eigvecs else None, res[ok], info


def _extreme_units(A, M, sigma):
    """Exponents of matrices whose products could leave the range, or None."""
    if not (sp.issparse(A) and (M is None or sp.issparse(M))):
        return None
    a = int(np.frexp(np.max(np.abs(A.data), initial=0.))[1])
    # An even one has an exact square root for the vectors.
    b = 0 if M is None else int(np.frexp(np.max(np.abs(M.data), initial=0.))[1]) // 2 * 2
    if max(abs(a), abs(b)) <= 200 or (sigma and np.frexp(sigma)[1] + b - a > 200):
        return None
    return a, b


def _change_units(A, M, options, a, b):
    """The problem (2^-a A) x = lambda 2^(b-a) (2^-b M) x."""
    A = A.copy()
    A.data = scale_power2(A.data, -a)
    if M is not None:
        M = M.copy()
        M.data = scale_power2(M.data, -b)
    k, sigma, m, tol, *rest = options
    # The residuals belong to vectors of M-norm one.
    tol = None if tol is None else float(np.ldexp(tol, b // 2 - a))
    return A, M, (k, float(np.ldexp(sigma, b - a)), m, tol, *rest)


def _restore_units(result, sigma, a, b):
    result.eigenvalues = np.ldexp(result.eigenvalues, a - b)
    if result.eigenvectors is not None:
        result.eigenvectors = scale_power2(result.eigenvectors, -b // 2)
    result.residuals = np.ldexp(result.residuals, a - b // 2)
    info = result.info
    info["sigma"], info["tol"] = sigma, float(np.ldexp(info["tol"], a - b // 2))
    solves = info["shift_solver"]
    solves["moved_by"] = float(np.ldexp(solves["moved_by"], a - b))
    if info["inverse_scale_exponent"] is not None:
        info["inverse_scale_exponent"] += a - b


def near(A: Any, k: int, sigma: float, *, M: Any = None, n: Optional[int] = None,
         solve_shift: Any = None, shift_tol: float = 1e-8, tol: Optional[float] = None,
         m: Optional[int] = None, maxiter: int = 100, seed: int = 0, v0: Any = None,
         check_multiplicity: bool = True, eigvecs: bool = True,
         hermitian: bool = False) -> EigResult:
    """Find the k eigenvalues closest to sigma and return them in ascending order.

    `A` is real symmetric, or complex Hermitian with `hermitian=True`, and the
    mass `M` positive definite (identity by default). The shift can lie on an
    eigenvalue. Explicit matrices use an LU of `A - sigma M`. When this matrix
    is singular up to rounding errors, two of them are added to the diagonal in
    each row. For operators pass `solve_shift(z, rhs)`, which solves
    `(A - z M) x = rhs`, and for a plain function `A` also `n`.

    Thick-restart Lanczos runs on `(A - sigma M)^-1 M` in the inner product of
    `M`, with `m` steps per cycle (`k <= m < n`). Each solve must reach the
    relative residual `shift_tol`, and a caller's solver is applied up to three
    more times to correct its result. Every returned pair satisfies
    `|A x - lambda M x| <= tol`. By default the limit is `1e-8 |M x|` times the
    smaller of `|lambda|` and `|lambda - sigma|`, or `1e-12` times the norm of
    `|A| |x|`, with entrywise absolute values, where that is larger. It stays below
    `1e-5` times the width of the spectrum unless rounding errors are larger. Pairs
    above the limit are left out with a warning, and `info["converged"]` is then
    false. So it is when rounding errors leave open which eigenvalues are the closest.
    """
    require_serial("use a serial operator", A=A)
    if hermitian_mode(hermitian):
        A, M = hermitian_pencil(A, M, n)
    else:
        A = as_operator(A, n, "A")
        M = as_operator(M, A.shape[0], "M")
        check_products(A, M)
    if sp.issparse(M):
        check_spd(M)
    options = _near_options(A.shape[0], k, sigma, m, tol, shift_tol, maxiter, seed,
                            check_multiplicity, eigvecs)
    units = _extreme_units(A, M, options[1]) if solve_shift is None else None
    if units:
        A, M, options = _change_units(A, M, options, *units)
    solver = _ShiftedSolver(A, M, options[1], solve_shift, options[4])
    result = EigResult(*_near(solver, options, v0))
    if units:
        _restore_units(result, check_real(sigma, "sigma"), *units)
    if not result.info["converged"]:
        warnings.warn("shift-invert Lanczos did not converge, returning validated pairs only",
                      RuntimeWarning, stacklevel=2)
    return result
