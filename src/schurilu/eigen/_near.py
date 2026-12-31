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
from schurilu.eigen._evsl._operators import as_operator
from schurilu.eigen._hermitian import (check_products, complex_output, hermitian_mode,
                                       hermitian_pencil)
from schurilu.eigen._params import (check_int, check_positive, check_real, check_spd,
                                    component_maximum, residual_limits)
from schurilu.eigen._result import EigResult
from schurilu.eigen.linalg import trlan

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
# Further pairs to show that these errors have not hidden a closer one.
EXTRA = 31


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
        self.softest = self.stiffest = 0.
        self.failure = ""
        self.exact = False
        self.explicit = sp.issparse(A) and (M is None or sp.issparse(M))
        if self.explicit:
            self.shifted = A - sigma * (sp.eye(A.shape[0], format="csr") if M is None else M)
            sizes, self.weights, moves = _row_sizes(A, M, sigma)
            self.units = moves
            # A diagonal next to a large sigma cancels without rounding errors.
            self.exact = M is None and _exact_shift(A.diagonal(), sigma)
            if self.exact:
                sizes, _, moves = _row_sizes(self.shifted, None, 0.)
            self.sizes = sizes
            self.rows = np.finfo(float).eps * sizes    # rounding errors of A - sigma M
            # Relative to the largest one, without underflow of their squares.
            self.roots = np.sqrt(self.weights) / np.sqrt(np.max(self.weights))
            self.softest, self.stiffest = float(np.min(moves)), float(np.max(moves))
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
            error = np.finfo(float).eps * self.blur(x[:, None])[0]
            ratio = float(la.norm(self.residual(0., x)) / error)
            if ratio > 8 * margin:
                break
        return ratio

    def move(self):
        """Factor with larger errors in the rows."""
        return self.callback is None and self._factor()

    def rounding(self, U):
        """Rounding errors of (A - sigma M) u in units of eps."""
        return np.maximum(self._absolute("A", U), abs(self.sigma) * self._absolute("M", U))

    def blur(self, U):
        """The same for the matrix A - sigma M that has been formed."""
        if self.exact:
            return self._absolute("shifted", U)
        return self.rounding(U)

    def difference(self, X):
        """(A - sigma M) X."""
        if self.exact:
            return np.array(self.shifted @ X)
        return np.array(self.A @ X) - self.sigma * self.mass(X)

    def row_errors(self, w, distance, U):
        """Residuals of A u = w M u where each row counts relative to its own size.

        In a vector that is small in the stiff rows, rounding errors there hide
        an error in the soft ones.
        """
        R = np.array(self.A @ U) - self.mass(U) * w
        rows = self.units[:, None] + distance
        root = np.sqrt(self.weights)[:, None]
        return _lengths(R / (rows * root)) / _lengths(root * U)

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
        r = b - self.difference(x)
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
            raise ValueError(f"solve_shift at sigma={self.sigma} failed the residual check "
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


def _row_sizes(A, M, sigma):
    """Sizes of the rows of A - sigma M and of M, and the former as a change of sigma.

    The size of a row is the sum of its entries, or less if they are large only because the
    unknowns of other rows have a larger mass.
    """
    n = A.shape[0]
    mass = np.ones(n) if M is None else np.real(M.diagonal())
    root = np.sqrt(mass)

    def size(X):
        X = abs(X)
        return np.minimum(X @ np.ones(n), root * (X @ (1 / root)))

    rows = np.maximum(size(A), abs(sigma) * (mass if M is None else size(M)))
    moves = rows / mass
    # An empty row takes the smallest change of the others.
    moves[rows == 0] = np.min(moves[rows > 0]) if rows.any() else 1.
    return np.where(rows > 0, rows, moves * mass), mass, moves


def _exact_shift(d, sigma):
    """Whether d - sigma has no rounding errors."""
    d = np.real(d)
    s = d - sigma
    back = s - d
    return not np.any((d - (s - back)) - (sigma + back))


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
    """Ritz values, their distances from sigma, vectors and true residuals.

    With mix=False each column of V is a Ritz vector on its own.
    """
    sigma = solver.sigma
    MV = solver.mass(V)
    AV = np.array(solver.A @ V)
    # An offset common to all eigenvalues hides their differences in the
    # projection. Subtract the shift unless it is the larger part.
    B = solver.difference(V) if solver.exact else AV - sigma * MV
    shift = sigma if la.norm(_lengths(B)) < la.norm(_lengths(AV)) else 0.
    if not shift:
        B = AV
    H = V.conj().T @ B
    G = V.conj().T @ MV
    if mix:
        w, Z = la.eigh(.5 * H + .5 * H.conj().T, .5 * G + .5 * G.conj().T)
    else:
        w = np.diagonal(H).real / np.diagonal(G).real
        Z = np.diag(1 / np.sqrt(np.diagonal(G).real))[:, np.argsort(w, kind="stable")]
        w = np.sort(w)
    MU = MV @ Z
    rounded = w + shift
    residuals = np.maximum(_lengths(B @ Z - MU * w), np.abs(w - (rounded - shift)) * _lengths(MU))
    return rounded, np.abs(w + (shift - sigma)), V @ Z, residuals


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
    # A few huge entries need not harm the others. Compare typical components.
    tiny = np.finfo(float).tiny
    size, mass = (float(np.median(y[y > 0])) if y.any() else 0. for y in (np.abs(Ax), np.abs(Mx)))
    rounding = 64 * np.finfo(float).eps * (size / max(mass, tiny) + abs(sigma))
    size /= float(np.median(np.abs(x)))
    spread = float(_lengths(Ax)[0] / max(_lengths(Mx)[0], tiny))
    # The width of the spectrum, also relative to its distance from sigma. A few huge masses
    # hide it from the norm and many equal eigenvalues from the median.
    width = reach = 0.
    ratios = (Ax[Mx != 0] / Mx[Mx != 0]).real
    for typical, center in ((la.norm, np.vdot(Mx, Ax).real / max(np.vdot(Mx, Mx).real, tiny)),
                            (lambda y: np.median(np.abs(y)), np.median(ratios) if ratios.size else 0.)):
        wide = float(typical(Ax - center * Mx)) / max(float(typical(Mx)), tiny)
        width = max(width, wide)
        with np.errstate(over="ignore"):
            reach = max(reach, wide / max(abs(center - sigma), tiny))
    # From far away the inverse values differ little and need more digits.
    space.tol = max(4 * np.finfo(float).eps, min(INVERSE_TOL, 1e-5 * reach))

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

    def limits(w, distance, U):
        if tol is not None:
            return np.full(len(w), tol)
        # The second term is for rows that vanish next to the others.
        rounded = np.maximum(solver.rounding(U), size * _lengths(U))
        mass = _lengths(solver.mass(U))
        # The errors must not reach the differences between the eigenvalues.
        least = 10 * np.finfo(float).eps * rounded
        rounded = np.minimum(rounded, 1e12 * np.maximum(1e-6 * width * mass, least))
        return residual_limits(w, rounded, mass, spread=np.minimum(distance, width))

    def refine(pairs):
        # A small residual in the inverse equation may still be magnified by
        # A - sigma M. Improve the pairs that fail by inverse iteration in the
        # complement of the others, within the solve budget.
        space.locked = space.locked[:, :0]    # these are among the pairs
        limit = limits(*pairs[:3])
        while True:
            w, distance, U, res = pairs
            bad = res > limit
            if not bad.any() or products + bad.sum() > maxiter * m:
                break
            Y = U[:, ~bad]
            for x in U[:, bad].T:
                y, _, before, after = space.orth(Y, apply(x))
                if after > 1e-10 * before:
                    Y = np.column_stack((Y, y / after))
            if not Y.shape[1]:
                break
            trial = _extract(solver, Y)
            bound = limits(*trial[:3])
            gain = (np.max(trial[3] / np.maximum(bound, tiny))
                    / np.max(res / np.maximum(limit, tiny)))
            if np.count_nonzero(trial[3] <= bound) < np.count_nonzero(~bad) or gain >= 1:
                break
            pairs, limit = trial, bound
            if gain > .5:
                break
        return pairs, limit

    def polish(pairs, limit):
        # The pairs belong to a matrix with errors in its rows. Two steps with
        # the residuals of A itself take their effect out.
        nonlocal products
        space.locked = space.locked[:, :0]
        for _ in range(2):
            w, _, U, res = pairs
            if products + w.size > maxiter * m:
                break
            MU = solver.mass(U)
            products += w.size
            Y = U
            for r in (np.array(solver.A @ U) - MU * w).T:
                y, _, before, after = space.orth(Y, scale_power2(solver.solve(r), exponent))
                if after > 1e-10 * before:
                    Y = np.column_stack((Y, y / after))
            V = _extract(solver, Y)[2]
            same = np.argsort(-_lengths(MU.conj().T @ V), kind="stable")[:w.size]
            # The corrections can be stiff and spoil the small eigenvalues of
            # the large projection. Project once more without them.
            trial = _extract(solver, V[:, np.sort(same)])
            bound = limits(*trial[:3])
            # They can also blur soft pairs that were exact.
            rounded = 2 * np.finfo(float).eps * solver.rounding(trial[2])
            if np.any(trial[3] > np.minimum(bound, 2 * res + rounded)):
                break
            pairs, limit = trial, bound
        return pairs, limit

    def inverse(b):
        nonlocal products
        products += 1
        return solver.solve(b)

    def far(U):
        # From far away the search cannot tell eigenvalues of the size of A
        # apart. A few stiff rows or a pair in the kernel of A do not matter.
        def blurred(x):
            a, b = (solver.products(name, x[:, None])[:, 0] for name in ("A", "M"))
            rows = (a < 1e-10 * abs(sigma) * b) | (reach < 1e-10)
            return rows if la.norm(rows * b) > .5 * la.norm(b) else rows & False

        if not any(blurred(u).any() for u in U.T):
            return False
        if products + 3 > maxiter * m:
            return True
        y = space.random()
        for _ in range(3):
            y = y - U @ (U.conj().T @ solver.mass(y))
            y = scale_power2(inverse(solver.mass(y / la.norm(y))), exponent)
        y = y - U @ (U.conj().T @ solver.mass(y))
        rows = blurred(y)
        if not rows.any():
            return False
        # Nothing is left to tell apart when these eigenvalues are all the same,
        # or differ by less than the rounding errors of A and of the distances.
        Ay, My = np.array(solver.A @ y)[rows], solver.mass(y)[rows]
        if not My.any():    # the mass can cancel in rows without stiffness
            return False
        rest = Ay - My * (np.vdot(My, Ay) / np.vdot(My, My))
        level = 64 * spread if reach < 1e-10 else min(spread, 100 * abs(sigma))
        errors = np.finfo(float).eps * level * la.norm(My)
        return bool(la.norm(rest) > errors)

    def order_open(pairs):
        # The errors in the rows of A - sigma M move the eigenvalues and may
        # change their order around sigma. Can one be closer than the k-th?
        if not solver.explicit:
            return False
        level = abs(solver.errors) or 2.    # the LU makes errors of its own
        eps = np.finfo(float).eps
        w, distance, U, _ = pairs
        mass = _lengths(solver.mass(U))
        moved = level * float(np.max(_lengths(solver.rows[:, None] * U) / mass))
        if solver.errors:
            solver.moved_by = moved
        last = np.argsort(distance, kind="stable")[k - 1]
        # Nothing is closer if the k-th value is at sigma up to rounding errors.
        # Those of a stiff pair are no measure for softer ones.
        rounded = 8 * eps * np.min(solver.blur(U) / mass)
        if distance[last] <= min(rounded, 1e-12 * solver.softest):
            return False
        # Without an added diagonal only parts of very different stiffness matter.
        if not solver.errors and (solver.stiffest < 1e3 * solver.softest
                                  or level * eps * solver.stiffest <= 1e-6 * distance[last]):
            return False
        near = float(distance[last]) * (1 - 1e-6)

        def outside(x):
            return x - U @ (U.conj().T @ solver.mass(x))

        y = outside(space.random())
        if w.size < n - 1:
            if near + 2 * moved > np.max(distance):
                return True
            if products + 3 > maxiter * m:
                return True
            # Stiff rows can move an eigenvalue farther that is not among these.
            # Inverse iteration weighted by the errors finds it.
            largest = float(np.max(solver.rows))
            weights = solver.rows / largest
            for _ in range(3):
                x = y / la.norm(y)
                y = outside(inverse(weights * x)) * (level * largest)
            if la.norm(np.sqrt(weights) * y) < .01 * la.norm(np.sqrt(weights) * x):
                return False
        y = outside(y / la.norm(y))
        rounded = 8 * eps * solver.blur(y[:, None])[0]
        return bool(la.norm(solver.difference(y))
                    < max(near * la.norm(solver.mass(y)), rounded))

    # The inverse equation and the original pencil have independent residual
    # tests, and only the latter uses the requested tol. Each search returns the
    # pairs whose inverse values are comparable, and the next one looks for the
    # rest in their complement.
    refinements = searches = 0
    peak = 0.
    wanted, complete, undecided = k, None, False
    while True:
        found = space.locked.shape[1]
        steps = min(m, n - found - 1)
        space.cycles, space.noise, space.drift = 0, 0., 0.
        budget = maxiter * m - products
        if budget >= 2 * steps:
            budget -= 3 if budget < PATIENCE * steps else 6    # for measure()
        out = trlan(apply, n - found, wanted - found, which="SA", m=steps,
                    maxiter=max(1, budget // steps),
                    v0=None if searches else v0, space=space, check_multiplicity=check)
        searches += 1
        restarts += out.restarts
        magnitudes = np.abs(out.eigenvalues)
        peak = max(peak, magnitudes[0])
        good = int(np.count_nonzero(magnitudes >= DEFER * magnitudes[0]))
        # The values behind the closest ones have not converged yet.
        kept = out.eigenvectors[:, :good] if out.converged else out.eigenvectors
        pairs = _extract(solver, np.hstack((space.locked, kept)))
        if found:
            # Eigenvalues of very different size spoil the small ones in one projection.
            apart = _merge(_extract(solver, space.locked, mix=False), _extract(solver, kept))
            if (np.count_nonzero(apart[3] <= limits(*apart[:3]))
                    > np.count_nonzero(pairs[3] <= limits(*pairs[:3]))):
                pairs = apart
        if not out.converged:
            limit = limits(*pairs[:3])
            break
        locked = space.locked
        before = products
        pairs, limit = refine(pairs)
        w, distance, U, res = pairs
        refinements += products - before
        if w.size == wanted and np.all(res <= limit):
            complete = pairs, limit
            too_far = far(U) or (solver.explicit and np.min(solver.roots) < LIGHTEST)
            undecided = too_far or order_open(pairs)
            if too_far or not undecided or wanted >= min(k + EXTRA, n - 1):
                break
            wanted = min(2 * wanted - k + 1, n - 1)
            space.locked = U
            if maxiter * m - products < min(m, n - U.shape[1] - 1):
                break
            continue
        # A residual larger than the distance leaves the order next to sigma open.
        order = np.lexsort((res > limit,
                            np.where(distance * _lengths(solver.mass(U)) <= res, 0., distance)))
        passed = np.cumprod(res[order] <= limit[order]).sum()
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
    if complete is not None:
        pairs, limit = complete
        if solver.moved_by > 1e-12 * solver.softest:
            before = products
            pairs, limit = polish(pairs, limit)
            refinements += products - before
        order = np.sort(np.argsort(pairs[1], kind="stable")[:k])
        pairs, limit = tuple(x[..., order] for x in pairs), limit[order]
    w, distance, U, res = pairs
    # Rounding has changed the pairs since the projection.
    res = np.maximum(res, _lengths(np.array(solver.A @ U) - solver.mass(U) * w))
    ok = res <= limit
    if tol is None and solver.explicit:
        ok &= solver.row_errors(w, distance, U) <= ROW_TOL
    finished = complete is not None
    spent = not finished and (not out.converged or (w.size < k and bool(ok.all())))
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
    `|A x - lambda M x| <= tol`. By default the limit is `1e-8 |lambda| |M x|`,
    or `1e-12` times the larger norm of `|A| |x|` and `|sigma| |M| |x|`, with
    entrywise absolute values, for eigenvalues close to zero. `|lambda - sigma|`
    or the width of the spectrum replaces `|lambda|` where it is smaller, down to
    `1e-12 |lambda|`, and the second limit stays below `1e-6` times the width or ten
    rounding errors. Pairs above the limit are left out with a warning, and
    `info["converged"]` is then false. So it is when rounding errors leave open which
    eigenvalues are the closest, as for a shift that is `1e10` times farther away than
    the spectrum is wide.
    """
    if getattr(A, "layout", None) is not None:
        raise TypeError("near does not take row-distributed operators")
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
