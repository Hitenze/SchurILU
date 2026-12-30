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
# Smaller inverse Ritz values, relative to the largest, wait for a search in the
# complement of the pairs already found.
DEFER = 1e-3


class _ShiftedSolver:
    """Checked solves with A - sigma M, by an LU or by the caller's function."""

    def __init__(self, A, M, sigma, callback, tol):
        if callback is None and not (sp.issparse(A) and (M is None or sp.issparse(M))):
            raise ValueError("solve_shift is required for a matrix-free shifted system")
        if callback is not None and not callable(callback):
            raise TypeError("solve_shift must be a callable solve_shift(z, rhs)")
        self.A, self.M, self.sigma, self.callback, self.tol = A, M, sigma, callback, tol
        self.dtype = np.dtype(A.dtype)
        self.solves, self.worst, self.moved_by = 0, 0., 0.
        self.moves, self.typical = 0, 0.
        self.absolute, self.signs = {}, np.random.default_rng(0)
        if callback is None:
            self.lu = self._factor()

    def _factor(self):
        # Row sums bound the 2-norm of a Hermitian matrix.
        M = sp.eye(self.A.shape[0], format="csr") if self.M is None else self.M
        size, mass = (np.asarray(abs(X).sum(axis=1)).ravel() for X in (self.A, M))
        eps = np.finfo(float).eps
        rounding = eps * size + eps * abs(self.sigma) * mass
        # A singular matrix needs a shift that moves by the rounding errors.
        # A few huge entries should not take it past eigenvalues, so start
        # with a typical row.
        move = 8 * (rounding / mass)[rounding > 0]
        step, last = (float(np.median(move)), float(np.max(move))) if move.size else (eps, eps)
        self.typical = step
        while True:
            try:
                return self._shifted(M)
            except (RuntimeError, la.LinAlgWarning) as exc:
                if abs(self.moved_by) > 1000 * last:
                    raise ValueError(f"could not factor A - sigma M at sigma={self.sigma}: "
                                     f"{exc}") from exc
            self.moved_by = -16 * self.moved_by if self.moved_by else step

    def _shifted(self, M):
        return _lu(self.A - (self.sigma + self.moved_by) * M)

    def move(self, distance):
        """Factor again a little off the shift, on alternating sides.

        An eigenvalue at the shift leaves the solves no digits.
        """
        if self.callback is not None or self.moves == 3:
            return False
        M = sp.eye(self.A.shape[0], format="csr") if self.M is None else self.M
        self.moves += 1
        self.moved_by = distance * self.moves * (-1) ** (self.moves + 1)
        try:
            self.lu = self._shifted(M)
        except (RuntimeError, la.LinAlgWarning):
            return self.move(distance)
        return True

    def rounding(self, U, matrix="A"):
        """Norms of |A| |u|, the rounding errors of A u in units of eps.

        A few huge entries set the norm of A. They only count where they meet
        entries of u that are not small, so that an error there shows.
        """
        X = getattr(self, matrix)
        if X is None:
            return _lengths(U)
        if not sp.issparse(X):
            # Random signs prevent cancellation in the rows of an operator.
            signs = self.signs.choice([-1., 1.], size=U.shape)
            return _lengths(np.array(X @ (signs * U)))
        if matrix not in self.absolute:
            self.absolute[matrix] = abs(X)
        return _lengths(self.absolute[matrix] @ np.abs(U))

    def _backward_stable(self, x, error):
        shift = abs(self.sigma + self.moved_by)
        size = self.rounding(x[:, None])[0] + shift * self.rounding(x[:, None], "M")[0]
        return error <= 128 * np.finfo(float).eps * size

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
        return b - (np.array(self.A @ x) - (self.sigma + self.moved_by) * self.mass(x))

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


def _lu(S):
    """The solve with S. Many entries are faster as a dense matrix."""
    if S.nnz < .2 * S.shape[0]**2:
        return splu(S.tocsc()).solve
    with warnings.catch_warnings():
        warnings.simplefilter("error", la.LinAlgWarning)
        factors = la.lu_factor(S.toarray(), overwrite_a=True)
    return lambda b: la.lu_solve(factors, b)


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
                         np.clip(self.noise, INVERSE_TOL * size,
                                 np.maximum(WORST_TOL, moves) * size))
        return error, np.maximum(error, moves * size)

    def random(self):
        x = self.rng.random(self.nloc) - .5
        if self.dtype.kind == "c":
            x = x + 1j * (self.rng.random(self.nloc) - .5)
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
        apart = np.diff(w) > 64 * eps * np.abs(w[1:]) + 4 * eps * np.max(np.abs(w))
        for group in np.split(np.arange(w.size), np.flatnonzero(apart) + 1):
            if group.size > 1:
                Z[:, group] = _last_row_in_one_column(Z[:, group])
        order = np.argsort(-np.abs(w), kind="stable")
        mag = np.abs(w[order])
        ties = np.diff(mag) < -64 * np.finfo(float).eps * mag[:-1]
        for block in np.split(order, np.flatnonzero(ties) + 1):
            block.sort()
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


def _extract(solver, V):
    """Ritz values, their distances from sigma, vectors and true residuals."""
    sigma = solver.sigma
    MV = solver.mass(V)
    AV = np.array(solver.A @ V)
    # An offset common to all eigenvalues hides their differences in the
    # projection. Subtract the shift unless it is the larger part.
    B = AV - sigma * MV
    shift = sigma if la.norm(_lengths(B)) < la.norm(_lengths(AV)) else 0.
    if not shift:
        B = AV
    H = V.conj().T @ B
    G = V.conj().T @ MV
    w, Z = la.eigh(.5 * H + .5 * H.conj().T, .5 * G + .5 * G.conj().T)
    residuals = _lengths(B @ Z - (MV @ Z) * w)
    return w + shift, np.abs(w + (shift - sigma)), V @ Z, residuals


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
        return residual_limits(w, rounded, _lengths(solver.mass(U)), spread=distance)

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

    # The inverse equation and the original pencil have independent residual
    # tests, and only the latter uses the requested tol. Each search returns the
    # pairs whose inverse values are comparable, and the next one looks for the
    # rest in their complement.
    refinements = searches = 0
    finished = False
    while True:
        found = space.locked.shape[1]
        steps = min(m, n - found - 1)
        space.cycles, space.noise, space.drift = 0, 0., 0.
        budget = maxiter * m - products
        if budget >= 2 * steps:
            budget -= 3    # for measure()
        out = trlan(apply, n - found, k - found, which="SA", m=steps,
                    maxiter=max(1, budget // steps),
                    v0=None if searches else v0, space=space, check_multiplicity=check)
        searches += 1
        restarts += out.restarts
        magnitudes = np.abs(out.eigenvalues)
        good = int(np.count_nonzero(magnitudes >= DEFER * magnitudes[0]))
        # The values behind the closest ones have not converged yet.
        kept = out.eigenvectors[:, :good] if out.converged else out.eigenvectors
        pairs = _extract(solver, np.hstack((space.locked, kept)))
        if not out.converged:
            limit = limits(*pairs[:3])
            break
        locked = space.locked
        before = products
        pairs, limit = refine(pairs)
        w, distance, U, res = pairs
        refinements += products - before
        finished = w.size == k and bool(np.all(res <= limit))
        if finished:
            break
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
            if (space.drift * magnitudes[0] <= 1e-2
                    or not solver.move(float(np.ldexp(16 * float(space.drift), exponent or 0)))):
                break
        if maxiter * m - products < min(m, n - space.locked.shape[1] - 1):
            break
    w, distance, U, res = pairs
    ok = res <= limit
    spent = not out.converged or (w.size < k and bool(ok.all()))
    # After a move of the shift the search is complete around the new one only.
    moved = abs(solver.moved_by)
    around = np.max(np.abs(w - sigma - solver.moved_by), initial=0.) - moved
    missed = moved > 0 and bool(
        np.max(distance, initial=0.) * (1 - 1e-6) > around + 4 * solver.typical)
    converged = bool(finished and ok.all() and not missed)
    info = dict(method="shift-invert", sigma=sigma, k=k, seed=seed,
                tol=float(np.max(limit, initial=0.)), m=m,
                shift_solver=solver.report(), inverse_tol=INVERSE_TOL,
                inverse_scale_exponent=exponent, nconv=int(ok.sum()),
                converged=converged, matvecs=products, restarts=restarts,
                searches=searches, refinement_solves=refinements,
                check_multiplicity=check, generalized=solver.M is not None,
                hermitian=space.dtype.kind == "c", dtype=space.dtype.name,
                status="converged" if converged else
                ("budget_exhausted" if spent else "shift_moved" if missed and ok.all()
                 else "residual_rejected"))
    return w[ok], U[:, ok] if eigvecs else None, res[ok], info


def near(A: Any, k: int, sigma: float, *, M: Any = None, n: Optional[int] = None,
         solve_shift: Any = None, shift_tol: float = 1e-8, tol: Optional[float] = None,
         m: Optional[int] = None, maxiter: int = 100, seed: int = 0, v0: Any = None,
         check_multiplicity: bool = True, eigvecs: bool = True,
         hermitian: bool = False) -> EigResult:
    """Find the k eigenvalues closest to sigma and return them in ascending order.

    `A` is real symmetric, or complex Hermitian with `hermitian=True`, and the
    mass `M` positive definite (identity by default). The shift can lie on an
    eigenvalue. Explicit matrices use an LU of `A - sigma M`. When this matrix
    is singular up to rounding errors, the shift moves by a small multiple of
    them. For operators pass `solve_shift(z, rhs)`, which solves
    `(A - z M) x = rhs`, and for a plain function `A` also `n`.

    Thick-restart Lanczos runs on `(A - sigma M)^-1 M` in the inner product of
    `M`, with `m` steps per cycle (`k <= m < n`). Each solve must reach the
    relative residual `shift_tol`, and a caller's solver is applied up to three
    more times to correct its result. Every returned pair satisfies
    `|A x - lambda M x| <= tol`. By default the limit is `1e-8 |lambda| |M x|`,
    or the norm of `1e-12 |A| |x|` with entrywise absolute values for
    eigenvalues close to zero. `|lambda - sigma|` replaces `|lambda|` where it
    is smaller, down to `1e-12 |lambda|`. Pairs above the limit are left out
    with a warning, and `info["converged"]` is then false. So it is when the
    shift had to move past possible eigenvalues.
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
    solver = _ShiftedSolver(A, M, options[1], solve_shift, options[4])
    result = EigResult(*_near(solver, options, v0))
    if not result.info["converged"]:
        warnings.warn("shift-invert Lanczos did not converge, returning validated pairs only",
                      RuntimeWarning, stacklevel=2)
    return result
