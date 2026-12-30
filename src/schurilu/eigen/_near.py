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
# Smaller inverse Ritz values, relative to the largest, wait for a search in the
# complement of the pairs already found.
DEFER = 1e-3


class _ShiftedSolver:
    """Checked solves with A - sigma M, by one sparse LU or by the caller's function."""

    def __init__(self, A, M, sigma, callback, tol):
        if callback is None and not (sp.issparse(A) and (M is None or sp.issparse(M))):
            raise ValueError("solve_shift is required for a matrix-free shifted system")
        if callback is not None and not callable(callback):
            raise TypeError("solve_shift must be a callable solve_shift(z, rhs)")
        self.A, self.M, self.sigma, self.callback, self.tol = A, M, sigma, callback, tol
        self.dtype = np.dtype(A.dtype)
        self.solves, self.worst, self.moved_by, self.slack = 0, 0., 0., 0.
        if callback is None:
            self.lu = self._factor()

    def _factor(self):
        # Row sums bound the 2-norm of a Hermitian matrix.
        M = sp.eye(self.A.shape[0], format="csr") if self.M is None else self.M
        size, mass = (float(np.max(np.asarray(abs(X).sum(axis=1)))) for X in (self.A, M))
        rounding = np.finfo(float).eps * size + np.finfo(float).eps * abs(self.sigma) * mass
        # Close to an eigenvalue the solution is large. A backward stable
        # solve then leaves a residual of about this much per unit of it.
        self.slack = 128 * rounding
        for step in (0, 8, -8, 32):
            self.moved_by = step * rounding / mass
            try:
                return splu((self.A - (self.sigma + self.moved_by) * M).tocsc())
            except RuntimeError as exc:
                error = exc
        raise ValueError(f"could not factor A - sigma M at sigma={self.sigma}: {error}")

    def mass(self, X):
        return X if self.M is None else np.array(self.M @ X)

    def solve(self, b):
        rhs = np.array(b, dtype=self.dtype)
        x = np.asarray(self.lu.solve(rhs) if self.callback is None
                       else self.callback(self.sigma, rhs))
        if x.shape != b.shape or x.dtype.kind not in "iufc":
            raise ValueError(f"solve_shift must return a numeric array of shape {b.shape}")
        if self.dtype.kind == "f" and np.iscomplexobj(x):
            if x.imag.any():
                raise ValueError("solve_shift must return real values")
            x = x.real
        x = np.array(x, dtype=self.dtype)
        if not np.isfinite(x).all():
            raise ValueError("solve_shift returned non-finite values")
        r = np.array(self.A @ x) - self.sigma * self.mass(x) - b
        error, size = la.norm(r), la.norm(b)
        # A zero right-hand side has an absolute residual.
        relative = error / size if size else error
        if not error <= self.tol * (size or 1.) + self.slack * la.norm(x):
            raise ValueError(f"solve_shift at sigma={self.sigma} failed the residual check "
                             f"({relative:.3g} > shift_tol={self.tol:.3g})")
        self.solves += 1
        self.worst = max(self.worst, float(relative))
        return x

    def report(self):
        return dict(method="sparse_lu" if self.callback is None else "callback",
                    tolerance=self.tol, solves=self.solves, moved_by=self.moved_by,
                    max_relative_residual=self.worst)


class _ShiftSpace:
    """Use the M inner product and order inverse Ritz values by magnitude.

    Vectors stay M-orthogonal to the pairs in ``locked``.
    """

    def __init__(self, solver, n, seed):
        self.solver, self.nloc = solver, n
        self.rng = np.random.default_rng(seed)
        self.dtype = np.dtype(solver.A.dtype)
        self.locked = np.zeros((self.nloc, 0), dtype=self.dtype)
        self.noise = 0.    # relative error of an inverse Ritz value of size one

    def limits(self, theta, largest):
        """Residual limits in the inverse equation.

        A shift close to an eigenvalue gives inverse values of very different
        size. The largest hide the digits of the small ones.
        """
        size = np.abs(theta)
        late = size < DEFER * largest
        error = np.minimum(self.noise * size, .1) * size
        return np.where(late, DEFER * largest, np.maximum(INVERSE_TOL * size, error))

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
        order = np.argsort(-np.abs(w), kind="stable")
        mag = np.abs(w[order])
        ties = np.diff(mag) < -64 * np.finfo(float).eps * mag[:-1]
        for block in np.split(order, np.flatnonzero(ties) + 1):
            block.sort()
        return w[order], Z[:, order]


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
        if v.shape != (n,) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
            raise ValueError(f"v0 must be a finite real vector of length {n}")
        v = np.array(v, dtype=np.float64)
    if not v.any():
        raise ValueError("v0 must be nonzero")
    return scale_power2(v, -int(np.frexp(component_maximum(v))[1]))


def _extract(solver, V):
    """Compute Ritz pairs and true residuals without mapping tiny inverse values back."""
    H = V.conj().T @ (solver.A @ V)
    G = V.conj().T @ solver.mass(V)
    w, Z = la.eigh(.5 * H + .5 * H.conj().T, .5 * G + .5 * G.conj().T)
    U = V @ Z
    R = np.array(solver.A @ U, copy=True) - solver.mass(U) * w
    return w, U, _lengths(R)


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
            with np.errstate(over="ignore", under="ignore"):
                space.noise = float(np.ldexp(rounding, -exponent))
        return scale_power2(y, exponent)

    # The solves only see values next to sigma. One product with a random
    # vector supplies the sizes of A and M.
    x = space.random()[:, None]
    size = float(_lengths(solver.A @ x)[0] / _lengths(x)[0])
    mass = float(_lengths(solver.mass(x))[0] / _lengths(x)[0])
    # The rounding errors of the solves move an eigenvalue by about this much.
    rounding = 64 * np.finfo(float).eps * (size / max(mass, np.finfo(float).tiny) + abs(sigma))

    def limits(w, U):
        if tol is not None:
            return np.full(len(w), tol)
        return residual_limits(w, size * _lengths(U), _lengths(solver.mass(U)),
                               spread=np.abs(w - sigma))

    def refine(w, U, res, limit):
        # A small residual in the inverse equation may still be magnified by
        # A - sigma M. Refine the block without exceeding the solve budget.
        def worst(res, limit):
            return np.max(res / np.maximum(limit, np.finfo(float).tiny))

        for _ in range(2):
            if np.all(res <= limit) or products + len(w) > maxiter * m:
                break
            Y = np.column_stack([apply(x) for x in U.T])
            norms = np.array([space.norm(y) for y in Y.T])
            if not np.all(norms > 0):
                break
            try:
                mu, W, trial = _extract(solver, Y / norms)
            except np.linalg.LinAlgError:
                break
            bound = limits(mu, W)
            if not (np.count_nonzero(trial <= bound) >= np.count_nonzero(res <= limit)
                    and worst(trial, bound) < worst(res, limit)):
                break
            w, U, res, limit = mu, W, trial, bound
        return w, U, res, limit

    # The inverse equation and the original pencil have independent residual
    # tests, and only the latter uses the requested tol. Each search returns the
    # pairs whose inverse values are comparable, and the next one looks for the
    # rest in their complement.
    refinements = searches = 0
    finished = False
    while True:
        found = space.locked.shape[1]
        steps = min(m, n - found - 1)
        out = trlan(apply, n - found, k - found, which="SA", m=steps,
                    maxiter=max(1, (maxiter * m - products) // steps),
                    v0=None if searches else v0, space=space, check_multiplicity=check)
        searches += 1
        restarts += out.restarts
        magnitudes = np.abs(out.eigenvalues)
        good = found + int(np.count_nonzero(magnitudes >= DEFER * magnitudes[0]))
        w, U, res = _extract(solver, np.hstack((space.locked, out.eigenvectors)))
        order = np.argsort(np.abs(w - sigma), kind="stable")
        if not out.converged:
            limit = limits(w, U)
            break
        first = np.sort(order[:good])
        before = products
        w, U, res, limit = refine(w[first], U[:, first], res[first], limits(w[first], U[:, first]))
        refinements += products - before
        finished = good == k and bool(np.all(res <= limit))
        if finished:
            break
        # Rounding errors next to sigma can hide the pairs behind the closest.
        distance = np.abs(w - sigma)
        distance[distance <= 10 * rounding] = 0.
        order = np.lexsort((res > limit, distance))
        passed = np.cumprod(res[order] <= limit[order]).sum()
        if passed <= found or maxiter * m - products < min(m, n - passed - 1):
            break
        space.locked = U[:, order[:passed]]
    ok = res <= limit
    converged = bool(finished and ok.all())
    info = dict(method="shift-invert", sigma=sigma, k=k, seed=seed,
                tol=float(np.max(limit, initial=0.)), m=m,
                shift_solver=solver.report(), inverse_tol=INVERSE_TOL,
                inverse_scale_exponent=exponent, nconv=int(ok.sum()),
                converged=converged, matvecs=products, restarts=restarts,
                searches=searches, refinement_solves=refinements,
                check_multiplicity=check, generalized=solver.M is not None,
                hermitian=space.dtype.kind == "c", dtype=space.dtype.name,
                status="converged" if converged else
                ("residual_rejected" if not ok.all() else "budget_exhausted"))
    return w[ok], U[:, ok] if eigvecs else None, res[ok], info


def near(A: Any, k: int, sigma: float, *, M: Any = None, n: Optional[int] = None,
         solve_shift: Any = None, shift_tol: float = 1e-8, tol: Optional[float] = None,
         m: Optional[int] = None, maxiter: int = 100, seed: int = 0, v0: Any = None,
         check_multiplicity: bool = True, eigvecs: bool = True,
         hermitian: bool = False) -> EigResult:
    """Find the k eigenvalues closest to sigma and return them in ascending order.

    `A` is real symmetric, or complex Hermitian with `hermitian=True`, and the
    mass `M` positive definite (identity by default). The shift can lie on an
    eigenvalue. Explicit matrices use one sparse LU of `A - sigma M`, which
    moves a singular shift by a few rounding errors. For operators pass
    `solve_shift(z, rhs)`, which solves `(A - z M) x = rhs`, and for a plain
    function `A` also `n`.

    Thick-restart Lanczos runs on `(A - sigma M)^-1 M` in the inner product of
    `M`, with `m` steps per cycle (`k <= m < n`). Each solve must reach the
    relative residual `shift_tol`. Every returned pair satisfies
    `|A x - lambda M x| <= tol`. By default the limit is `1e-8 |lambda| |M x|`,
    or `1e-12 |A| |x|` for eigenvalues close to zero, with `|lambda - sigma|`
    in place of `|lambda|` where it is smaller, down to `1e-12 |lambda|`.
    Pairs above the limit are left out with a warning, and
    `info["converged"]` is then false.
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
