# SPDX-License-Identifier: LGPL-2.1-only
"""Shift-and-invert Lanczos for eigenpairs nearest a real shift."""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from schurilu._operators import scale_power2
from schurilu.eigen._evsl._operators import as_operator
from schurilu.eigen._hermitian import complex_output, hermitian_mode, hermitian_pencil
from schurilu.eigen._params import (
    check_int, check_pencil, check_positive, check_real, check_spd, component_maximum,
    is_operator, residual_limits, scaled_start)
from schurilu.eigen._result import EigResult
from schurilu.eigen._shift import ShiftSolver
from schurilu.eigen.linalg import trlan


class _ShiftSpace:
    """Use the M inner product and order inverse Ritz values by magnitude."""

    def __init__(self, solver, n, seed):
        self.solver = solver
        self.layout = solver.layout
        self.nloc = n if self.layout is None else self.layout.nloc
        self.rng = np.random.default_rng(seed)
        self.dtype = np.dtype(solver.A.dtype)

    def _draw(self):
        seed = int(self.rng.integers(2**63 - 1))
        if self.layout is None:
            return np.random.default_rng(seed).random(self.nloc) - .5
        return self.layout.random(seed) - .5

    def random(self):
        return self._draw() + 1j * self._draw() if self.dtype.kind == "c" else self._draw()

    def dot(self, X, Y):
        return X.conj().T @ Y if self.layout is None else self.layout.dot(X, Y)

    def norm(self, x):
        q = np.real(self.dot(x, self.solver.mass(x)))
        if not np.isfinite(q) or q < 0:
            raise ValueError("M must be positive definite with finite products")
        return np.sqrt(q)

    def lengths(self, X):
        """Euclidean column norms."""
        return (np.hypot.reduce(np.abs(X), axis=0) if self.layout is None
                else self.layout.column_norms(X))

    def orth(self, Q, x):
        Mx = self.solver.mass(x)
        before = np.real(self.dot(x, Mx))
        if not np.isfinite(before) or before < 0:
            raise ValueError("M must be positive definite with finite products")
        norm = np.sqrt(before)
        h = np.zeros(Q.shape[1], dtype=self.dtype)
        after = norm
        # Usually two passes suffice. When A is close to a multiple of M the
        # rest consists of rounding errors and takes a few more.
        for _ in range(5):
            last = after
            correction = self.dot(Q, Mx)
            x = x - Q @ correction
            h = h + correction
            Mx = self.solver.mass(x)
            after = np.sqrt(max(0., np.real(self.dot(x, Mx))))
            if not after < last / np.sqrt(2.):
                break
        return x, h, norm, after

    def project(self, H, G=None):
        """Solve a small (generalized) problem once on the root."""
        def solve():
            if self.layout is not None and self.layout.rank:
                return None
            return la.eigh(H, G)

        if self.layout is None:
            return solve()
        result = self.layout.checked("near projection", solve)
        return self.layout.comm.bcast(result, root=0)

    def eigh(self, H):
        # TRLan keeps the leading columns. A deterministic tie break avoids
        # oscillating between ±theta when the shift bisects two eigenvalues.
        w, Z = self.project(H)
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


def _start(v0, nloc, dtype):
    if dtype.kind == "c":
        return complex_output(v0, "v0", nloc)
    v = np.asarray(v0)
    if v.shape != (nloc,) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError(f"v0 must be a finite real vector of length {nloc}")
    return np.array(v, dtype=np.float64, copy=True)


def _extract(space, V):
    """Compute Ritz pairs and true residuals without mapping tiny inverse values back."""
    solver = space.solver
    H = space.dot(V, solver.A @ V)
    G = space.dot(V, solver.mass(V))
    w, Z = space.project(.5 * H + .5 * H.conj().T, .5 * G + .5 * G.conj().T)
    U = V @ Z
    R = np.array(solver.A @ U, copy=True) - solver.mass(U) * w
    return w, U, space.lengths(R)


def _near(solver, options, v0):
    """Common sequential and MPI iteration. Return only verified pairs."""
    k, sigma, m, tol, shift_tol, maxiter, seed, check, eigvecs = options
    n = solver.A.shape[0]
    space = _ShiftSpace(solver, n, seed)
    layout = space.layout
    if v0 is not None:
        if layout is None:
            v0 = _start(v0, n, space.dtype)
        else:
            v0 = layout.checked("near start", _start, v0, space.nloc, space.dtype)
        v0 = scaled_start(v0, layout)

    # A change of spectral units scales the inverse in the opposite
    # direction. Estimate its scale from the first solve, then keep the
    # same power of two for every product, including independent restarts.
    # This needs no extra solve and leaves the order by magnitude unchanged.
    exponent = None

    def apply(x):
        nonlocal exponent
        y = solver.solve(sigma, solver.mass(x))
        if exponent is None:
            peaks = np.array([component_maximum(x), component_maximum(y)])
            if layout is not None:
                peaks = layout.max(peaks)
            powers = np.frexp(peaks)[1]
            exponent = int(powers[0] - powers[1])
        return scale_power2(y, exponent)

    # The dimensionless inverse iteration and the original pencil have
    # independent residual tests. Only the latter uses the requested tol.
    inverse_tol = 1.e-12
    out = trlan(apply, n, k, which="SA", m=m, tol=inverse_tol, maxiter=maxiter,
                v0=v0, space=space, check_multiplicity=check, check_residuals=False)
    w, U, res = _extract(space, out.eigenvectors)
    products = out.matvecs
    if tol is None:
        # The solves only see values next to sigma. One product with a random
        # vector supplies the size of A.
        x = space.random()[:, None]
        size = float((space.lengths(np.array(solver.A @ x)) / space.lengths(x))[0])

    def limits(w, U):
        if tol is not None:
            return np.full(len(w), tol)
        return residual_limits(w, size * space.lengths(U), space.lengths(solver.mass(U)),
                               spread=np.abs(w - sigma))

    limit = limits(w, U)
    # A small residual in the inverse equation may still be magnified
    # by A - sigma M. Refine the block without exceeding the solve budget.
    for _ in range(2):
        if not out.converged or np.all(res <= limit) or products + k > maxiter * m:
            break
        Y = np.column_stack([apply(x) for x in U.T])
        products += k
        norms = np.array([space.norm(y) for y in Y.T])
        if not np.all(norms > 0):
            break
        try:
            mu, W, trial = _extract(space, Y / norms)
        except np.linalg.LinAlgError:
            break
        bound = limits(mu, W)
        if not (np.count_nonzero(trial <= bound) >= np.count_nonzero(res <= limit)
                and np.max(trial) < np.max(res)):
            break
        w, U, res, limit = mu, W, trial, bound
    ok = res <= limit
    converged = bool(out.converged and len(w) == k and ok.all())
    info = dict(method="shift-invert", sigma=sigma, k=k, seed=seed,
                tol=float(np.max(limit, initial=0.)), m=m,
                shift_solver=solver.report(), inverse_tol=inverse_tol,
                inverse_scale_exponent=exponent, nconv=int(ok.sum()),
                converged=converged, matvecs=products, restarts=out.restarts,
                refinement_solves=products - out.matvecs,
                check_multiplicity=check, generalized=solver.M is not None,
                hermitian=space.dtype.kind == "c", dtype=space.dtype.name,
                status="converged" if converged else
                ("residual_rejected" if not ok.all() else "budget_exhausted"))
    return w[ok], U[:, ok] if eigvecs else None, res[ok], info


def _warn_near(info):
    if not info["converged"]:
        warnings.warn("shift-invert Lanczos did not converge, returning validated pairs only",
                      RuntimeWarning, stacklevel=3)


def near(A: Any, k: int, sigma: float, *, M: Any = None, n: Optional[int] = None,
         solve_shift: Any = None, shift_tol: float = 1e-8, tol: Optional[float] = None,
         m: Optional[int] = None, maxiter: int = 100, seed: int = 0, v0: Any = None,
         check_multiplicity: bool = True, eigvecs: bool = True, hermitian: bool = False) -> EigResult:
    """Find the k closest eigenvalues to sigma and return them in ascending order.

    Set hermitian=True for complex128 Hermitian products. The symmetric
    or Hermitian pencil has positive definite mass M (identity by
    default). The shift must be outside the spectrum as a set, but can be
    between two eigenvalues. Supply a callable solve_shift(z, rhs) for
    operators, solving (A - z M) x = rhs. Explicit matrices default to a
    single reusable sparse LU. A plain product callback for A requires n.

    TRLan uses the M inner product on a power-of-two multiple of
    (A - sigma M)^(-1) M. The exponent is estimated from the first
    solve and reported as info["inverse_scale_exponent"]. Its subspace
    parameter satisfies k <= m < n. Each shifted solve has a relative
    residual check (shift_tol). Final pairs are checked independently in
    the original pencil. By default ‖A x - λ M x‖ may be at most
    1e-8 |λ| ‖M x‖, or 1e-12 ‖A‖ ‖x‖ close to zero, with ‖A‖ estimated from
    one product. |λ - sigma| replaces |λ| if it is smaller, down to 1e-12 |λ|. A given tol is absolute. info["tol"] holds the largest limit
    in use. Inspect info["converged"] even when all k residuals passed.
    """
    if getattr(A, "layout", None) is not None:
        raise TypeError("use eigen.mpi.near for a row-distributed operator")
    if n is not None:
        n = check_int(n, "n", 1)
    if hermitian_mode(hermitian):
        A, M = hermitian_pencil(A, M, n)
    elif is_operator(A) or is_operator(M):
        A = as_operator(A, n, "A")
        M = as_operator(M, A.shape[0], "M")
        if M is not None and M.shape != A.shape:
            raise ValueError("M and A must have the same shape")
        if sp.issparse(M):
            check_spd(M)
    else:
        A, M = check_pencil(A, M)
    if n is not None and A.shape[0] != n:
        raise ValueError("n must match the operator size")
    options = _near_options(A.shape[0], k, sigma, m, tol, shift_tol, maxiter, seed,
                            check_multiplicity, eigvecs)
    solver = ShiftSolver(A, M, solve_shift, shift_tol)
    result = EigResult(*_near(solver, options, v0))
    _warn_near(result.info)
    return result
