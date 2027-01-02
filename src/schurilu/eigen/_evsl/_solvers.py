# SPDX-License-Identifier: LGPL-2.1-only
"""Filtered eigensolvers for one slice ``[a, b]``.

``f`` is a filter whose value is at least ``f.bar``
exactly on ``[a, b]``.  Each solver builds a B-orthonormal basis of a space
where ``f(B^{-1}A)`` has its large eigenvalues, then ends with a Rayleigh-Ritz
step on ``(A, B)`` over the Ritz vectors with filter value ``>= bar`` and keeps
the pairs whose eigenvalue lies in ``[a, b]`` and whose residual
``||A x - lambda B x||_2`` (``x`` B-normalized) is below ``tol``.

If ``s`` orthonormal vectors are removed and the compression of ``f(B^{-1}A)`` to the
rest has no eigenvalue ``>= bar``, then at most ``s`` eigenvalues have a filter value
``>= bar`` (Cauchy interlacing), so none is missing if the vectors belong to ``s``
known eigenvalues. :func:`complete_slice` removes the pairs found and continues
until :class:`_Emptiness` shows this for the rest.

* :func:`lanczos_nr` -- Lanczos without restart, stopped when the sum of the
  wanted Ritz values of ``f`` stops changing (EVSL ChebLanNr);
* :func:`lanczos_tr` -- thick-restart Lanczos that keeps the wanted Ritz
  vectors (EVSL ChebLanTr);
* :func:`subspace_iteration` -- block subspace iteration (EVSL ChebSI).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import scipy.linalg as sla

from schurilu._operators import scale_power2
from schurilu.eigen._evsl._dos import BoundsError
from schurilu.eigen._evsl._ops import (EPS, NotPositiveDefiniteError, Pencil, borth, explicit,
                                      random_direction, random_start)


class _Emptiness:
    """Whether a Lanczos process shows that no eigenvalue is ``>= bar``.

    The components of the basis along an eigenvector ``u`` with eigenvalue ``mu`` are
    ``c phi_j(mu)`` with the Lanczos polynomials ``phi_j`` and ``c`` the component of
    the start vector, so ``c^2 sum_j phi_j(mu)^2 <= 1``.  Above all Ritz values every
    ``phi_j`` is positive and increasing.  An eigenvalue ``mu >= bar`` would
    therefore need ``c^2 <= 1 / sum_j phi_j(bar)^2``, while a random start vector has
    ``c^2`` near ``1/n``.  ``c^2 < 1e-12/n`` has a probability below 1e-6.
    """

    def __init__(self, bar: float, n: int):
        self.bar, self.goal = bar, 1e12 * n
        self.hit = False    # a Ritz value is >= bar
        self.restart()

    def restart(self) -> None:
        """Start again from a new random direction."""
        self.old, self.new, self.total, self.beta = 0., 1., 1., 0.

    def step(self, alpha: float, beta: float) -> bool:
        value = (self.bar - alpha) * self.new - self.beta * self.old
        if not value > 0.:
            self.hit = True
        if self.hit or not beta > 0.:
            return False
        self.old, self.new, self.beta = self.new, value / beta, beta
        self.total += self.new ** 2
        return self.total >= self.goal


@dataclass
class Sides:
    """Points whose side an eigenvalue must be on before its pair is accepted.

    An error below ``strict`` is always enough. The Rayleigh quotient of the final vector then
    decides.
    """

    points: Tuple[float, ...] = ()
    strict: float = 0.
    least: float = 0.
    slack: float = 0.

    def settled(self, pencil: Pencil, lam: np.ndarray, R: np.ndarray, own: np.ndarray
                ) -> np.ndarray:
        """Whether the residuals ``R`` exclude an eigenvalue on the other side."""
        if not self.points or not lam.size:
            return np.ones(lam.size, dtype=bool)
        away = np.min(np.abs(np.subtract.outer(self.points, lam)), axis=0)
        error = _error_bounds(pencil, R)
        # A value outside is dropped. Of an ill-conditioned mass matrix only what its vector
        # feels then counts.
        (a, b), slack = self.points[:2], self.slack + 10. * own
        outside = (own > 0.) & ((lam < a - slack) | (lam > b + slack))
        strict = np.where(outside, np.minimum(self.strict, self.least + 100. * own), self.strict)
        return (away > error) | (error < strict)


def quotient_errors(pencil: Pencil, lam: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Rounding errors of the quotients of ``X``, large if ``B`` is ill-conditioned there."""
    if not (explicit(pencil.A) and explicit(pencil.B)):
        return np.zeros(len(lam))
    Y = np.abs(X)
    a, b = (pencil.inner(Y, abs(C) @ Y) for C in (pencil.A, pencil.B))
    return 8. * EPS * (a + np.abs(lam) * b)


def _error_bounds(pencil: Pencil, R: np.ndarray) -> np.ndarray:
    """Norms of the residuals in ``B^{-1}``. An eigenvalue lies within them of each Ritz value."""
    if pencil.B is None:
        return pencil.norms(R)
    e = np.frexp(pencil.peak(R, axis=0))[1]
    R = scale_power2(R, -e)
    pencil.solves += R.shape[1] - 1
    return np.ldexp(np.sqrt(np.abs(pencil.inner(R, pencil.solve(R)))), e)


@dataclass
class SliceSolve:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    residuals: np.ndarray
    steps: int
    converged: bool
    candidates: int = 0      # Ritz values inside [a, b] before the residual test
    basis: Optional[np.ndarray] = None    # all converged vectors, also those outside
    empty: bool = False      # nothing with a filter value >= bar is left


def _empty(pencil: Pencil, steps: int = 0, converged: bool = True) -> SliceSolve:
    X = np.empty((pencil.nloc, 0), dtype=pencil.dtype)
    return SliceSolve(np.zeros(0), X, np.zeros(0), steps, converged, basis=X)


def _gram(pencil: Pencil, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``B Y`` and ``Y^H B Y``."""
    BY = pencil.bmul(Y)
    H = pencil.dot(Y, BY)
    return BY, 0.5 * (H + H.conj().T)


def _rayleigh_ritz(pencil: Pencil, Y: np.ndarray, a: float, b: float, tol: float,
                   sides: Sides = Sides()) -> SliceSolve:
    """Eigenpairs of ``(A, B)`` in span(Y) (Y nearly B-orthonormal) that pass the tests."""
    if Y.shape[1] == 0:
        return _empty(pencil)
    BY, H = _gram(pencil, Y)
    if np.max(np.abs(H - np.eye(len(H)))) > 1e-6:
        # Rounding made the basis dependent. Keep its independent part.
        w, U = pencil.small(sla.eigh, H)
        if w[0] < -1e-5 * abs(w).max():
            raise NotPositiveDefiniteError("B (the matrix M) is not positive definite")
        good = w > max(1e-10 * w[-1], -w[0])
        Y = _borthonormalize(pencil, Y @ (U[:, good] / np.sqrt(w[good])))
        # With an ill-conditioned B this is orthonormal only up to rounding errors.
        BY, H = _gram(pencil, Y)
    lam, Z, R = project(pencil, pencil.A @ Y, Y, BY, H)
    pencil.matvecs += Y.shape[1]
    X, res = Y @ Z, pencil.residual_norms(R)
    own = quotient_errors(pencil, lam, X)
    slack = 10 * EPS * max(abs(a), abs(b)) + 10 * own
    inside = (lam >= a - slack) & (lam <= b + slack)
    good = (res < tol) & sides.settled(pencil, lam, R, own)
    ok = inside & good
    return SliceSolve(lam[ok], X[:, ok], res[ok], 0, True, int(inside.sum()), X[:, good])


def _apply(pencil: Pencil, f: Any, v: np.ndarray, V: np.ndarray, BV: np.ndarray) -> Any:
    """``f(B^{-1}A) v`` orthogonalized against ``V``, see :func:`borth`.

    The filter is at most 1 on the spectrum up to rounding errors.
    """
    w = f.apply(pencil, v)
    if np.isfinite(pencil.peak(w)):
        out = borth(V, BV, w, pencil)
        if out[3] <= 2. + 8. * EPS * f.deg * (abs(f.cc) / f.dd + 1.):
            return out
    lo, hi = float(f.cc - f.dd), float(f.cc + f.dd)
    why = ", or the errors of the solves with M are too large" if pencil.solve_error > 1e-3 else ""
    raise BoundsError(f"bounds [{lo!r}, {hi!r}] do not enclose the spectrum{why}")


def _useful(theta: np.ndarray, S: np.ndarray, beta: float, bar: float) -> np.ndarray:
    """The Ritz values ``>= bar`` and converged ones not far below.

    The latter are eigenvalues close to the slice. :func:`complete_slice` is faster
    without them.
    """
    near = (theta > .2 * bar) & (abs(beta) * np.abs(S[-1]) < 1e-9)
    return (theta >= bar) | near


def project(pencil: Pencil, AY: np.ndarray, Y: np.ndarray, BY: np.ndarray, H: np.ndarray
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ritz values, coefficients and residuals in span(Y) with ``Y^H B Y = H``.

    ``A - c B`` is projected, since the errors of the small eigenproblem would grow
    with an offset ``c`` that all eigenvalues share.
    """
    c = float(pencil.total(np.vdot(Y[:, 0], AY[:, 0])).real / H[0, 0].real)
    AY = AY - c * BY
    G = pencil.total(Y.conj().T @ AY)
    G = 0.5 * (G + G.conj().T)
    try:
        mu, Z = pencil.small(sla.eigh, G, H)
    except np.linalg.LinAlgError:
        # Divide and conquer in some LAPACK versions fails for many equal eigenvalues.
        mu, Z = pencil.small(sla.eigh, G, H, driver="gv")
    return mu + c, Z, AY @ Z - (BY @ Z) * mu


def _tridiagonal(d: np.ndarray, e: np.ndarray, **options: Any) -> Any:
    try:
        return sla.eigh_tridiagonal(d, e, **options)
    except np.linalg.LinAlgError:
        # MRRR in some LAPACK versions fails for many equal eigenvalues.
        return sla.eigh_tridiagonal(d, e, lapack_driver="stev", **options)


def lanczos_nr(pencil: Pencil, f: Any, a: float, b: float, *, mlan: int, tol: float,
               rng: np.random.Generator, ntest: int = 30, cycle: int = 20,
               lock: Any = None, sides: Sides = Sides()) -> SliceSolve:
    """Lanczos without restart on ``f(B^{-1}A)``.

    ``lock = (X, BX)`` (B-orthonormal ``X``) keeps the Krylov space B-orthogonal
    to ``X``, so only eigenpairs not in span(X) can be found.
    """
    n = pencil.n
    nlock = 0 if lock is None else lock[0].shape[1]
    mlan = min(mlan, n - nlock)
    if mlan < 1:
        return _empty(pencil)
    # The locked vectors come first. Removing them in the same pass as the
    # Krylov basis keeps a direction at rounding level orthogonal to both.
    V = np.zeros((pencil.nloc, nlock + mlan + 1), dtype=pencil.dtype, order="F")
    BV = V if pencil.B is None else np.zeros_like(V)
    if lock is not None:
        V[:, :nlock], BV[:, :nlock] = lock
    V[:, nlock], BV[:, nlock] = random_direction(pencil, rng, V[:, :nlock], BV[:, :nlock])
    alpha = np.zeros(mlan)
    beta = np.zeros(mlan)
    tr0 = None
    k = 0
    converged = False
    test = _Emptiness(f.bar, n)
    empty = False
    for j in range(mlan):
        i = nlock + j
        w, Bw, h, nrm0, bt = _apply(pencil, f, V[:, i], V[:, :i + 1], BV[:, :i + 1])
        alpha[j] = h[i].real
        k = j + 1
        if k >= n - nlock:
            test.step(alpha[j], 0.)
            converged, empty = True, not test.hit
            break
        empty = test.step(alpha[j], bt)
        if empty:
            break
        if bt <= 1e-12 * max(nrm0, 1e-300):
            # Invariant subspace: continue with a fresh B-orthogonal direction.
            V[:, i + 1], BV[:, i + 1] = random_direction(pencil, rng, V[:, :i + 1], BV[:, :i + 1])
            beta[j] = 0.0
            test.restart()
        else:
            V[:, i + 1], BV[:, i + 1] = w / bt, Bw / bt
            beta[j] = bt
        # A full-band polynomial is the centred linear map, whose trace can
        # vanish at every step even while independent directions remain.
        if getattr(f, "kind", 0) == 3:
            continue
        if test.hit and (k == mlan or (k >= ntest and (k - ntest) % cycle == 0)):
            theta = pencil.small(_tridiagonal, alpha[:k], beta[:k - 1], eigvals_only=True)
            tr1 = float(theta[theta >= f.bar].sum())
            if tr0 is not None and abs(tr1 - tr0) < 2e-12:
                converged = True
                break
            tr0 = tr1
    if empty:
        out = _empty(pencil, k)
        out.empty = True
        return out
    theta, S = pencil.small(_tridiagonal, alpha[:k], beta[:k - 1])
    if k < n - nlock:
        S = S[:, _useful(theta, S, beta[k - 1], f.bar)]
    Y = V[:, nlock:nlock + k] @ S
    if lock is not None:
        Y = np.hstack([lock[0], Y])
    out = _rayleigh_ritz(pencil, Y, a, b, tol, sides)
    out.steps, out.converged = k, converged and len(out.eigenvalues) == out.candidates
    out.empty = k >= n - nlock and out.converged
    return out


def lanczos_tr(pencil: Pencil, f: Any, a: float, b: float, *, nev: int, mlan: int,
               max_its: int, tol: float, rng: np.random.Generator, ntest: int = 30,
               cycle: int = 20, sides: Sides = Sides()) -> SliceSolve:
    """Thick-restart Lanczos on ``f(B^{-1}A)``; ``max_its`` bounds the filter applications.

    A cycle ends before the basis is full if the sum of the wanted Ritz values stops changing,
    as in :func:`lanczos_nr`. If a wanted pair has not converged then, the cycle goes on, and
    this and later ones fill the basis.
    """
    n = pencil.n
    m = min(max(mlan, 2 * nev + 10), n)
    V = np.zeros((pencil.nloc, m + 1), dtype=pencil.dtype, order="F")
    BV = V if pencil.B is None else np.zeros_like(V)
    H = np.zeros((m + 1, m + 1), dtype=pencil.dtype)
    V[:, 0], BV[:, 0] = random_start(pencil, rng)
    start = 0
    its = 0
    last = None
    early = getattr(f, "kind", 0) != 3
    test = _Emptiness(f.bar, n)      # until the first restart
    while True:
        mm = min(m, start + max_its - its)
        tr0, steady, check = None, False, start + ntest
        for j in range(start, mm):
            w, Bw, h, nrm0, bt = _apply(pencil, f, V[:, j], V[:, :j + 1], BV[:, :j + 1])
            its += 1
            H[:j + 1, j] = h
            H[j + 1, :j + 1] = 0.0
            if j + 1 >= n:
                mm = j + 1
                break
            if its == j + 1 and test.step(h[j].real, bt):
                out = _empty(pencil, its)
                out.empty = True
                return out
            if bt <= 1e-12 * max(nrm0, 1e-300):
                V[:, j + 1], BV[:, j + 1] = random_direction(pencil, rng, V[:, :j + 1],
                                                             BV[:, :j + 1])
                H[j + 1, j] = 0.0
                test.restart()
            else:
                V[:, j + 1], BV[:, j + 1] = w / bt, Bw / bt
                H[j + 1, j] = bt
            if early and j + 1 == check:
                if start:
                    # Dense after a restart, so a large basis is tested more rarely.
                    check += max(cycle, check // 8)
                    values = pencil.small(sla.eigvalsh, H[:j + 1, :j + 1])    # lower triangle
                else:
                    check += cycle
                    values = pencil.small(_tridiagonal, H.diagonal()[:j + 1].real,
                                          H.diagonal(-1)[:j].real, eigvals_only=True)
                tr1 = float(values[values >= f.bar].sum())
                if tr0 is not None and values[-1] >= f.bar and abs(tr1 - tr0) < 2e-12:
                    mm, steady = j + 1, True
                    break
                tr0 = tr1
        T = H[:mm, :mm]
        T = 0.5 * (T + T.conj().T)
        theta, S = pencil.small(sla.eigh, T)
        theta, S = theta[::-1], S[:, ::-1]           # largest filter values first
        nwant = int(np.sum(theta >= f.bar))
        Y = V[:, :mm] @ S[:, _useful(theta, S, H[mm, mm - 1].real if mm < n else 0., f.bar)]
        out = _rayleigh_ritz(pencil, Y, a, b, tol, sides)
        # How many of the wanted Ritz pairs are inside [a, b] (converged or not)?
        found = len(out.eigenvalues)
        full = mm >= n
        settled = (steady or found == last) and found == out.candidates and nwant < mm - 5
        if full or settled or its >= max_its:
            out.steps = its
            out.converged = (full or settled) and found == out.candidates
            out.empty = full and out.converged
            return out
        if steady and mm < m:
            early, start = False, mm
            continue
        last = found
        if nwant + 10 >= m and m < n:
            # The space is too small for every wanted vector: grow it.
            grow = min(n, 2 * m)
            more = np.zeros((pencil.nloc, grow - m), dtype=pencil.dtype, order="F")
            V = np.hstack([V, more])
            BV = V if pencil.B is None else np.hstack([BV, more])
            H2 = np.zeros((grow + 1, grow + 1), dtype=pencil.dtype)
            H2[:m + 1, :m + 1] = H
            H = H2
            m = grow
        p = min(max(nwant, nev) + max(10, nwant // 2), mm - 1, m - 10 if m > 20 else mm - 1)
        p = max(p, 1)
        beta = H[mm, mm - 1].real if mm < n else 0.0
        V[:, :p] = V[:, :mm] @ S[:, :p]
        if BV is not V:
            BV[:, :p] = BV[:, :mm] @ S[:, :p]
        V[:, p], BV[:, p] = V[:, mm], BV[:, mm]
        H[:, :] = 0.0
        H[np.arange(p), np.arange(p)] = theta[:p]
        H[p, :p] = beta * S[mm - 1, :p]
        H[:p, p] = H[p, :p].conj()
        start = p


def complete_slice(pencil: Pencil, f: Any, a: float, b: float, out: SliceSolve, *, tol: float,
                   rng: np.random.Generator, mlan: int, budget: int, block: int = 1,
                   sides: Sides = Sides()) -> SliceSolve:
    """Add the eigenpairs of the slice that ``out`` missed.

    Lanczos runs on ``f(B^{-1}A)`` B-orthogonal to the pairs found can only find new
    ones: further copies of a repeated eigenvalue, or pairs a solver missed when it
    stopped early.  A Krylov space holds one vector of each eigenspace, so the runs
    repeat until one shows that nothing is left.  Otherwise the slice has not converged.
    A run has at most ``mlan`` steps, up to 4 times as many if the runs before found
    nothing new, and all runs together have at most ``budget``.  ``out.steps`` counts them, too, in
    units of ``block`` vectors.
    """
    if out.empty:
        return out
    steps, used, cap = out.steps, 0, 4 * mlan
    assert out.basis is not None
    X = out.basis
    out.converged = False
    while True:
        room = pencil.n - X.shape[1]
        if room <= 0:
            out.converged = len(out.eigenvalues) == out.candidates
            break
        if budget - used < min(20, room):
            break
        lock = None
        if X.shape[1]:
            X = _borthonormalize(pencil, X)
            lock = (X, pencil.bmul(X))
        new = lanczos_nr(pencil, f, a, b, mlan=min(mlan, room, budget - used), tol=tol, rng=rng,
                         lock=lock, sides=sides)
        used += new.steps
        if new.empty and not new.candidates:
            # A candidate that did not converge is not an eigenvalue if nothing is left.
            out.converged = True
            break
        assert new.basis is not None
        progress = new.basis.shape[1] > X.shape[1]
        if len(new.eigenvalues) >= len(out.eigenvalues):
            out = new
            out.converged = new.steps >= room and len(out.eigenvalues) == out.candidates
        if out.converged or not progress and (new.converged or mlan >= min(cap, room)):
            break
        if progress:
            X = new.basis
        else:
            mlan = min(2 * mlan, cap)
    out.steps = steps + -(-used // block)
    return out


def _borthonormalize(pencil: Pencil, X: np.ndarray) -> np.ndarray:
    """B-orthonormal basis of span(X) (eigen decomposition of the Gram matrix, twice)."""
    for _ in range(2):
        if X.shape[1] == 0:
            break
        G = pencil.dot(X, pencil.bmul(X))
        G = np.atleast_2d(0.5 * (G + G.conj().T))
        w, U = pencil.small(sla.eigh, G)
        good = w > 1e-14 * max(w[-1], 1e-300)
        X = (X @ U[:, good]) / np.sqrt(w[good])
    return X


def block_size(nev: int) -> int:
    """Vectors of a subspace iteration for ``nev`` expected pairs.

    A block somewhat larger than the expected count separates the eigenvalues
    near the slice ends from their neighbours outside.
    """
    return max(nev, 1) + max(5, nev // 2)


def subspace_iteration(pencil: Pencil, f: Any, a: float, b: float, *, nev: int, max_its: int,
                       tol: float, rng: np.random.Generator, stall: int = 50,
                       sides: Sides = Sides()) -> SliceSolve:
    """Block subspace iteration on ``f(B^{-1}A)`` with Rayleigh-Ritz on ``(A, B)``.

    ``stall``: stop (unconverged) when the number of converged pairs inside
    ``[a, b]`` has not grown for this many iterations.  With a weak filter
    subspace iteration can crawl for hundreds of iterations, and
    :func:`complete_slice` finishes the slice far faster.
    """
    n = pencil.n
    k = min(block_size(nev), n)
    X = _borthonormalize(pencil, pencil.random(rng, k))
    full_band = getattr(f, "kind", 0) == 3
    best, best_it, grown = -1, 0, 0
    max_its = max(1, int(max_its))      # at least one filtered step
    for it in range(1, max_its + 1):
        # Lanczos uses the linear map for an all-pass filter. Applying it
        # here would remove every eigenvector at the spectral midpoint.
        if not full_band:
            X = _borthonormalize(pencil, f.apply(pencil, X))
        if not X.shape[1]:
            return _empty(pencil, it, False)
        if full_band and X.shape[1] < n and it < max_its:
            extra = min(n - X.shape[1], max(1, X.shape[1] // 2))
            X = _borthonormalize(pencil, np.hstack([X, pencil.random(rng, extra)]))
            continue
        lam, Z, R = project(pencil, pencil.A @ X, X, pencil.bmul(X), np.eye(X.shape[1]))
        pencil.matvecs += X.shape[1]
        X, res = X @ Z, pencil.residual_norms(R)
        own = quotient_errors(pencil, lam, X)
        slack = 10 * EPS * max(abs(a), abs(b)) + 10 * own
        inside = (lam >= a - slack) & (lam <= b + slack)
        good = (res < tol) & sides.settled(pencil, lam, R, own)
        if np.all(good[inside]) and (inside.any() or it >= min(max_its, 10)):
            if (full_band or inside.sum() >= X.shape[1]) and grown < X.shape[1] < n:
                # Every vector of the block is inside, so there may be more eigenvalues.
                # The filter removes the new vectors if there are none.
                if it == max_its:
                    break
                grown = X.shape[1]
                extra = max(1, X.shape[1] // 2)
                X = _borthonormalize(pencil, np.hstack([X, pencil.random(rng, extra)]))
                continue
            return SliceSolve(lam[inside], X[:, inside], res[inside], it,
                              not full_band or X.shape[1] >= n, int(inside.sum()), X[:, good])
        nok = int(np.sum(inside & good))
        if nok > best:
            best, best_it = nok, it
        elif it - best_it >= stall:
            break
    ok = inside & good
    return SliceSolve(lam[ok], X[:, ok], res[ok], it, False, int(inside.sum()), X[:, good])
