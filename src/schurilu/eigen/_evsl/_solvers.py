# SPDX-License-Identifier: LGPL-2.1-only
"""Filtered eigensolvers for one slice ``[a, b]``.

``f`` is a filter (polynomial or rational) whose value is at least ``f.bar``
exactly on ``[a, b]``.  Each solver builds a B-orthonormal basis of a space
where ``f(B^{-1}A)`` has its large eigenvalues, then ends with a Rayleigh-Ritz
step on ``(A, B)`` over the Ritz vectors with filter value ``>= bar`` and keeps
the pairs whose eigenvalue lies in ``[a, b]`` and whose residual
``||A x - lambda B x||_2`` (``x`` B-normalized) is below ``tol``.

* :func:`lanczos_nr` -- Lanczos without restart, stopped when the sum of the
  wanted Ritz values of ``f`` stops changing (EVSL ChebLanNr / RatLanNr);
* :func:`lanczos_tr` -- thick-restart Lanczos that keeps the wanted Ritz
  vectors (EVSL ChebLanTr / RatLanTr);
* :func:`subspace_iteration` -- block subspace iteration (EVSL ChebSI).

The solvers are written once for both the sequential and the MPI driver.
They see the pencil only through a few operations, which the sequential
:class:`~schurilu.eigen._evsl._ops.Pencil` and the parallel ``DPencil`` both
provide: ``n`` and ``nloc`` (global size and rows held here), ``A @ X``,
``op``, ``bmul``, ``dot`` (global ``Xᴴ Y``), ``colnorms``, ``eigh`` and
``eigh_tridiagonal`` (small dense problems, the same on every process),
``random`` (a Gaussian vector reproducible across process counts),
``sqrt_bnorm`` and ``apply_filter``. The sequential pencil is the
one-process case.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from schurilu.eigen._evsl._ops import EPS, NotPositiveDefiniteError, borth, random_bunit


@dataclass
class SliceSolve:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    residuals: np.ndarray
    steps: int
    converged: bool
    candidates: int = 0      # Ritz values inside [a, b] before the residual test


def _empty(pencil: Any, steps: int = 0, converged: bool = True) -> SliceSolve:
    X = np.empty((pencil.nloc, 0), dtype=pencil.dtype)
    return SliceSolve(np.zeros(0), X, np.zeros(0), steps, converged)


def _rayleigh_ritz(pencil: Any, Y: np.ndarray, a: float, b: float, tol: float) -> SliceSolve:
    """Eigenpairs of ``(A, B)`` in span(Y) (Y nearly B-orthonormal) that pass the tests."""
    if Y.shape[1] == 0:
        return _empty(pencil)
    BY = pencil.bmul(Y)
    H = pencil.dot(Y, BY)
    H = 0.5 * (H + H.conj().T)
    if np.max(np.abs(H - np.eye(len(H)))) > 1e-6:
        # Rounding made the basis dependent. Keep its independent part.
        w, U = pencil.eigh(H)
        if w[0] < -1e-5 * abs(w).max():
            raise NotPositiveDefiniteError("B (the matrix M) is not positive definite")
        good = w > max(1e-10 * w[-1], -w[0])
        return _rayleigh_ritz(pencil, _borthonormalize(pencil, Y @ (U[:, good] / np.sqrt(w[good]))),
                              a, b, tol)
    lam, Z, R = project(pencil, Y, BY, H)
    X, res = Y @ Z, pencil.colnorms(R)
    slack = 10 * EPS * max(abs(a), abs(b))
    inside = (lam >= a - slack) & (lam <= b + slack)
    ok = inside & (res < tol)
    return SliceSolve(lam[ok], X[:, ok], res[ok], 0, True, int(inside.sum()))


def project(pencil: Any, Y: np.ndarray, BY: np.ndarray, H: np.ndarray
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ritz values, coefficients and residuals in span(Y) with ``Y^H B Y = H``.

    ``A - c B`` is projected, since the errors of the small eigenproblem would grow
    with an offset ``c`` that all eigenvalues share.
    """
    AY = pencil.A @ Y
    c = float(np.real(pencil.dot(Y[:, 0], AY[:, 0])) / H[0, 0].real)
    AY = AY - c * BY
    G = np.atleast_2d(pencil.dot(Y, AY))
    mu, Z = pencil.eigh(0.5 * (G + G.conj().T), H)
    return mu + c, Z, AY @ Z - (BY @ Z) * mu


def lanczos_nr(pencil: Any, f: Any, a: float, b: float, *, mlan: int, tol: float,
               rng: np.random.Generator, ntest: int = 30, cycle: int = 20,
               lock: Any = None) -> SliceSolve:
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
    V = np.zeros((pencil.nloc, nlock + mlan + 1), dtype=pencil.dtype)
    BV = np.zeros_like(V)
    if lock is not None:
        V[:, :nlock], BV[:, :nlock] = lock
    V[:, nlock], BV[:, nlock] = random_bunit(pencil, rng, V[:, :nlock], BV[:, :nlock])
    alpha = np.zeros(mlan)
    beta = np.zeros(mlan)
    tr0 = None
    k = 0
    converged = False
    for j in range(mlan):
        i = nlock + j
        w, Bw, h, nrm0, bt = borth(V[:, :i + 1], BV[:, :i + 1],
                                   pencil.apply_filter(f, V[:, i]), pencil)
        alpha[j] = h[i].real
        k = j + 1
        if k >= n - nlock:
            converged = True
            break
        if bt <= 1e-12 * max(nrm0, 1e-300):
            # Invariant subspace: continue with a fresh B-orthogonal direction.
            V[:, i + 1], BV[:, i + 1] = random_bunit(pencil, rng, V[:, :i + 1], BV[:, :i + 1])
            beta[j] = 0.0
        else:
            V[:, i + 1], BV[:, i + 1] = w / bt, Bw / bt
            beta[j] = bt
        # A full-band polynomial is the centred linear map, whose trace can
        # vanish at every step even while independent directions remain.
        if getattr(f, "kind", 0) == 3:
            continue
        if k == mlan or (k >= ntest and (k - ntest) % cycle == 0):
            theta = pencil.eigh_tridiagonal(alpha[:k], beta[:k - 1], eigvals_only=True)
            tr1 = float(theta[theta >= f.bar].sum())
            if tr0 is not None and (abs(tr1 - tr0) < 2e-12 or abs(tr1) + abs(tr0) < 1e-10):
                converged = True
                break
            tr0 = tr1
    theta, S = pencil.eigh_tridiagonal(alpha[:k], beta[:k - 1])
    want = theta >= f.bar
    Y = V[:, nlock:nlock + k] @ S[:, want]
    out = _rayleigh_ritz(pencil, Y, a, b, tol)
    out.steps, out.converged = k, converged and len(out.eigenvalues) == out.candidates
    return out


def lanczos_tr(pencil: Any, f: Any, a: float, b: float, *, nev: int, mlan: int,
               max_its: int, tol: float, rng: np.random.Generator) -> SliceSolve:
    """Thick-restart Lanczos on ``f(B^{-1}A)``; ``max_its`` bounds the filter applications."""
    n = pencil.n
    nl = pencil.nloc
    m = min(max(mlan, 2 * nev + 10), n)
    V = np.zeros((nl, m + 1), dtype=pencil.dtype)
    BV = np.zeros((nl, m + 1), dtype=pencil.dtype)
    H = np.zeros((m + 1, m + 1), dtype=pencil.dtype)
    V[:, 0], BV[:, 0] = random_bunit(pencil, rng)
    start = 0
    its = 0
    last = None
    while True:
        mm = min(m, start + max_its - its)
        for j in range(start, mm):
            w = pencil.apply_filter(f, V[:, j])
            its += 1
            w, Bw, h, nrm0, bt = borth(V[:, :j + 1], BV[:, :j + 1], w, pencil)
            H[:j + 1, j] = h
            H[j + 1, :j + 1] = 0.0
            if j + 1 >= n:
                mm = j + 1
                break
            if bt <= 1e-12 * max(nrm0, 1e-300):
                V[:, j + 1], BV[:, j + 1] = random_bunit(pencil, rng, V[:, :j + 1], BV[:, :j + 1])
                H[j + 1, j] = 0.0
            else:
                V[:, j + 1], BV[:, j + 1] = w / bt, Bw / bt
                H[j + 1, j] = bt
        T = H[:mm, :mm]
        T = 0.5 * (T + T.conj().T)
        theta, S = pencil.eigh(T)
        theta, S = theta[::-1], S[:, ::-1]           # largest filter values first
        nwant = int(np.sum(theta >= f.bar))
        Y = V[:, :mm] @ S[:, :nwant]
        out = _rayleigh_ritz(pencil, Y, a, b, tol)
        # How many of the wanted Ritz pairs are inside [a, b] (converged or not)?
        found = len(out.eigenvalues)
        full = mm >= n
        settled = (last is not None and found == last and found == out.candidates
                   and nwant < mm - 5)
        if full or settled or its >= max_its:
            out.steps = its
            out.converged = (full or settled) and found == out.candidates
            return out
        last = found
        if nwant + 10 >= m and m < n:
            # The space is too small for every wanted vector: grow it.
            grow = min(n, 2 * m)
            V = np.hstack([V, np.zeros((nl, grow - m), dtype=pencil.dtype)])
            BV = np.hstack([BV, np.zeros((nl, grow - m), dtype=pencil.dtype)])
            H2 = np.zeros((grow + 1, grow + 1), dtype=pencil.dtype)
            H2[:m + 1, :m + 1] = H
            H = H2
            m = grow
        p = min(max(nwant, nev) + max(10, nwant // 2), mm - 1, m - 10 if m > 20 else mm - 1)
        p = max(p, 1)
        beta = H[mm, mm - 1].real if mm < n else 0.0
        V[:, :p] = V[:, :mm] @ S[:, :p]
        BV[:, :p] = BV[:, :mm] @ S[:, :p]
        V[:, p], BV[:, p] = V[:, mm], BV[:, mm]
        H[:, :] = 0.0
        H[np.arange(p), np.arange(p)] = theta[:p]
        H[p, :p] = beta * S[mm - 1, :p]
        H[:p, p] = H[p, :p].conj()
        start = p


def complete_slice(pencil: Any, f: Any, a: float, b: float, out: SliceSolve, *, tol: float,
                   rng: np.random.Generator, mlan: int, rounds: int = 10,
                   budget: Optional[int] = None) -> SliceSolve:
    """Look for eigenpairs of the slice that ``out`` missed.

    Runs Lanczos on ``f(B^{-1}A)`` B-orthogonal to the eigenvectors already
    found, so it can only find new ones: further copies of a repeated
    eigenvalue, or pairs a solver missed when it stopped early.  A single
    Krylov sequence sees one vector of each eigenspace, so the pass repeats
    (up to ``rounds`` times) until a run finds nothing new; such a run stops
    after a few dozen steps because nothing it wants is left.  Each run has at
    most ``mlan`` steps; only when the main solver did not converge may a run
    that found nothing be retried, twice at most, with up to ``4 * mlan``.
    ``budget`` (filter applications, default unlimited) bounds the whole pass,
    so it never costs much more than the solve it checks.
    """
    n = pencil.n
    X, lam, res = out.eigenvectors, out.eigenvalues, out.residuals
    added = 0
    settled = False
    quiet = False
    # The Krylov space may grow only when the main solver itself stopped
    # early, at most twice and never past ``4 * mlan``: with loosely converged
    # locked vectors a run can fail to settle without anything being missing.
    grow = 0 if out.converged else 2
    cap = 4 * mlan
    used = 0
    for _ in range(rounds):
        room = n - X.shape[1]
        if room <= 0:
            settled = True
            break
        if budget is not None:
            # A small complement can be exhausted in fewer than 50 steps.
            if budget - used < min(50, room):
                break
            room = min(room, budget - used)
        if X.shape[1]:
            X = _borthonormalize(pencil, X)
            lock = (X, pencil.bmul(X))
        else:
            lock = None
        extra = lanczos_nr(pencil, f, a, b, mlan=min(mlan, room), tol=tol, rng=rng, lock=lock)
        used += extra.steps
        # A run that found nothing and had no Ritz value at all inside the
        # slice (converged or not) is evidence that nothing is missing, even
        # when its trace test did not settle (weak low-degree filters keep
        # Ritz values hovering around ``bar``).  This only sets the
        # ``converged`` flag; the search itself goes on exactly as before.
        quiet = extra.eigenvalues.size == 0 and extra.candidates == 0
        if extra.eigenvalues.size == 0:
            if extra.converged or grow == 0 or mlan >= min(cap, room):
                settled = extra.converged
                break
            grow -= 1
            mlan = min(2 * mlan, cap, room)
            continue
        added += extra.eigenvalues.size
        X = np.hstack([X, extra.eigenvectors])
        lam = np.concatenate([lam, extra.eigenvalues])
        res = np.concatenate([res, extra.residuals])
    if added == 0:
        out.converged = out.converged or settled or quiet
        return out
    # One Rayleigh-Ritz over everything found keeps the pairs consistent.
    full = _rayleigh_ritz(pencil, _borthonormalize(pencil, X), a, b, tol)
    full.steps = out.steps
    full.converged = (settled or quiet) and len(full.eigenvalues) == full.candidates
    return full


def _borthonormalize(pencil: Any, X: np.ndarray) -> np.ndarray:
    """B-orthonormal basis of span(X) (eigen decomposition of the Gram matrix, twice)."""
    for _ in range(2):
        if X.shape[1] == 0:
            break
        G = pencil.dot(X, pencil.bmul(X))
        G = np.atleast_2d(0.5 * (G + G.conj().T))
        w, U = pencil.eigh(G)
        good = w > 1e-14 * max(w[-1], 1e-300)
        X = (X @ U[:, good]) / np.sqrt(w[good])
    return X


def subspace_iteration(pencil: Any, f: Any, a: float, b: float, *, nev: int, max_its: int,
                       tol: float, rng: np.random.Generator,
                       stall: Optional[int] = None) -> SliceSolve:
    """Block subspace iteration on ``f(B^{-1}A)`` with Rayleigh-Ritz on ``(A, B)``.

    ``stall``: stop (unconverged) when the number of converged pairs inside
    ``[a, b]`` has not grown for this many iterations.  With a weak filter
    subspace iteration can crawl for hundreds of iterations; the driver's
    completeness check then finishes the slice far faster.
    """
    n = pencil.n
    # A block somewhat larger than the expected count separates the eigenvalues
    # near the slice ends from their neighbours outside.
    k = min(max(nev, 1) + max(5, nev // 2), n)
    X = _borthonormalize(pencil, pencil.random(rng, k))
    full_band = getattr(f, "kind", 0) == 3
    best, best_it, grown = -1, 0, 0
    max_its = max(1, int(max_its))      # at least one filtered step
    for it in range(1, max_its + 1):
        # Lanczos uses the linear map for an all-pass filter. Applying it
        # here would remove every eigenvector at the spectral midpoint.
        if not full_band:
            X = _borthonormalize(pencil, pencil.apply_filter(f, X))
        if not X.shape[1]:
            return _empty(pencil, it, False)
        if full_band and X.shape[1] < n and it < max_its:
            extra = min(n - X.shape[1], max(1, X.shape[1] // 2))
            X = _borthonormalize(pencil, np.hstack([X, pencil.random(rng, extra)]))
            continue
        lam, Z, R = project(pencil, X, pencil.bmul(X), np.eye(X.shape[1]))
        X, res = X @ Z, pencil.colnorms(R)
        slack = 10 * EPS * max(abs(a), abs(b))
        inside = (lam >= a - slack) & (lam <= b + slack)
        if np.all(res[inside] < tol):
            if (full_band or inside.sum() >= X.shape[1]) and grown < X.shape[1] < n:
                # Every vector of the block is inside, so there may be more eigenvalues.
                # The filter removes the new vectors if there are none.
                if it == max_its:
                    break
                grown = X.shape[1]
                extra = max(1, X.shape[1] // 2)
                X = _borthonormalize(pencil, np.hstack([X, pencil.random(rng, extra)]))
                continue
            ok = inside & (res < tol)
            return SliceSolve(lam[ok], X[:, ok], res[ok], it, True)
        nok = int(np.sum(inside & (res < tol)))
        if nok > best:
            best, best_it = nok, it
        elif stall is not None and it - best_it >= stall:
            ok = inside & (res < tol)
            return SliceSolve(lam[ok], X[:, ok], res[ok], it, False)
    ok = inside & (res < tol)
    return SliceSolve(lam[ok], X[:, ok], res[ok], max_its, False)
