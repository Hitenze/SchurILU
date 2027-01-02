# SPDX-License-Identifier: LGPL-2.1-only
"""Thick-restart Lanczos for a few extreme eigenpairs of a symmetric operator.

At each ordinary restart the method keeps the converged Ritz vectors and
a fraction ``tr_factor`` of the unconverged ones (most wanted first), with
room for the target and a guard vector when checking multiplicities. It
then runs up to ``m`` more Lanczos steps (Wu and Simon, SIAM J. Matrix Anal.
Appl. 22 (2000)). Every new Krylov vector is fully reorthogonalized with
two-pass Gram-Schmidt, so the projected matrix is kept as a dense symmetric
matrix (tridiagonal plus the restart "arrow").
Convergence uses a limit on the estimated residual ``|beta * s_last|``,
by default relative to the Ritz value, and then on the residuals of the
requested pairs with the original operator. The search goes on from a residual
that misses the limit.

The vectors live in a :class:`VectorSpace`: the inner products, the random
vectors and the small dense eigenproblems go through it, so the same code
runs on whole vectors (:class:`SequentialSpace`, the default) and on
row-distributed vectors with global sums as inner products.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Tuple

import numpy as np
from scipy.linalg import norm

from schurilu._operator_checks import real_product

from schurilu.eigen._params import (
    ROUNDING_FACTOR, check_int, check_nonneg, check_tol, extreme_limits, rounding_limits)
from schurilu.eigen.linalg._orth import cgs2_column
from schurilu.krylov._vectors import require_serial

__all__ = ["TRLanResult", "trlan", "VectorSpace", "SequentialSpace"]


@dataclass
class TRLanResult:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    converged: bool
    nconv: int
    restarts: int
    matvecs: int
    # From new products with the first ``nev`` vectors.
    residuals: Optional[np.ndarray] = None
    tol: float = 0.
    # Largest Ritz value in magnitude, an estimate of the operator's norm.
    size: float = 0.
    # Leading pairs that passed the estimate of the last cycle.
    ritz_converged: int = 0
    # An independent start looked for missed directions.
    independent_search: bool = False


def _vector(x: np.ndarray, n: int, name: str) -> np.ndarray:
    return real_product(x, name, (n,))


def _dense(matvec: Callable[[np.ndarray], np.ndarray], n: int) -> np.ndarray:
    S = np.empty((n, n))
    e = np.zeros(n)
    for j in range(n):
        e[j] = 1.0
        S[:, j] = matvec(e)
        e[j] = 0.0
    return 0.5 * S + 0.5 * S.T


class VectorSpace(Protocol):
    """What :func:`trlan` needs to know about where the vectors live."""

    nloc: int                     # rows of each vector held here

    def norm(self, v: np.ndarray) -> float: ...

    def orth(self, Q: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Two-pass Gram-Schmidt of ``x`` against the orthonormal ``Q``:
        ``(x, coefficients, norm_before, norm_after)``."""
        ...

    def eigh(self, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]: ...

    def random(self) -> np.ndarray: ...

    # A space with a method limits(theta, largest) sets the residual limits of
    # the Ritz values and how far rounding errors move them. It may order them
    # by magnitude and has to check the pairs on its own, since trlan then only
    # looks at the estimates.
    # A method checked(stage, func) returns func() and raises a failure of one
    # process on all of them. The large arrays are allocated through it.

    def dense(self, matvec: Callable[[np.ndarray], np.ndarray], n: int) -> np.ndarray:
        """The whole operator as a dense symmetric matrix (small ``n`` only)."""
        ...

    def local_rows(self, U: np.ndarray) -> np.ndarray:
        """The rows of a whole ``n x k`` block held here."""
        ...


class SequentialSpace:
    """Whole vectors in one process (the default space of :func:`trlan`)."""

    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.nloc = n
        self.rng = rng

    def norm(self, v: np.ndarray) -> float:
        return float(norm(v, check_finite=False))

    def orth(self, Q: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
        return cgs2_column(Q, x)

    def eigh(self, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w, V = np.linalg.eigh(T)
        return w, V

    def random(self) -> np.ndarray:
        return self.rng.random(self.nloc)

    def dense(self, matvec: Callable[[np.ndarray], np.ndarray], n: int) -> np.ndarray:
        return _dense(matvec, n)

    def local_rows(self, U: np.ndarray) -> np.ndarray:
        return U


def _fresh_direction(space, Q, direction=None):
    """A unit vector orthogonal to Q, at random unless ``direction`` serves."""
    for _ in range(8):
        u, _, before, after = space.orth(Q, space.random() if direction is None else direction)
        if np.isfinite(after) and after > 1e-8 * before:
            return u / after
        # The vector lies in the basis up to rounding.
        direction = None
    raise np.linalg.LinAlgError("could not find a direction outside the Lanczos basis")


def _checked(space, stage, func):
    """func(), where a failure of one process is raised on all of them if space can do that."""
    return space.checked(stage, func) if hasattr(space, "checked") else func()


def _residuals(space, matvec, w, X):
    """Residual vectors from new products, and their norms."""
    R = [matvec(x) - value * x for value, x in zip(w, X.T)]
    R = _checked(space, "residuals", lambda: np.column_stack(R))
    return R, np.array([space.norm(r) for r in R.T])


def _rounding_error(space, matvec, x):
    """How far the products of ``x`` and a random unit vector miss that of their sum."""
    u = space.random()
    u = u / space.norm(u)
    y = .5 * matvec(u) + .5 * matvec(x)
    return 2. * space.norm(matvec(.5 * x + .5 * u) - y)


def _spectral_width(values: np.ndarray) -> float:
    """A width beyond float64 cannot tighten any finite residual limit."""
    lo, hi = sorted((float(values[0]), float(values[-1])))
    if lo < 0. and hi > np.finfo(float).max + lo:
        return np.inf
    return hi - lo


@np.errstate(under="ignore")
def trlan(matvec: Callable[[np.ndarray], np.ndarray], n: int, nev: int, *,
          which: str = "SA", m: Optional[int] = None, maxiter: int = 100,
          tol: Optional[float] = None, tr_factor: float = 0.25, v0: Optional[np.ndarray] = None,
          rng: Optional[np.random.Generator] = None, nreturn: Optional[int] = None,
          space: Optional[Any] = None, check_multiplicity: bool = True) -> TRLanResult:
    """Return ``nev`` eigenpairs of the symmetric operator ``x -> matvec(x)``.

    ``which`` is ``"SA"`` (smallest algebraic) or ``"LA"`` (largest).
    ``m`` is the number of Lanczos steps per cycle (default
    ``max(2*nev, min(20, n//2))``, capped at ``n``). The
    subspace holds the kept Ritz vectors plus these ``m`` vectors (at most ``n``).
    ``maxiter`` is the number of cycles. Checking the result adds up to ``nev``
    products to their ``maxiter * m``. When the first cycle already spans the
    whole space the operator is formed explicitly and solved densely.
    By default a pair converges with a residual of at most ``1e-8 |theta|``, or
    ``1e-14`` times the largest Ritz value in magnitude if that is larger. Where
    the range of the Ritz values is smaller than ``|theta|``, the first limit is
    ``1e-8`` times the range and the second at most ``1e-4`` times the range or
    ten rounding errors of a product. Products with larger rounding errors can
    keep a residual above these limits. It then counts as converged once it no
    longer falls and is within 30 times the measured error of a product.
    A positive ``tol`` is absolute in the operator's units and zero selects
    float64 machine epsilon. The result holds the largest limit as ``tol``.
    ``converged`` and ``nconv`` rely on ``residuals``, computed with new products.
    Up to ``nreturn`` (default ``nev``) Ritz pairs are returned. Those beyond the
    first ``nev`` come from the final subspace and need not be converged.
    A single starting vector can miss repeated eigenvalues. When requesting
    multiple pairs or specifying ``v0``, ``check_multiplicity=True`` enables
    independent searches for missed directions within the same iteration
    budget. The check is probabilistic. If it runs out of steps,
    ``converged`` can be false even with ``nconv == nev``. Setting the flag
    to false checks only convergence of the current Ritz pairs.
    ``space`` (a :class:`VectorSpace`, default whole vectors with random
    numbers from ``rng``) says where the vectors live; ``matvec``, ``v0`` and
    the returned eigenvectors then hold this process's rows only.
    """
    # A space that takes its norms in this process cannot hold distributed rows.
    if space is None or getattr(type(space), "norm", None) is SequentialSpace.norm:
        require_serial("pass the distributed operator to eigen.extreme", matvec=matvec)
    if not isinstance(check_multiplicity, (bool, np.bool_)):
        raise TypeError("check_multiplicity must be a boolean")
    if which not in ("SA", "LA"):
        raise ValueError("which must be 'SA' or 'LA'")
    n = check_int(n, "n", 1)
    nev = check_int(nev, "nev", 1)
    if nev > n:
        raise ValueError("nev must not exceed n")
    default_m = max(2 * nev, min(20, n // 2))
    m = min(n, default_m if m is None else check_int(m, "m", 1))
    maxiter = check_int(maxiter, "maxiter", 1)
    if nreturn is not None:
        nreturn = check_int(nreturn, "nreturn", 1)
    tr_factor = check_nonneg(tr_factor, "tr_factor")
    if tr_factor > 1.0:
        raise ValueError("tr_factor must not exceed 1")
    tol = check_tol(tol)
    apply = matvec
    if space is None:
        space = SequentialSpace(n, rng if rng is not None else np.random.default_rng(0))
        if v0 is not None:
            v0 = _vector(v0, n, "v0")
            if not np.any(v0):
                raise ValueError("v0 must be nonzero")
            # The caller's direction is independent of its magnitude.
            _, exponent = np.frexp(np.max(np.abs(v0)))
            np.ldexp(v0, -exponent, out=v0)

        def checked_matvec(x: np.ndarray) -> np.ndarray:
            return _vector(apply(x.copy()), n, "matvec result")

        matvec = checked_matvec
    else:
        def own_matvec(x: np.ndarray) -> np.ndarray:
            # The caller's function may write into x, and orth writes into the product.
            x = x.copy()
            y = np.asarray(apply(x))
            return y if y.flags.writeable and not np.may_share_memory(x, y) else y.copy()

        matvec = own_matvec

    nloc = space.nloc
    if m >= n:
        S = space.dense(matvec, n)
        # A common offset costs no digits of small distances.
        shift = float(S[0, 0].real)
        with np.errstate(over="ignore"):
            shift = shift if np.isfinite(S.diagonal() - shift).all() else 0.
        S[np.diag_indices(n)] -= shift
        w, U = space.eigh(S)
        w = w + shift
        nr = nev if nreturn is None else max(nev, min(int(nreturn), n))
        idx = np.arange(nr) if which == "SA" else np.arange(n - 1, n - 1 - nr, -1)
        wanted = idx[:nev]
        top = (extreme_limits(w[wanted], np.max(np.abs(w)), spread=_spectral_width(w))
               if tol is None else np.full(nev, tol))
        X = space.local_rows(U)[:, idx].copy()
        measured = _residuals(space, matvec, w[wanted], X[:, :nev])[1]
        products = n + nev
        if tol is None and np.any(measured > top):
            # A dense solve cannot do better than the products.
            noise = _rounding_error(space, matvec, X[:, int(np.argmax(measured - top))])
            products += 3
            cap = rounding_limits(w[wanted], np.max(np.abs(w)), spread=_spectral_width(w))
            top = np.maximum(top, np.minimum(cap, ROUNDING_FACTOR * noise))
        count = int(np.count_nonzero(measured <= top))
        return TRLanResult(w[idx], X, count == nev, count, 0, products, measured,
                           float(np.max(top)), float(np.max(np.abs(w))), nev)

    # Internal Hermitian spaces use complex bases and restart couplings.
    # The public real matvec interface keeps its strict float64 checks.
    dtype = getattr(space, "dtype", np.float64)

    def zeros(columns):
        return (np.zeros((nloc, columns), dtype=dtype, order="F"),
                np.zeros((columns, columns), dtype=dtype))

    V, H = _checked(space, "Lanczos basis", lambda: zeros(min(n, 2 * m + nev) + 1))
    v = space.random() if v0 is None else np.array(v0, dtype=dtype, copy=True)
    nrm = space.norm(v)
    if nrm == 0.0:
        v = space.random()
        nrm = space.norm(v)
    V[:, 0] = v / nrm
    trlen = 0
    matvecs = 0
    anorm = spread = 0.0
    limit = moves = np.zeros(0)
    custom = getattr(space, "limits", None)
    eps = np.finfo(np.float64).eps
    theta = np.zeros(0)
    Y = np.zeros((0, 0))
    msz = 0
    lead = 0
    it = 0
    verify = check_multiplicity and (nev > 1 or v0 is not None or custom is not None)
    previous: Optional[np.ndarray] = None
    residuals: Optional[np.ndarray] = None
    ok = False
    searched = False
    error: Optional[float] = None
    missed: Optional[np.ndarray] = None
    for it in range(1, maxiter + 1):
        msz = min(trlen + m, n)
        if msz + 1 > V.shape[1]:
            grow = msz + 1 + m
            old = V.shape[1]
            V2, H2 = _checked(space, "Lanczos basis", lambda: zeros(grow))
            V2[:, :old], H2[:old, :old] = V, H
            V, H = V2, H2
        basis = V.view()
        basis.flags.writeable = False    # orth of the caller's space gets the basis itself
        for j in range(trlen, msz):
            w = matvec(V[:, j])
            matvecs += 1
            w, h, nrm0, beta = space.orth(basis[:, :j + 1], w)
            H[:j + 1, j] = h
            H[j + 1, :j + 1] = 0.0
            if j + 1 >= n:
                H[j + 1, j] = 0.0
                break
            if beta <= 10 * eps * max(nrm0, anorm):
                # Invariant subspace: continue with a fresh random direction.
                V[:, j + 1] = _fresh_direction(space, V[:, :j + 1])
                H[j + 1, j] = 0.0
            else:
                V[:, j + 1] = w / beta
                H[j + 1, j] = beta
        # Each column of H holds the products with all earlier vectors. The rows
        # only repeat the three-term part and miss the couplings to retained
        # vectors that are not exactly invariant.
        T = np.triu(H[:msz, :msz], 1)
        T = T + T.conj().T
        diagonal = H.diagonal()[:msz].real
        with np.errstate(over="ignore"):
            close = custom is None and np.ptp(diagonal) < abs(diagonal[0])
            offset = diagonal[0] if close else 0.
        # The errors of eigh grow with an offset that all eigenvalues share.
        np.fill_diagonal(T, diagonal - offset)
        theta, Y = space.eigh(T)
        theta = theta + offset
        if which == "LA":
            theta, Y = theta[::-1], Y[:, ::-1]
        beta = H[msz, msz - 1].real if msz < n else 0.0
        anorm = max(anorm, float(np.max(np.abs(theta))))
        if custom is not None:
            limit, moves = custom(theta, anorm)
        elif tol is None:
            spread = max(spread, _spectral_width(theta))
            limit = extreme_limits(theta, anorm, spread=spread)
            cap = rounding_limits(theta, anorm, spread=spread)
        else:
            limit = np.full(msz, tol)
        # Leave room for the residual of retained vectors after a fresh start.
        # Half the smallest positive tolerance rounds to zero. A zero
        # estimate still qualifies for the independent residual check.
        estimates = np.abs(beta * Y[msz - 1, :])
        reach = 0.5 * limit if verify else limit
        if (tol is None and custom is None and 1e-4 * spread < 10 * eps * anorm
                and matvecs + max(m, 3) <= maxiter * m
                and not np.all(estimates[:nev] <= reach[:nev]) and error is None):
            # Rounding errors of the products can be wider than the spectrum.
            error = _rounding_error(space, matvec, V[:, :msz] @ Y[:, 0])
            matvecs += 3
        if error is not None:
            reach = np.maximum(reach, np.minimum(cap, error))
        conv = estimates <= reach
        lead = 0
        while lead < min(nev, msz) and conv[lead]:
            lead += 1
        # Y refers to the current V. A restart overwrites that basis, so it
        # is only valid when another cycle will recompute the Ritz vectors.
        last = it == maxiter or matvecs + m > maxiter * m
        if msz >= n or lead >= nev:
            # A single start can see only one direction per exact eigenspace.
            # Retain the wanted Ritz vectors and search their orthogonal
            # complement from an independent direction. Repeat on a change
            # anywhere in the list, even if the cutoff itself did not move.
            gap = moves[:nev] if custom else np.maximum(limit[:nev], 64 * eps * anorm)
            changed = previous is None or np.any(np.abs(theta[:nev] - previous) > gap)
            done = (msz >= n or not verify
                    or (v0 is None and nev > 1 and abs(theta[0] - theta[nev - 1]) <= np.max(gap))
                    or (not changed and msz > nev and conv[nev]))
            if done and custom is not None:
                ok = True
                break
            Q = _checked(space, "Ritz vectors", lambda: V[:, :msz] @ Y[:, :nev])
            direction = None
            if done:
                # The last-row estimate misses rounding errors and, after an
                # independent restart, the residuals that the old Ritz vectors
                # have outside the new Krylov subspace.
                R, residuals = _residuals(space, matvec, theta[:nev], Q)
                matvecs += nev
                small = residuals <= limit[:nev]
                if tol is None and not small.all():
                    if error is None and it < maxiter and matvecs + 3 <= maxiter * m:
                        error = _rounding_error(space, matvec, Q[:, int(np.argmin(small))])
                        matvecs += 3
                    if error is not None and (missed is not None or msz >= n):
                        # Rounding errors of the products keep a residual from
                        # falling between two checks.
                        bound = np.minimum(cap[:nev], ROUNDING_FACTOR * error)
                        steady = missed is None or residuals >= 0.5 * missed
                        limit[:nev] = np.where(steady, np.maximum(limit[:nev], bound), limit[:nev])
                        small = residuals <= limit[:nev]
                    missed = residuals
                ok = bool(small.all())
                if ok:
                    break
                direction = R[:, np.argmin(small)]
                # The restarts have added up rounding errors in the projection.
                # The coefficients of the residuals in Q correct it.
                G = np.column_stack([space.orth(Q, r.copy())[1] for r in R.T])
                correction = .5 * (G + G.conj().T)
                last = it == maxiter or matvecs + m > maxiter * m
            if (changed or done) and not last and msz < n:
                # A failed check continues from the residual it found.
                previous = theta[:nev].copy()
                searched = searched or direction is None
                V[:, :nev] = Q
                V[:, nev] = _fresh_direction(space, Q, direction)
                H.fill(0.0)
                H[np.arange(nev), np.arange(nev)] = previous
                if direction is not None:
                    H[:nev, :nev] += correction
                residuals = None
                trlen = nev
                continue
        if last or msz >= n:
            break
        # The next cycle needs the wanted directions, an expansion
        # direction and, for independent searches, a guard. With m=1,
        # discarding even one column too early caps the basis at two.
        minimum = nev + 1 + int(verify) - m
        if msz <= minimum:
            trlen = msz
            continue
        # Thick restart: all converged Ritz vectors plus some unconverged ones.
        unconv = np.flatnonzero(~conv)
        # In an independent search keep the target block and a fraction
        # of the remaining candidates, including at least one guard.
        target = nev if verify else 0
        npick = max(minimum, target + max(1, int((unconv.size - target) * tr_factor)))
        keep = np.sort(np.concatenate([np.flatnonzero(conv), unconv[:npick]]))
        keep = keep[:max(1, min(keep.size, n - 1, msz - 1))]
        p = keep.size
        Vk, resid = _checked(space, "restart", lambda: (V[:, :msz] @ Y[:, keep], V[:, msz].copy()))
        V[:, :p] = Vk
        V[:, p] = resid
        H[:, :] = 0.0
        H[np.arange(p), np.arange(p)] = theta[keep]
        H[p, :p] = beta * Y[msz - 1, keep]
        H[:p, p] = H[p, :p].conj()
        trlen = p
    nr = nev if nreturn is None else max(nev, min(int(nreturn), msz))
    X = _checked(space, "Ritz vectors", lambda: V[:, :msz] @ Y[:, :nr])
    if residuals is not None:
        X[:, :nev] = Q    # the vectors with these residuals, up to rounding the same
    elif custom is None:
        residuals = _residuals(space, matvec, theta[:nev], X[:, :nev])[1]
        matvecs += len(residuals)
    nconv = lead if residuals is None else int(np.count_nonzero(residuals <= limit[:nev]))
    return TRLanResult(theta[:nr].copy(), X, ok, nconv,
                       it, matvecs, residuals, float(np.max(limit[:nev])), anorm, lead, searched)
