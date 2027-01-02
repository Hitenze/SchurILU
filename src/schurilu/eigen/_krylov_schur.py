"""Restarted Arnoldi with ordered Schur truncation and independent verification.

See Stewart, A Krylov–Schur algorithm for large eigenproblems,
SIAM J. Matrix Anal. Appl. 23 (2002), DOI 10.1137/S0895479800371529.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment

from schurilu._operators import scale_power2
from ._params import EXTREME_FLOOR, component_maximum, residual_limits

_EPS = np.finfo(float).eps
# Work on the basis goes by blocks of rows or columns, to save memory.
_ROWS = 1024
_COLUMNS = 8
# Searches of the complement that confirm a selection add up to this many
# vectors besides the selected ones. A single search needs all of them.
_GUARD = 16
# A search with the default m may use this many entries for its basis, or
# four times the starting size if that is more.
_BASIS_ENTRIES = 2**23


def _blocks(T):
    """Starting indices and one eigenvalue per Schur block."""
    diag = T.diagonal()
    if np.iscomplexobj(T):
        return np.arange(len(T)), diag
    # LAPACK's real Schur form has equal diagonals and off-diagonals
    # of opposite signs in a two-by-two conjugate pair.
    below = T.diagonal(-1)
    candidates = np.flatnonzero(np.r_[True, below == 0.])
    imag = np.zeros(len(T))
    imag[:-1] = np.sqrt(np.abs(below)) * np.sqrt(np.abs(T.diagonal(1)))
    return candidates, diag[candidates] + 1j * imag[candidates]


def _first_block(T, which, sigma, target):
    """Index of the best remaining diagonal block of a Schur form."""
    candidates, w = _blocks(T)
    imag = w.imag
    if target is not None and np.isfinite(target):
        # An independent adjoint run can choose a different member of a
        # tie. Aim at the conjugate of the selected right Ritz value.
        distance = np.abs(w - target)
        if not np.iscomplexobj(T):
            distance = np.minimum(distance, np.abs(w.conj() - target))
        return int(candidates[np.argmin(distance)])
    if sigma is not None:
        key = np.abs(w - sigma)
    elif which[1] == "M":
        key = np.abs(w)
    elif which[1] == "R":
        key = w.real
    else:
        key = imag
    if sigma is None and which[0] == "L":
        key = -key
    return int(candidates[np.lexsort((-imag, -w.real, key))[0]])


def _exchange_adjacent(T, Z, j, i):
    """Move block j to i one block at a time, without the LAPACK trexc wrapper.

    Where two nearly equal eigenvalues are too close to exchange, the front
    one moves on in place of the other.

    A sorted Schur decomposition (gees) of two adjacent blocks has order
    at most four. Restricting each exchange to two blocks lets us select a
    single copy of a repeated eigenvalue. Apply the same orthogonal/unitary
    similarity to the off-diagonal strips and accumulated Schur vectors.
    """
    while j > i:
        size = 2 if j+1 < len(T) and T[j+1, j] != 0 else 1
        start = j-2 if j >= 2 and T[j-1, j-2] != 0 else j-1
        end = j + size
        sl = slice(start, end)
        window = T[sl, sl]
        _, (first, second) = _blocks(window)
        # GEES can rotate and re-standardize two copies of a conjugate
        # pair before the selector runs. If their separation is at
        # roundoff, keep both blocks in their current stable order.
        repeated_pair = (size == j-start == 2
                         and abs(first-second) <= 32*_EPS*max(abs(first), abs(second)))
        if first != second and not repeated_pair:
            # Center a real cluster before GEES. Otherwise the QR step
            # can split a tiny conjugate pair next to a repeated real
            # root. Sterbenz's bound makes the subtraction exact.
            center = 0.
            if len(window) > 2 and abs(first.real-second.real) <= .5*abs(second.real):
                center = second.real
                window = window.copy()
                window.flat[::len(window)+1] -= center
                first, second = first-center, second-center

            # GEES passes one complex argument or two real arguments.
            # Both members of a real conjugate pair must move together.
            def select_complex(z):
                return abs(z-second) < abs(z-first)

            def select_real(x, y):
                return select_complex(complex(x, abs(y)))

            select = select_complex if np.iscomplexobj(T) else select_real
            try:
                block, U, moved = la.schur(window, sort=select)
            except la.LinAlgError:
                moved = 0
            rounding = 64*_EPS * component_maximum(T)
            close = abs(first-second) <= max(1e-3 * component_maximum(T[sl, sl]), rounding)
            split = moved == size == 2 and block[1, 0] == 0
            # A pair can only split into real values if its imaginary part
            # is a rounding error.
            if moved == size and (not split or not close and abs(second.imag) <= rounding):
                block.flat[::len(block)+1] += center
                T[:start, sl] = T[:start, sl] @ U
                T[sl, end:] = U.conj().T @ T[sl, end:]
                T[sl, sl] = block
                Z[:, sl] = Z[:, sl] @ U
            elif not close:
                raise la.LinAlgError("Schur blocks are too close to reorder reliably")
        j = start


def _ordered(H, k, keep, which, sigma=None, targets=None):
    """Order diagonal blocks, preserving real pairs across both cutoffs."""
    # Tiny entries would underflow in the iterations of LAPACK.
    exponent = np.frexp(component_maximum(H))[1]
    T, Z = la.schur(scale_power2(H, -exponent))
    sigma = None if sigma is None else complex(scale_power2(np.asarray(sigma), -exponent))
    targets = None if targets is None else scale_power2(np.asarray(targets), -exponent)
    try:
        exchange = la.lapack.get_lapack_funcs("trexc", (T,))
    except ValueError:
        exchange = None
    s = r = i = 0
    while i < max(k, keep):
        target = targets[i] if targets is not None and i < len(targets) else None
        j = i + _first_block(T[i:, i:], which, sigma, target)
        if i != j and exchange is None:
            _exchange_adjacent(T, Z, j, i)
        elif i != j:
            # trexc counts rows and columns starting at one.
            T, Z, status = exchange(T, Z, j+1, i+1, overwrite_a=True, overwrite_q=True)
            if status:
                # T is still a Schur form, with the block part of the way up.
                j = i + _first_block(T[i:, i:], which, sigma, target)
                _exchange_adjacent(T, Z, j, i)
        i += 2 if i + 1 < len(T) and T[i+1, i] != 0 else 1
        if i >= k and not s:
            s = i
        if i < len(T):
            r = i
    T = scale_power2(T, exponent)
    # A run with given targets matches an earlier selection.
    rest = _unselected(T, Z, s) if targets is None and sigma is None else None
    return T[:s, :s], Z[:, :max(s, r)], s, rest


def _eigenpairs(T, rounding=0.):
    """Eigenpairs of a small matrix with entries accurate to ``rounding``."""
    # Keep the small eigensolve in a safe range. Some LAPACK builds
    # return the internally scaled eigenvalues for extreme inputs.
    exponent = np.frexp(component_maximum(T))[1]
    T = scale_power2(T, -exponent)
    w, C = la.eig(T)
    with np.errstate(over="ignore"):
        rounding = np.ldexp(rounding, -exponent)
    center = np.mean(T.diagonal())
    if la.norm(T - center*np.eye(len(T))) <= rounding and _conditioning(C)[0] < len(T):
        # One repeated eigenvalue. Rounding errors alone made these vectors.
        w, C = np.full_like(w, center), np.eye(len(T), dtype=C.dtype)
    return scale_power2(w, exponent), C


def _conditioning(C):
    """Assess independence in the orthonormal Schur basis.

    Backward errors can be tiny on a defective Jordan block. Near
    parallelism at sqrt(machine epsilon) warrants a separate status.
    """
    singular = la.svdvals(C)
    # A 2x2 Jordan block perturbed at roundoff can land either side
    # of sqrt(eps). Allow a small margin at this boundary.
    rank = int(np.count_nonzero(singular > 4*np.sqrt(_EPS)*singular[0]))
    condition = float(singular[0]/singular[-1]) if singular[-1] else np.inf
    return rank, condition


def _orth(space, Q, x):
    """Classical Gram-Schmidt, repeated until a pass leaves the vector as it is.

    A short remainder mostly holds the rounding errors of the pass before.
    Two passes would let the errors in Q grow from one such vector to the next.
    """
    x = space.unit_columns(x)
    if not x.shape[1]:
        return None
    if not Q.shape[1]:
        return x
    remainder = 1.
    for i in range(6):
        x = x - Q @ space.dot(Q, x)
        length = space.norms(x)[0]
        remainder *= length
        if remainder <= 128 * _EPS:
            return None
        x = x / length
        if i and length >= .99:
            return x
    return None


def _rotate(Q, Z):
    """Q[:, :r] = Q @ Z for Z with r columns, a block of rows at a time."""
    for i in range(0, len(Q), _ROWS):
        Q[i:i+_ROWS, :Z.shape[1]] = Q[i:i+_ROWS] @ Z


def _product(Q, Y):
    """Q @ Y without a complex copy of a real Q."""
    if np.iscomplexobj(Y) and not np.iscomplexobj(Q):
        return Q @ Y.real + 1j * (Q @ Y.imag)
    return Q @ Y


def _norms(space, fun, columns):
    """Column norms of a wide array. ``fun`` forms the columns of one slice."""
    return np.concatenate([space.norms(fun(slice(i, min(i+_COLUMNS, columns))))
                           for i in range(0, columns, _COLUMNS)])


def _enlarge(Q, m):
    X = np.empty((len(Q), m), dtype=Q.dtype)
    X[:, :Q.shape[1]] = Q
    return X


def _same(w, previous, limit, spread):
    """Whether two searches selected the same values, up to their conditioning."""
    if len(w) != len(previous):
        return False
    distance = np.abs(w[:, None] - previous[None, :])
    slack = max(1e-6 * min(spread, float(np.max(np.abs(w)))), 100. * float(np.max(limit)))
    # Two selections can contain the same distinct values with different
    # multiplicities. Require a one-to-one match within the tolerance.
    outside = distance > slack
    return not np.any(outside[linear_sum_assignment(outside)])


def _unselected(T, Z, s):
    """The other Ritz values and their unit vectors in the unordered basis.

    With a converged selection the residuals of these vectors are the ones in
    its orthogonal complement.
    """
    if s == len(T):
        return None
    theta, Y = _eigenpairs(T[s:, s:])
    return theta, Z[:, s:] @ (Y / la.norm(Y, axis=0))


def _merit(w, which, real):
    """Larger is better for the requested end of the spectrum."""
    part = {"M": np.abs(w), "R": np.real(w), "I": np.abs(np.imag(w)) if real else np.imag(w)}
    return part[which[1]] if which[0] == "L" else -part[which[1]]


@dataclass
class SearchResult:
    w: np.ndarray
    vectors: np.ndarray
    residuals: np.ndarray
    schur_vectors: np.ndarray
    schur_form: np.ndarray
    schur_residuals: np.ndarray
    restarts: int
    block_width: int
    breakdowns: int
    steps: int
    rank: int
    condition: float
    orthogonality: float
    start_recheck: bool
    reason: str
    size: float
    spread: float
    m: int


def assign(w, aim):
    """Match two lists of values. Returns the index in w for each entry of aim."""
    return linear_sum_assignment(np.abs(aim[:, None] - w[None, :]))[1]


def search(space, op, inverse, k, which, m, maxiter, seed, start, dtype, tol, aim=None,
           scale=0., spread=0., grow=False):
    """Build a local-row Krylov decomposition and retain a leading Schur block.

    With ``aim`` find the pairs at these values. ``grow`` allows a larger
    space than ``m`` within the budget of ``m * maxiter`` steps.
    """
    budget = m * maxiter
    largest = m if not grow else min(space.n, max(4*m, _BASIS_ENTRIES // space.n))
    targets = aim
    if aim is not None and inverse is not None:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            targets = 1./(aim - inverse.sigma)
    Q, FQ = space.checked(
        "Krylov basis", lambda: [np.empty((space.nloc, m), dtype=dtype) for _ in range(2)])
    transform = op if inverse is None else inverse
    # Large entries can hide small eigenvalues of the direct search only.
    rel = EXTREME_FLOOR if inverse is None else 1e-12
    count = random_index = breakdowns = steps = 0
    rechecked = False
    grown = 0
    passes = verification_start = 0
    previous: Optional[np.ndarray] = None
    # A scalar Krylov space can contain at most one direction from an
    # exactly repeated eigenspace. Use independent chains and an extra
    # random guard for a supplied start. In a short restart, unconsumed
    # residuals stay in the queue for later cycles rather than dropping
    # their chains. Only m vectors enter the projection.
    width = 1 if m == space.n else k + start.shape[1]
    pending: Deque[Optional[np.ndarray]] = deque([None] * width)
    if start.shape[1]:
        pending[0] = start.astype(dtype)
    for iteration in range(maxiter):
        # A long search needs a larger space, sooner once its selection has
        # converged.
        larger = min(2*m, largest, count + budget - steps)
        if larger > m and iteration - grown >= (10 if previous is None else 3):
            m = larger
            # Free each old array before the next one is allocated.
            Q = Q[:, :count].copy()
            Q = _enlarge(Q, m)
            FQ = FQ[:, :count].copy()
            FQ = _enlarge(FQ, m)
            grown = iteration
        while count < m:
            x = pending.popleft()
            candidate = None if x is None else _orth(space, Q[:, :count], x)
            if candidate is None:
                if steps == 0 and start.shape[1]:
                    raise ValueError("v0 must be nonzero")
                if iteration or count >= width:
                    breakdowns += 1
                for _ in range(4):
                    x = space.random(1, seed + random_index, dtype)
                    random_index += 1
                    candidate = _orth(space, Q[:, :count], x)
                    if candidate is not None:
                        break
                else:
                    raise la.LinAlgError("could not generate an independent Arnoldi vector")
            Q[:, count:count+1] = candidate
            FQ[:, count:count+1] = transform(candidate)
            steps += 1
            pending.append(FQ[:, count:count+1])
            count += 1
        x = candidate = None  # A view would keep FQ alive when it is replaced.

        # For a shift the largest inverse Ritz values are nearest the target.
        # Extract eigenpairs from the original operator restricted to the
        # selected subspace. This avoids reciprocal error magnification.
        if inverse is not None and m == space.n:
            # The whole space does not need the inverse, whose rounding errors
            # are large next to an eigenvalue.
            for i in range(0, m, _COLUMNS):
                FQ[:, i:i+_COLUMNS] = op(Q[:, i:i+_COLUMNS])
        H = space.dot(Q, FQ)
        size = float(np.max(_norms(space, lambda c: FQ[:, c], m)))
        # The selection check is in the coordinates of the search operator,
        # which can be the inverse of a shifted matrix.
        projected_width = float(np.max(_norms(
            space, lambda c: FQ[:, c] - Q[:, c]*H.diagonal()[c], m)))
        if inverse is None:
            # Q is orthonormal, so this is a lower bound for the norm.
            scale = max(scale, size)
            spread = max(spread, projected_width)
        # The second search also has to retain the next Ritz value.
        low = k if previous is None else min(len(previous)+1, m-1)
        keep = max(low, min(m//2, m-len(pending)-1)) if m < space.n else k
        near, wanted = (None, targets) if inverse is None or m < space.n else (inverse.sigma, aim)
        T, Z, s, rest = space.root("Schur ordering", _ordered, H, k, keep, which, near, wanted)
        chosen = _blocks(T)[1]
        S = Q @ Z[:, :s]
        if inverse is None:
            AS = FQ @ Z[:, :s]
        else:
            AS = op(S)
            T, U, _, _ = space.root("shifted Schur projection", _ordered,
                                 space.dot(S, AS), s, s, which, inverse.sigma)
            S, AS = S @ U, AS @ U
        w, C = space.root("Schur eigenvectors", _eigenpairs, T, EXTREME_FLOOR*scale)
        X = S @ C
        value = w
        if aim is not None and len(aim) == s:
            value = np.empty_like(aim)
            value[space.root("target matching", assign, w, aim)] = aim
        projected = space.norms(AS @ C - X*value)
        if tol is not None:
            limit = np.full(s, tol)
        else:
            shifted = np.inf if inverse is None else np.abs(value - inverse.sigma)
            limit = residual_limits(value, scale, floor=rel, spread=np.minimum(spread, shifted))
        # The vectors cannot fit an inaccurate target any better.
        off_target = aim is not None and bool(
            np.any(np.abs(value - w) > 1.1*limit)
            and np.all(space.norms(AS @ C - X*w) <= .1*limit))
        last = (iteration + 1 == maxiter or steps + m > budget or m == space.n or s == m
                or off_target)
        # The second search below cannot reduce the residuals of the first
        # any more. Leave room for rotations within the selection.
        margin = 1. if previous is not None or last or targets is not None else .25
        if last or np.all(projected <= margin * limit):
            res = space.norms(op(X) - X*value)
            schur_res = space.norms(op(S) - S @ T)
            verified = (np.all(res <= margin * limit)
                        and np.all(schur_res <= margin * np.max(limit)))
            # A short search can have little weight along the wanted direction
            # even on a normal matrix. Test the other Ritz residuals against
            # half the gap until the complement has been explored further.
            # Count consecutive independent checks of the same selection.
            settled = True
            if verified and rest is not None and previous is not None:
                theta, Y = rest
                real = dtype.kind != "c"
                HY = H @ Y
                error = _norms(space, lambda c: _product(FQ, Y[:, c]) - _product(Q, HY[:, c]),
                               len(theta))
                lead = np.min(_merit(chosen, which, real)) - _merit(theta, which, real)
                floor = residual_limits(theta, size, floor=rel, spread=projected_width)
                allowance = 2. if m-s >= _GUARD else 1.
                if steps - verification_start < min(4*_GUARD, space.n-s):
                    allowance = .5
                settled = bool(np.all(error <= np.maximum(allowance * lead, floor)))
            if verified and settled and targets is None and m < space.n:
                same = previous is not None and _same(w, previous, limit, spread)
                passes = passes + 1 if same else 0
                settled = passes * (m-s) >= _GUARD
                if not settled and not last:
                    # Short chains can overlook an eigenvector. Keep the
                    # selection and search its complement with one long random
                    # chain. The block above has already looked for repeated
                    # eigenvalues. A narrow space repeats this search.
                    previous = w
                    if not same:
                        verification_start = steps
                    grown = iteration
                    _rotate(Q, Z[:, :s])
                    _rotate(FQ, Z[:, :s])
                    count = s
                    pending = deque([space.random(1, seed+random_index, dtype)])
                    random_index += 1
                    continue
            if (verified and settled) or last:
                rank, cond = space.root("eigenvector independence", _conditioning, C)
                defect = float(np.max(np.abs(space.dot(S, S) - np.eye(s))))
                # An exact supplied invariant direction can satisfy every
                # residual test before the random chains reveal a better
                # target. Reserve a fresh search inside the cycle budget.
                suspect = (verified and m < space.n and start.shape[1] > 0 and not rechecked
                           and (iteration == 0 or breakdowns > 0))
                if suspect and not last:
                    rechecked = True
                    count = 0
                    pending = deque(space.random(1, seed+random_index+i, dtype)
                                    for i in range(width))
                    random_index += width
                    continue
                if suspect:
                    reason = "start_unverified"
                elif defect > 1.e-8:
                    reason = "schur_orthogonality"
                elif verified and rank < s:
                    reason = "ill_conditioned_eigenvectors"
                elif verified and settled:
                    reason = "converged"
                elif verified:
                    reason = "selection_unverified"
                elif off_target:
                    reason = "residual"
                elif np.all(res <= limit):
                    reason = "subspace_residual"
                elif m == space.n:
                    reason = "residual_check"
                elif s == m:
                    reason = "restart_space"
                else:
                    reason = "iteration_limit"
                return SearchResult(w, X, res, S, T, schur_res, iteration, width,
                                    breakdowns, steps, rank, cond, defect, rechecked, reason,
                                    scale, spread, m)

        # Save the residual directions of all chains before truncation.
        # Rotating Q and FQ retains the Arnoldi decomposition without
        # reapplying the operator to the leading Schur subspace.
        pending = deque(None if x is None else _orth(space, Q, x) for x in pending)
        count = Z.shape[1]
        _rotate(Q, Z)
        _rotate(FQ, Z)
    raise AssertionError("unreachable iteration limit")
