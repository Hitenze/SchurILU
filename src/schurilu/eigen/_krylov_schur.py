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

from schurilu._operators import scale_power2
from ._params import EXTREME_FLOOR, component_maximum, residual_limits

_EPS = np.finfo(float).eps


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
            if moved == size and not (size == 2 and block[1, 0] == 0):
                block.flat[::len(block)+1] += center
                T[:start, sl] = T[:start, sl] @ U
                T[sl, end:] = U.conj().T @ T[sl, end:]
                T[sl, sl] = block
                Z[:, sl] = Z[:, sl] @ U
            elif abs(first-second) > 1e-3 * component_maximum(T[sl, sl]):
                raise la.LinAlgError("Schur blocks are too close to reorder reliably")
        j = start


def _ordered(H, k, keep, which, sigma=None, targets=None):
    """Order diagonal blocks, preserving real pairs across both cutoffs."""
    T, Z = la.schur(H)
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
    # A run with given targets matches an earlier selection.
    guard = _guard(T, Z, s, which) if targets is None and sigma is None else None
    return T[:s, :s], Z[:, :max(s, r)], s, guard


def _eigenpairs(T):
    # Keep the small eigensolve in a safe range. Some LAPACK builds
    # return the internally scaled eigenvalues for extreme inputs.
    exponent = np.frexp(component_maximum(T))[1]
    w, C = la.eig(scale_power2(T, -exponent))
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
    """Twice-applied classical Gram-Schmidt with a scale-aware breakdown test."""
    x = space.unit_columns(x)
    if not x.shape[1]:
        return None
    if Q.shape[1]:
        for _ in range(2):
            x = x - Q @ space.dot(Q, x)
    length = space.norms(x)[0]
    if length <= 128 * _EPS:
        return None
    return x / length


def _same(w, previous, limit):
    """Whether two searches selected the same values, up to their conditioning."""
    if len(w) != len(previous):
        return False
    distance = np.abs(w[:, None] - previous[None, :])
    slack = max(1e-6 * float(np.max(np.abs(w))), 100. * float(np.max(limit)))
    return bool(np.all(distance.min(axis=0) <= slack) and np.all(distance.min(axis=1) <= slack))


def _guard(T, Z, s, which):
    """The best unselected Ritz value and its vector in the unordered basis.

    With a converged selection the residual of this vector is the one in its
    orthogonal complement.
    """
    if s == len(T):
        return None
    block = T[s:, s:]
    starts, w = _blocks(block)
    theta = w[np.searchsorted(starts, _first_block(block, which, None, None))]
    values, Y = la.eig(block)
    y = Y[:, np.argmin(np.abs(values - theta))]
    return theta, Z[:, s:] @ (y / la.norm(y))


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


def search(space, op, inverse, k, which, m, maxiter, seed, start, dtype, tol, targets=None,
           scale=0.):
    """Build a local-row Krylov decomposition and retain a leading Schur block."""
    Q = np.empty((space.nloc, m), dtype=dtype)
    FQ = np.empty_like(Q)
    transform = op if inverse is None else inverse
    # Large entries can hide small eigenvalues of the direct search only.
    rel = EXTREME_FLOOR if inverse is None else 1e-12
    count = random_index = breakdowns = steps = 0
    rechecked = False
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

        # For a shift the largest inverse Ritz values are nearest the target.
        # Extract eigenpairs from the original operator restricted to the
        # selected subspace. This avoids reciprocal error magnification.
        H = space.dot(Q, FQ)
        if inverse is None:
            # Q is orthonormal, so this is a lower bound for the norm.
            scale = max(scale, float(np.max(space.norms(FQ))))
        # The second search also has to retain the next Ritz value.
        low = k if previous is None else min(len(previous)+1, m-1)
        keep = max(low, min(m//2, m-len(pending)-1)) if m < space.n else k
        T, Z, s, guard = space.root("Schur ordering", _ordered, H, k, keep, which, None, targets)
        chosen = _blocks(T)[1]
        S = Q @ Z[:, :s]
        if inverse is None:
            AS = FQ @ Z[:, :s]
        else:
            AS = op(S)
            T, U, _, _ = space.root("shifted Schur projection", _ordered,
                                 space.dot(S, AS), s, s, which, inverse.sigma)
            S, AS = S @ U, AS @ U
        w, C = space.root("Schur eigenvectors", _eigenpairs, T)
        X = S @ C
        projected = space.norms(AS @ C - X*w)
        limit = residual_limits(w, scale, floor=rel) if tol is None else np.full(len(w), tol)
        last = iteration + 1 == maxiter or m == space.n or s == m
        # The second search below cannot reduce the residuals of the first
        # any more. Leave room for rotations within the selection.
        margin = 1. if previous is not None or last or targets is not None else .25
        if last or np.all(projected <= margin * limit):
            res = space.norms(op(X) - X*w)
            schur_res = space.norms(op(S) - S @ T)
            verified = (np.all(res <= margin * limit)
                        and np.all(schur_res <= margin * np.max(limit)))
            # An eigenvalue better than the selected ones first shows up as the
            # next Ritz value. Resolve that one up to its distance from them,
            # and well below it in the second search if m has room to keep it:
            # on a loose test it can still be moving toward a better one.
            settled = True
            if verified and guard is not None:
                theta, y = guard
                y = y[:, None]
                error = space.norms(FQ @ y - Q @ (H @ y))[0]
                lead = np.min(_merit(chosen, which, dtype.kind != "c")) - _merit(
                    theta, which, dtype.kind != "c")
                floor = residual_limits(theta, float(np.max(space.norms(FQ))), floor=rel)
                if previous is not None and Z.shape[1] > s:
                    lead *= .01
                settled = bool(error <= max(lead, floor))
            if (verified and settled and not last and targets is None
                    and (previous is None or not _same(w, previous, limit))):
                # Short chains can overlook an eigenvector. Keep the selection
                # and search its complement with one long random chain. The
                # block above has already looked for repeated eigenvalues.
                previous = w
                Q[:, :s], FQ[:, :s] = Q @ Z[:, :s], FQ @ Z[:, :s]
                count = s
                pending = deque([space.random(1, seed+random_index, dtype)])
                random_index += 1
                continue
            settled = settled and (m == space.n or targets is not None or previous is not None
                                   and _same(w, previous, limit))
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
                                    scale)

        # Save the residual directions of all chains before truncation.
        # Rotating Q and FQ retains the Arnoldi decomposition without
        # reapplying the operator to the leading Schur subspace.
        pending = deque(None if x is None else _orth(space, Q, x) for x in pending)
        count = Z.shape[1]
        Q[:, :count] = Q @ Z
        FQ[:, :count] = FQ @ Z
    raise AssertionError("unreachable iteration limit")
