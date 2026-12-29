"""Locally optimal block preconditioned CG for Hermitian definite pencils.

The trial space is [X, D, W] with an M-orthonormal eigenvector block X,
old search directions D and preconditioned residuals W. Converged columns stay
in X and are omitted when forming W. See Knyazev, SIAM J. Sci. Comput. 23
(2001), 517-541, DOI 10.1137/S1064827500366124.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from ._block_space import BlockMap, BlockSpace, _dtype
from ._params import check_int, check_tol, residual_limits

_EPS = np.finfo(float).eps


def choose_method(A, method, M, preconditioner, constraints, v0):
    if method not in ("auto", "trlan", "lobpcg"):
        raise ValueError("method must be 'auto', 'trlan' or 'lobpcg'")
    if method == "trlan":
        if any(o is not None for o in (M, preconditioner, constraints)):
            raise ValueError("select method='lobpcg' for a mass matrix, preconditioner or constraints")
        return "trlan"
    if method == "lobpcg" or any(o is not None for o in (M, preconditioner, constraints)):
        return "lobpcg"
    if _dtype(A).kind == "c" or (v0 is not None and (np.ndim(v0) == 2 or np.iscomplexobj(v0))):
        return "lobpcg"
    return "trlan"


def _options(n, k, which, tol, m, maxiter, seed, tr_factor, check_multiplicity, allow_dense):
    k = check_int(k, "k", 1)
    if which not in ("SA", "LA"):
        raise ValueError("which must be 'SA' or 'LA'")
    if k > n:
        raise ValueError("k cannot exceed the number of rows")
    if m is not None or tr_factor != .25:
        raise ValueError("m and tr_factor only apply to trlan")
    if not isinstance(allow_dense, (bool, np.bool_)):
        raise TypeError("allow_dense must be a boolean")
    if n > 1 and k == n and not allow_dense:
        raise ValueError("k == n requires allow_dense=True")
    if not isinstance(check_multiplicity, (bool, np.bool_)):
        raise TypeError("check_multiplicity must be a boolean")
    return (k, which, check_tol(tol), check_int(maxiter, "maxiter", 0),
            check_int(seed, "seed"), bool(check_multiplicity), bool(allow_dense))


def _check_mass(op):
    if op is None or op.explicit is None:
        return
    B = op.explicit
    if np.any(B.diagonal().real <= 0.):
        raise ValueError("M must be positive definite")
    if B.shape[0] <= 200:
        try:
            la.cholesky(B.toarray() if sp.issparse(B) else B)
        except la.LinAlgError as exc:
            raise ValueError("M must be positive definite") from exc


def _hermitian(H):
    return .5*H + .5*H.conj().T


def _projected_form(space, X, Y, name):
    """Reject a visibly non-Hermitian action before averaging its projection.

    The projection can vanish by cancellation, particularly for indefinite
    A. Bound rounding error using absolute products in that case.
    """
    G = space.dot(X, Y)
    defect = np.max(np.abs(G - G.conj().T))
    tolerance = 1.e-8 * np.max(np.abs(G))
    if defect > tolerance:
        products = space.dot(np.abs(X), np.abs(Y))
        if defect > tolerance + 4096 * _EPS * np.max(products):
            raise ValueError(f"{name} must be Hermitian on the search space")
    return G


def _whiten(G, scale, limit):
    """Rank-revealing whitening of a projected positive definite metric."""
    diag = G.diagonal().real
    if np.any(diag < -256 * _EPS * scale):
        raise ValueError("M must be positive definite on the search space")
    keep = diag > (64*_EPS)**2 * scale
    inv = np.zeros_like(diag)
    inv[keep] = 1. / np.sqrt(diag[keep])
    W = _hermitian((G * inv) * inv[:, None])
    w, V = la.eigh(W)
    cutoff = 128 * _EPS * len(w) * max(1., w[-1])
    if w[0] < -cutoff:
        raise ValueError("M must be positive definite on the search space")
    select = np.flatnonzero(w > cutoff)[-limit:]
    return (inv[:, None] * V[:, select]) / np.sqrt(w[select])


def _orth(space, M, S, Q, MQ):
    """Project twice, drop dependent directions, and refine the M-orthogonal basis."""
    limit = space.n - Q.shape[1]
    if not S.shape[1] or limit <= 0:
        return S[:, :0], S[:, :0]
    S = space.unit_columns(S)
    if not S.shape[1]:
        return S, S
    for _ in range(2):
        MS = M(S)
        scale = _projected_form(space, S, MS, "M").diagonal().real
        if np.any(scale <= 0.):
            raise ValueError("M must be positive definite on the search space")
        if Q.shape[1]:
            for _ in range(2):
                h = space.dot(Q, MS)
                S, MS = S - Q @ h, MS - MQ @ h
        Z = space.root("mass orthogonalization", _whiten, space.dot(S, MS), scale, limit)
        S, MS = S @ Z, MS @ Z
        if not S.shape[1]:
            break
    return S, MS


def _project(H, G, width, largest, active, fixed):
    """Rayleigh-Ritz and a complementary basis for the old directions.

    The `fixed` columns of the block stay as they are and the others are
    sought in their complement. Express old active vectors in the unused Ritz
    basis, then use an SVD there. This avoids subtracting nearly identical
    converged eigenvectors.
    """
    H, G = _hermitian(H), _hermitian(G)
    metric = G
    basis = np.eye(len(H), dtype=H.dtype)
    held, free = basis[:, fixed], np.delete(basis, fixed, axis=1)
    values = H.diagonal().real[fixed] / G.diagonal().real[fixed]
    if len(fixed):
        free = free - held @ la.solve(held.T @ G @ held, held.T @ G @ free)
        H, G = (_hermitian(free.conj().T @ B @ free) for B in (H, G))
    try:
        w, V = la.eigh(H, G)
    except la.LinAlgError as exc:
        raise ValueError("projected mass matrix must be positive definite") from exc
    if largest:
        w, V = w[::-1], V[:, ::-1]
    V = free @ V
    count = width - len(fixed)
    F = V[:, count:]
    if F.shape[1]:
        C = F.conj().T @ metric[:, active]
        U, singular, _ = la.svd(C, full_matrices=False)
        F = F @ U[:, singular > 64*_EPS]
    w, Y = np.r_[values, w[:count]], np.hstack([held, V[:, :count]])
    order = np.argsort(-w if largest else w, kind="stable")
    return w[order], Y[:, order], F


def _growth(space, X, AX):
    lengths = space.norms(X)
    keep = lengths > 0.
    return float(np.max(space.norms(AX)[keep] / lengths[keep], initial=0.))


def _ritz(space, Z, AZ, MZ, width, largest, active, fixed=()):
    H = _projected_form(space, Z, AZ, "A")
    G = _projected_form(space, Z, MZ, "M")
    w, Y, F = space.root("LOBPCG projection", _project, H, G, width, largest, active,
                         np.asarray(fixed, dtype=int))
    return w, (Z @ Y, AZ @ Y, MZ @ Y), (Z @ F, AZ @ F, MZ @ F)


def _initialize(space, M, v0, constraints, k, seed, check, dtype):
    empty = np.empty((space.nloc, 0), dtype=dtype)
    Q, MQ = _orth(space, M, constraints.astype(dtype), empty, empty)
    free = space.n - Q.shape[1]
    if free < k:
        raise ValueError("constraints leave fewer than k available directions")
    if v0.shape[1] > k:
        raise ValueError("v0 may contain at most k columns")
    X, MX = _orth(space, M, v0.astype(dtype), Q, MQ)
    rank = X.shape[1]
    # With a supplied start, preserve k independent random directions to
    # search eigenspaces invisible to the given columns. Check one guard.
    width = min(free, k + rank) if check else k
    for attempt in range(4):
        if X.shape[1] == width:
            break
        D, MD = _orth(space, M, space.random(width - X.shape[1], seed+attempt, dtype),
                      np.hstack([Q, X]), np.hstack([MQ, MX]))
        X, MX = np.hstack([X, D]), np.hstack([MX, MD])
    if X.shape[1] < width:
        raise ValueError("could not construct a full-rank initial subspace")
    return X, MX, Q, MQ, rank


def lobpcg(A, k, *, which, M, preconditioner, constraints, tol, m, maxiter, v0,
           seed, tr_factor, check_multiplicity, allow_dense, rows=None):
    """Shared serial and distributed driver, returning local eigenvectors."""
    space = BlockSpace(A, rows)
    opts = space.checked("LOBPCG options", _options, space.n, k, which, tol, m, maxiter,
                         seed, tr_factor, check_multiplicity, allow_dense)
    space.same((opts, M is None, preconditioner is None), "LOBPCG options")
    k, which, tol, maxiter, seed, check, _ = opts
    init = space.initial(v0, "v0")
    fixed = space.initial(constraints, "constraints")
    op = BlockMap(space, A, "A")
    mass = None if M is None else BlockMap(space, M, "M")
    space.checked("mass matrix", _check_mass, mass)
    B = (lambda X: X) if mass is None else mass
    dtype = np.result_type(op.dtype, float if mass is None else mass.dtype,
                           init.dtype, fixed.dtype)
    prec = None if preconditioner is None else BlockMap(
        space, preconditioner, "preconditioner", hermitian=False, inverse=True, fallback=dtype)
    if prec is not None:
        dtype = np.result_type(dtype, prec.dtype)
    X, MX, Q, MQ, initial_rank = _initialize(space, B, init, fixed, k, seed, check, dtype)
    width = X.shape[1]
    target = min(width, k+1)
    largest = which == "LA"
    AX = op(X)
    # The largest amplification seen estimates the norm of A. The initial
    # block holds a random direction unless the caller supplied every column.
    size = 0. if tol is not None else _growth(space, X, AX)
    w, vectors, directions = _ritz(space, X, AX, MX, width, largest, np.arange(width))
    rank_drops = 0
    restarts = 0
    stalled = False
    step = 0
    searched = width
    while True:
        X, AX, MX = vectors
        D, AD, MD = directions
        # Verify against the original products before terminating. Refresh
        # long recurrences periodically even when the tolerance is still far.
        for refresh in (False, True):
            if refresh:
                AX, MX = op(X), B(X)
            R = AX - MX * w
            true = space.norms(R)
            if Q.shape[1]:
                R = R - MQ @ space.dot(Q, R)
            projected = space.norms(R)
            if tol is None:
                size = max(size, _growth(space, X, AX))
                limit = residual_limits(w, size * space.norms(X), space.norms(MX))
            else:
                limit = np.full(width, tol)
            ready = bool(np.all(projected[:target] <= limit[:target]))
            if not (ready or step == maxiter or stalled or (step and step % 20 == 0)):
                break
        if ready or step == maxiter or stalled:
            break
        active = np.flatnonzero(projected > limit)
        # Rounding would keep rotating a converged vector into its neighbors,
        # and then the others hardly converge. Hold it fixed between two
        # refreshes, and start new directions when the set of searched ones changes.
        fixed = np.flatnonzero(projected <= limit) if step % 20 else ()
        if len(active) != searched:
            D, AD, MD = directions = tuple(a[:, :0] for a in directions)
            searched = len(active)
        W = R[:, active]
        if prec is not None:
            W = prec(W)
        W, MW = _orth(space, B, W, np.hstack([Q, X, D]), np.hstack([MQ, MX, MD]))
        rank_drops += len(active) - W.shape[1]
        if not W.shape[1]:
            # Restart without the old directions once. A zero-rank
            # preconditioned residual after that is a genuine stall.
            if D.shape[1]:
                directions = tuple(a[:, :0] for a in directions)
                restarts += 1
            else:
                stalled = True
            continue
        Z = np.hstack([X, D, W])
        AW = op(W)
        if tol is None:
            size = max(size, _growth(space, W, AW))
        AZ = np.hstack([AX, AD, AW])
        MZ = np.hstack([MX, MD, MW])
        w, vectors, directions = _ritz(space, Z, AZ, MZ, width, largest, active, fixed)
        step += 1

    metric = _projected_form(space, X[:, :k], MX[:, :k], "M")
    orthogonality = float(np.max(np.abs(metric - np.eye(k))))
    nconv = int(np.count_nonzero(true[:k] <= limit[:k]))
    converged = ready and nconv == k and orthogonality <= 1.e-8
    if orthogonality > 1.e-8:
        reason = "orthogonality_check"
    elif converged:
        reason = "converged"
    elif ready:
        reason = "projected_only"
    elif stalled:
        reason = "rank_deficient"
    else:
        reason = "iteration_limit"
    info = dict(method="lobpcg", which=which, tol=float(np.max(limit[:k])), seed=seed, nconv=nconv,
                converged=converged, reason=reason, matvecs=op.products,
                mass_products=0 if mass is None else mass.products,
                preconditioner_products=0 if prec is None else prec.products,
                iterations=step, restarts=restarts, block_width=width,
                initial_rank=initial_rank, rank_drops=rank_drops, constraint_rank=Q.shape[1],
                orthogonality_error=orthogonality,
                projected_residuals=projected[:k].copy(), guard=width > k,
                multiplicity="random_block" if check else "residual_only", dense=False)
    return w[:k].copy(), X[:, :k].copy(), true[:k].copy(), info
