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
from ._params import ROUNDING_FACTOR, check_int, check_tol, extreme_limits, rounding_limits

_EPS, _TINY = np.finfo(float).eps, np.finfo(float).tiny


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


def _check_cholesky(B):
    try:
        la.cholesky(B)
    except la.LinAlgError as exc:
        raise ValueError("M must be positive definite") from exc


def _mass_diagonal(op, M):
    """Check an explicit mass matrix and return its (local) diagonal, None for an operator."""
    B = op.explicit
    if B is None:
        local = getattr(M, "_local_rows", None)
        if local is None:
            return None
        diagonal = local.diagonal(op.space.rows.start) if op.space.nloc else np.zeros(0)
    else:
        diagonal = B.diagonal()
    if np.any(diagonal.real <= 0.):
        raise ValueError("M must be positive definite")
    if B is not None and B.shape[0] <= 200:
        _check_cholesky(B.toarray() if sp.issparse(B) else B)
    return diagonal.real.astype(float)


def _inverse_scale(space, mass, diagonal, seed):
    """An approximate diagonal of M⁻¹ that removes large differences in scale.

    An explicit M supplies its diagonal. For an operator, random sign vectors
    show the row norms, and a few rounds of symmetric scaling equalize them.
    """
    if mass is None:
        return 1.
    if diagonal is not None:
        # Only the ratios matter. A tiny M has no representable inverse.
        return 1. / (diagonal / space.largest(diagonal))[:, None]
    signs = np.where(space.random(8, seed, np.dtype(float)) < 0., -1., 1.)
    scale = np.ones((space.nloc, 1))
    for step in range(8):
        # The mean of eight samples varies by itself, so ignore small spreads.
        rows = scale * np.abs(mass(scale * signs))
        peak = rows.max(axis=1, initial=0., keepdims=True)
        norms = peak * np.sqrt(np.square(rows / np.where(peak > 0., peak, 1.))
                               .mean(axis=1, keepdims=True))
        top = space.largest(norms)
        if not top:
            break
        norms = np.where(norms > 0., norms / top, 1.)
        if space.largest(1. / norms) < (10. if step else 100.):
            break
        scale = scale / np.sqrt(norms)
    return np.square(scale)


def _hermitian(H):
    return .5*H + .5*H.conj().T


def _projected_form(space, X, Y, name, size=0.):
    """Reject a visibly non-Hermitian action before averaging its projection.

    The projection can vanish by cancellation, particularly for indefinite
    A, and so can the products of vectors in a null space. Bound the rounding
    error using absolute products and the norm of the operator (`size`).
    """
    G = space.dot(X, Y)
    defect = np.max(np.abs(G - G.conj().T))
    tolerance = 1.e-8 * np.max(np.abs(G))
    if defect > tolerance:
        products = space.dot(np.abs(X), np.abs(Y))
        rounding = np.max(products) + size * np.max(space.norms(X))**2
        if defect > tolerance + 4096 * _EPS * rounding:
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
        scale = _projected_form(space, S, MS, "M", getattr(M, "size", 0.)).diagonal().real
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
    bounds = (float(np.min(w)), float(np.max(w))) if len(w) else (np.inf, -np.inf)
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
    return w[order], Y[:, order], F, bounds


def _growth(space, X, AX):
    lengths = space.norms(X)
    keep = lengths > 0.
    return float(np.max(space.norms(AX)[keep] / lengths[keep], initial=0.))


def _ritz(space, Z, AZ, MZ, sizes, width, largest, active, fixed=()):
    H = _projected_form(space, Z, AZ, "A", sizes[0])
    G = _projected_form(space, Z, MZ, "M", sizes[1])
    w, Y, F, bounds = space.root("LOBPCG projection", _project, H, G, width, largest, active,
                                 np.asarray(fixed, dtype=int))
    return w, (Z @ Y, AZ @ Y, MZ @ Y), (Z @ F, AZ @ F, MZ @ F), bounds


def _independent(space, C):
    """An orthonormal basis of the columns, without those that depend on earlier ones."""
    Q = C[:, :0]
    for c in space.unit_columns(C).T:
        q = c[:, None]
        for _ in range(2):
            q = q - Q @ space.dot(Q, q)
        if space.norms(q)[0] > 64 * _EPS:
            Q = np.hstack([Q, space.unit_columns(q)])
        if Q.shape[1] == space.n:
            break
    return Q


def _constraint_basis(space, M, C, spread):
    """An M-orthonormal basis of all independent constraints.

    The Gram matrix used by `_orth` squares the condition number and can lose
    directions, and a lost constraint gives an excluded eigenpair. Pass it a
    basis that is orthonormal up to the condition of the scaled M.
    """
    empty = C[:, :0]
    if not C.shape[1]:
        return empty, empty
    basis = _independent(space, C)
    scaled = _independent(space, basis / spread) * spread
    Q, MQ = _orth(space, M, scaled, empty, empty)
    if Q.shape[1] < scaled.shape[1]:
        Q = MQ = empty
        for c in scaled.T:
            q, mq = _orth(space, M, c[:, None], Q, MQ)
            Q, MQ = np.hstack([Q, q]), np.hstack([MQ, mq])
    if Q.shape[1] < basis.shape[1]:
        raise ValueError("the constraints are numerically dependent in the M inner product")
    return Q, MQ


def _initialize(space, M, v0, constraints, k, seed, check, dtype, spread):
    Q, MQ = _constraint_basis(space, M, constraints.astype(dtype), spread)
    free = space.n - Q.shape[1]
    if free < k:
        raise ValueError("constraints leave fewer than k available directions")
    if v0.shape[1] > k:
        raise ValueError("v0 may contain at most k columns")
    X, MX = _orth(space, M, v0.astype(dtype), Q, MQ)
    rank = X.shape[1]
    # With a supplied start, preserve k independent random directions to
    # search eigenspaces invisible to the given columns. One more helps to
    # resolve clusters at the cutoff for a start of several columns.
    width = min(free, k + rank + int(rank > 1)) if check else k
    for attempt in range(4):
        if X.shape[1] == width:
            break
        start = space.random(width - X.shape[1], seed+attempt, dtype) * spread
        D, MD = _orth(space, M, start, np.hstack([Q, X]), np.hstack([MQ, MX]))
        X, MX = np.hstack([X, D]), np.hstack([MX, MD])
    if X.shape[1] < width:
        raise ValueError("could not construct a full-rank initial subspace")
    return X, MX, Q, MQ, rank


def _dual_norms(space, B, R, inverse):
    """Lower bounds of the norms of R in M⁻¹, the ones that bound the eigenvalue errors.

    The 2-norm of a residual hides its light entries when the entries of M
    differ by many orders of magnitude. `inverse` approximates M⁻¹ by a
    diagonal. The bounds hold for any choice. With the inverse diagonal of M
    they are sharp up to the condition number of the diagonally scaled M.
    """
    Z = R * inverse
    lengths = space.norms(Z)
    Z = Z / np.where(lengths > 0., lengths, 1.)
    masses = space.column_dots(Z, B(Z)).real
    return np.abs(space.column_dots(Z, R)) / np.sqrt(np.where(masses > 0., masses, 1.))


def _rounding_errors(space, op, B, X, AX, MX, w, seed, spread):
    """Residuals that products would leave for exact eigenvectors.

    Without rounding, the products of X and U would add up to that of X + U.
    """
    U = space.random(X.shape[1], seed, X.dtype) * spread
    U = U * (space.norms(X) / space.norms(U))
    Z = .5 * X + .5 * U
    E = op(Z) - .5 * op(U) - .5 * AX
    if MX is not X:
        E = E - (B(Z) - .5 * B(U) - .5 * MX) * w
    return 2. * E


@np.errstate(under="ignore")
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
    diagonal = None if mass is None else space.checked("mass matrix", _mass_diagonal, mass, M)
    space.same(diagonal is None, "mass matrix")
    if rows is not None and mass is not None and diagonal is not None and space.n <= 200:
        full = rows.allgather(mass(np.eye(space.n)[rows.rows]))
        space.root("mass matrix", _check_cholesky, full)
    B = (lambda X: X) if mass is None else mass
    dtype = np.result_type(op.dtype, float if mass is None else mass.dtype,
                           init.dtype, fixed.dtype)
    prec = None if preconditioner is None else BlockMap(
        space, preconditioner, "preconditioner", hermitian=False, inverse=True, fallback=dtype)
    if prec is not None:
        dtype = np.result_type(dtype, prec.dtype)
    # The start and the constraints can lie in a null space. Another random
    # vector shows the size of the operators and of their rounding errors.
    probe = space.unit_columns(space.random(1, seed+4, np.dtype(float)))
    for operator in (op,) if mass is None else (op, mass):
        operator.size = _growth(space, probe, operator(probe))
    inverse = _inverse_scale(space, mass, diagonal, seed+5)
    X, MX, Q, MQ, initial_rank = _initialize(space, B, init, fixed, k, seed, check, dtype,
                                             np.sqrt(inverse))
    width = X.shape[1]
    # The supplied columns can be exact eigenvectors that nobody asked for.
    # Only k further converged pairs show that the search has finished.
    target = min(width, k + initial_rank)
    largest = which == "LA"
    AX = op(X)
    # The largest amplification seen estimates the norm of A, and the extreme
    # Ritz values the norm and the spectral width of the pencil.
    op.size = max(op.size, _growth(space, X, AX))
    sizes = lambda: (op.size, 1. if mass is None else mass.size)
    w, vectors, directions, (low, high) = _ritz(space, X, AX, MX, sizes(), width, largest,
                                         np.arange(width))
    rank_drops = 0
    restarts = 0
    stalled = False
    # Steps since the largest residual, relative to its limit, was last halved.
    lowest, waiting = np.inf, 0
    floor = np.full(width, np.inf)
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
                op.size = max(op.size, _growth(space, X, AX))
                size = op.size * space.norms(X), space.norms(MX), high - low
                limit = extreme_limits(w, *size)
            else:
                limit = np.full(width, tol)
            small = projected <= limit
            if tol is None:
                excess = projected / np.maximum(limit, _TINY)
            pencil = max(abs(low), abs(high))
            if tol is None and mass is not None and small.any():
                dual = _dual_norms(space, B, R[:, small], inverse)
                bound = extreme_limits(w[small], pencil, spread=high - low)
                excess[small] = dual / np.maximum(bound, _TINY)
                small[small] = dual <= bound
            ready = bool(small[:target].all())
            rough = False
            if tol is None and not ready:
                cap = rounding_limits(w, *size)
                # Slow convergence can look like a stall for a few steps.
                factor = ROUNDING_FACTOR if waiting > 4 else ROUNDING_FACTOR / 6
                near = projected <= np.maximum(limit, np.minimum(cap, 2 * factor * floor))
                rough = waiting in (4, 12) and bool(near[:target].all())
            if refresh and rough:
                # The residuals no longer fall. Accept them at the rounding errors
                # of the products.
                E = _rounding_errors(space, op, B, X, AX, MX, w, seed+6, np.sqrt(inverse))
                if Q.shape[1]:
                    E = E - MQ @ space.dot(Q, E)
                floor = space.norms(E)
                bound = np.maximum(limit, np.minimum(cap, factor * floor))
                within = projected <= bound
                if mass is not None:
                    dual = np.minimum(rounding_limits(w, pencil, spread=high - low),
                                      factor * _dual_norms(space, B, E, inverse))
                    dual = np.maximum(dual, extreme_limits(w, pencil, spread=high - low))
                    within &= _dual_norms(space, B, R, inverse) <= dual
                limit = np.where(within, bound, limit)
                small |= within
                ready = bool(small[:target].all())
                if waiting > 4:
                    lowest, waiting = np.inf, 0
            if not (ready or rough or step == maxiter or stalled or (step and step % 20 == 0)):
                break
        if tol is None:
            worst = float(excess[:target].max())
            lowest, waiting = (worst, 0) if worst <= 0.5 * lowest else (lowest, waiting + 1)
        if ready or step == maxiter or stalled:
            break
        active = np.flatnonzero(~small)
        # Rounding would keep rotating a converged vector into its neighbors,
        # and then the others hardly converge. Hold it fixed between two
        # refreshes, and start new directions when the set of searched ones changes.
        fixed = np.flatnonzero(small) if step % 20 else ()
        if len(active) != searched:
            D, AD, MD = directions = tuple(a[:, :0] for a in directions)
            searched = len(active)
        W = R[:, active]
        W = W * inverse if prec is None else prec(W)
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
        op.size = max(op.size, _growth(space, W, AW))
        AZ = np.hstack([AX, AD, AW])
        MZ = np.hstack([MX, MD, MW])
        w, vectors, directions, (first, final) = _ritz(space, Z, AZ, MZ, sizes(), width, largest,
                                            active, fixed)
        low, high = min(low, first), max(high, final)
        step += 1

    metric = _projected_form(space, X[:, :k], MX[:, :k], "M", sizes()[1])
    orthogonality = float(max(np.max(np.abs(metric - np.eye(k))),
                              np.max(np.abs(space.dot(Q, MX[:, :k])), initial=0.)))
    nconv = int(np.count_nonzero(small[:k] & (true[:k] <= limit[:k])))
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
