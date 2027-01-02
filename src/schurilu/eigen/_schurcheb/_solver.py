# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb: Chebyshev interpolation of the eigenvectors of Schur complements.

T. Xu, A. P. Austin, V. Kalantzis, Y. Saad, A parallel algorithm for computing partial
spectral factorizations of matrix pencils via Chebyshev approximation, SIAM J. Sci.
Comput. 46 (2024), doi:10.1137/22M1501155.

1. Split the unknowns into the interiors of subdomains (block diagonal ``B``) and the
   interface.
2. At each Chebyshev node ``sigma`` in ``[a, b]`` compute the eigenvectors ``Z`` of the
   Schur complement ``S(sigma)`` for its smallest eigenvalues and extend them to the interior.
3. Orthonormalize all these vectors and do Rayleigh-Ritz with ``(A, M)``.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import scipy.linalg as la

from schurilu.krylov._vectors import layout_of, require_serial
from .._block_space import BlockSpace
from .._params import as_symmetric_csr, check_int, check_interval, check_positive, check_spd
from .._extreme import check_symmetric_rows, numpy_rows
from .._result import EigResult
from ..linalg import trlan
from ..linalg._rows import RowSpace
from ._dd import decompose
from ._interior import clear_of_poles, interior_modes
from ._schur import DistributedSplit, ShiftedSchur, SplitPencil

# A pole of S(sigma) just above b slows the interpolation as well.
MODE_MARGIN = 0.5


def chebyshev_nodes(a: float, b: float, nnode: int) -> np.ndarray:
    """Chebyshev-Lobatto points of ``[a, b]``, or its midpoint for a single node."""
    if nnode == 1:
        return np.array([.5 * (a + b)])
    return .5 * (a + b) + .5 * (b - a) * np.cos(np.arange(nnode) * np.pi / (nnode - 1))


def orthonormal_basis(space: BlockSpace, X: np.ndarray) -> np.ndarray:
    """Local rows of an orthonormal basis of the range of X, from one QR per process.

    X is overwritten.
    """
    norms = space.norms(X)
    X /= np.where(norms > 0., norms, 1.)

    def factor():
        if not len(X):    # an error in older versions of SciPy
            return X[:, :0], np.zeros((0, X.shape[1]))
        return la.qr(X, overwrite_a=True, mode="economic")

    Q, R = space.checked("QR", factor)
    parts = [R] if space.rows is None else space.rows.comm.gather(R)

    def combine():
        Q, R = np.linalg.qr(np.vstack(parts)) if len(parts) > 1 else (None, parts[0])
        try:
            U, s, _ = la.svd(R, full_matrices=False)
        except la.LinAlgError:    # the faster driver can fail for many equal singular values
            U, s, _ = la.svd(R, full_matrices=False, lapack_driver="gesvd")
        U = U[:, s > 1e-14 * s[0]]
        return np.split(U if Q is None else Q @ U, np.cumsum([len(R) for R in parts])[:-1])

    if space.rows is None:
        return Q @ combine()[0]
    factors = space.checked("basis", lambda: combine() if space.rows.rank == 0 else None)
    return Q @ space.rows.comm.scatter(factors)


def row_sum_norm(space: BlockSpace, X) -> float:
    return space.largest(space.checked(
        "norm", lambda: np.asarray(abs(X).sum(axis=1)).ravel()))


def _lowest_modes(space, split, top, width, count):
    """The ``count`` lowest interior modes of all processes as local rows, interiors first.

    The last result says whether all of them have converged.
    """
    poles, modes, complete = space.checked("interior modes", interior_modes, split.B, split.MB,
                                           top, width, count)
    before, values = 0, poles
    if space.rows is not None:
        parts = space.rows.comm.allgather(poles)
        before, values = sum(map(len, parts[:space.rows.rank])), np.concatenate(parts)
    pick = np.argsort(values, kind="stable")[:count]
    own = (pick >= before) & (pick < before + len(poles))
    X = np.zeros((space.nloc, len(pick)))
    X[:modes.shape[0], own] = modes[:, pick[own] - before].toarray()
    return values[pick], X, not space.largest(np.array([not complete], dtype=float))


def _shifted_schur(space, split, sigma, step):
    """S at sigma, or a few steps beside it if that is an eigenvalue of an interior block."""
    def factor():
        try:
            return ShiftedSchur(split, point, C)
        except RuntimeError as exc:
            return exc

    for j in (0, 1, -1, 2, -2, 3, -3):
        point = sigma + j * step
        C = split.interface(point)
        S = space.checked("interior factorization", factor)
        if not space.largest(np.array([not isinstance(S, ShiftedSchur)], dtype=float)):
            return point, S
    raise RuntimeError(f"an interior block has an eigenvalue at the node {sigma:g}, try "
                       "another number of nodes or subdomains")


def _distributed(A, M, ndom, partition, seed):
    """Check the rows of a distributed pencil and split those of each process on their own."""
    from schurilu.distributed import DistributedMatrix, matrix

    rows = numpy_rows(A)[1]

    def check():
        for X, name in ((A, "A"), (M, "M")):
            if X is None:
                continue
            if not isinstance(X, DistributedMatrix) or not rows.compatible(X.layout) or (
                    not rows.compatible(X.column_layout)):
                raise TypeError(f"{name} must be a distributed.matrix with the rows of A")
            if X.dtype.kind == "c":
                raise TypeError(f"{name} must be real")
            if X is M and np.any(X.diag.diagonal() <= 0.):
                raise ValueError("M must be symmetric positive definite")
        if not isinstance(partition, str):
            raise TypeError("the partition of a distributed matrix is a string")

    rows.checked("matrices", check)
    for X, name in ((A, "A"), (M, "M")):
        if X is not None:
            check_symmetric_rows(X, rows, name)

    def split():
        outside = np.diff(A.offdiag.indptr) > 0
        if M is not None:
            outside |= np.diff(M.offdiag.indptr) > 0
        parts = max(1, round(ndom / rows.size))
        return decompose(A.diag, None if M is None else M.diag, parts, partition, seed, outside)

    A, M = (X if X is None or X.dtype == float else
            matrix(rows.checked("matrices", X._local_rows.astype, float), layout=rows)
            for X in (A, M))
    return rows, DistributedSplit(A, M, rows.checked("partition", split))


def _warn(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def schurcheb(A: Any, M: Any = None, a: float = 0.0, b: float = 1.0, nev: int = 20, *,
              ndom: Optional[int] = None, nnode: int = 8, m: Optional[int] = None,
              node_vectors: Optional[int] = None, tol: float = 1e-5, node_tol: float = 1e-8,
              maxiter: int = 100, partition: Union[str, Tuple[Any, Any]] = "auto",
              eigvecs: bool = True, seed: int = 0) -> EigResult:
    """Eigenpairs of ``A x = lambda M x`` in ``[a, b]`` at the low end of the spectrum.

    Computes the ``nev`` smallest eigenvalues and returns those in ``[a, b]``, which should
    hold no more than ``nev``. ``A`` is a real symmetric matrix and ``M`` a symmetric
    positive definite one, by default the identity.

    The unknowns are split into ``ndom`` subdomains and their interface, by default one for
    500 unknowns, but 8 at least and 32 at most. At each of
    ``nnode`` Chebyshev nodes in ``[a, b]``, thick-restart Lanczos finds ``nev``
    eigenvectors of the Schur complement on the interface with a tolerance ``node_tol`` relative
    to the norm of ``max(|a|, |b|) M``. It takes ``m`` steps per cycle (default
    ``2 nev + 20``) and up to ``maxiter`` cycles. ``node_vectors`` (default ``2 nev``) Ritz
    vectors of each node enter the search space of the whole problem. More nodes,
    ``node_vectors`` or subdomains make the result more accurate.

    A pair counts as converged if ``||A x - lambda M x||`` is at most ``tol`` times
    ``max(|a|, |b|) ||M x||``, or times the largest row sum of ``|A|`` and ``||x||`` if
    that is smaller. ``partition`` is ``"auto"``, ``"kway"``, ``"spectral"`` or a
    pair ``(perm, dom_ptr)``, where rows ``perm[dom_ptr[j]:dom_ptr[j+1]]`` are the interior
    of subdomain j and the rows after the last one the interface.

    With distributed matrices, call it on all processes with the same options. Each process
    splits its own rows, and the eigenvectors hold the rows of each process.
    """
    rows = layout_of(A)
    if rows is None:
        require_serial("use a serial matrix", A=A, M=M)
        if any(callable(X) or hasattr(X, "matvec") for X in (A, M)):
            raise TypeError("A and M must be explicit matrices, eigen.extreme takes operators")
        other = "eigen.near with hermitian=True"
        A = as_symmetric_csr(A, option=other)
        if M is not None:
            M = as_symmetric_csr(M, "M", option=other)
            if M.shape != A.shape:
                raise ValueError("M must have the shape of A")
            check_spd(M)
    space = BlockSpace(A, rows)
    n = space.n

    def options():
        size = min(check_int(nev, "nev", 1), n)
        if isinstance(partition, str) and partition not in ("auto", "kway", "spectral"):
            raise ValueError('partition must be "auto", "kway", "spectral" or (perm, dom_ptr)')
        return (check_interval((a, b), "[a, b]"), size,
                min(32, max(8, n // 500)) if ndom is None else check_int(ndom, "ndom", 1),
                check_int(nnode, "nnode", 1), 2 * size + 20 if m is None else check_int(m, "m", 1),
                2 * size if node_vectors is None else max(
                    size + 1, check_int(node_vectors, "node_vectors", 1)),
                check_int(maxiter, "maxiter", 1), check_int(seed, "seed", 0),
                check_positive(node_tol, "node_tol"), check_positive(tol, "tol"))

    opts = space.checked("options", options)
    space.same(opts + (M is None,), "options")
    (a, b), nev, ndom, nnode, steps, count, maxiter, seed, node_tol, tol = opts
    split: SplitPencil
    if rows is None:
        split = SplitPencil(A, M, decompose(A, M, ndom, partition, seed))
    else:
        rows, split = _distributed(A, M, ndom, partition, seed)
    dd = split.dd
    ni = dd.n_interior
    interface = getattr(split, "rows", None)
    nc = n - ni if interface is None else interface.n
    size = row_sum_norm(space, A if rows is None else A._local_rows)
    mass = 1. if M is None else row_sum_norm(space, M if rows is None else M._local_rows)
    peak, width = max(abs(a), abs(b)), b - a
    limit = node_tol * min(peak * mass, size)
    top = b + MODE_MARGIN * width
    if not nc:    # a diagonal pencil with one unknown in each process
        top = 2 * space.largest(split.B.diagonal() / split.MB.diagonal())
    poles, modes, complete = _lowest_modes(space, split, top, width, count)
    blocks = [modes]
    shifts = clear_of_poles(chebyshev_nodes(a, b, nnode), poles, width)
    rng = np.random.default_rng(seed)
    vectors = None if interface is None else RowSpace(interface, seed)
    matvecs = 0
    unconverged: List[float] = []
    k = min(nev, nc)
    for i in range(nnode if nc else 0):
        shifts[i], S = _shifted_schur(space, split, shifts[i], 1e-3 * width / nnode)
        r = trlan(S.matvec, nc, k, m=min(max(steps, k + 1), nc), maxiter=maxiter,
                  tol=limit or None, rng=rng, nreturn=min(count, nc), check_multiplicity=False,
                  v0=rng.random(nc) if vectors is None else vectors.random(), space=vectors)
        blocks.append(space.checked("interior vectors", S.extend, r.eigenvectors))
        matvecs += r.matvecs
        if not r.converged:
            unconverged.append(float(shifts[i]))

    # Only one copy of the large blocks at a time.
    Q = np.empty((len(dd.perm), sum(X.shape[1] for X in blocks)), order="F")
    end = Q.shape[1]
    while blocks:
        X = blocks.pop()
        Q[dd.perm, end - X.shape[1]:end] = X
        end -= X.shape[1]
    Q = orthonormal_basis(space, Q)
    AQ = A @ Q
    MQ = Q if M is None else M @ Q
    G, H = space.dot(Q, AQ), space.dot(Q, MQ)
    rank = Q.shape[1]
    kept = min(nev, rank)
    w, Y = space.root("projected problem",
                      lambda: la.eigh(.5 * (G + G.T), .5 * (H + H.T)))
    # One pair more than returned shows whether nev cuts the interval short.
    gaps = np.diff(w, prepend=-np.inf, append=np.inf)
    gaps = np.minimum(gaps[:-1], gaps[1:])[:kept + 1]
    w, V = w[:kept + 1], Q @ Y[:, :kept + 1]
    MV = V if M is None else M @ V
    R = A @ V - MV * w
    residuals = space.norms(R)
    # Rounding errors, also those of an end computed elsewhere, can move an eigenvalue across it.
    rounding = 100 * np.finfo(float).eps * size
    # For very different units of the unknowns the first bound is far too large.
    slack = np.minimum(rounding * space.norms(V)**2, tol * peak)
    inside = (w >= a - slack) & (w <= b + slack)
    # How far the eigenvalue can be from w. An inaccurate pair can stand for one farther away.
    if M is not None:
        R /= np.sqrt((M if rows is None else M.diag).diagonal())[:, None]
    error = space.norms(R)
    sharp = (error <= np.minimum(tol * peak, gaps)) & (gaps > 0.) & (gaps < np.inf)
    error[sharp] *= error[sharp] / gaps[sharp]
    least = rounding / mass    # [a, b] can be shorter than the rounding errors
    unclear = bool(np.any((w > b + slack) & (w - np.maximum(error, least) <= b))
                   or np.any((w < a - slack) & (w + least >= a)))
    # Without a further value the interval can hold more eigenvalues than the search space.
    short = len(w) <= min(nev, n - 1) and w[-1] <= b
    truncated = bool(np.any(w[kept:] <= b + slack[kept:]))
    w, residuals, inside = w[:kept], residuals[:kept], inside[:kept]
    V, MV = V[:, :kept], MV[:, :kept]
    allowed = np.minimum(peak * space.norms(MV), size * space.norms(V))
    errors = np.divide(residuals, allowed, out=np.where(residuals > 0., np.inf, 0.),
                       where=allowed > 0.)[inside]
    nconv = int(np.count_nonzero(errors <= tol))
    parts = dd.ndom if rows is None else rows.sum(dd.ndom)
    # A warning can raise in one process, so nothing waits for the others from here on.
    if unconverged:
        _warn(f"the eigensolver of the Schur complement did not converge at {unconverged}, "
              "try a larger m or maxiter")
    if not complete:
        _warn(f"not all eigenvalues below {top:g} of the subdomains converged, so eigenvalues "
              "may be missing. Try more subdomains")
    if nconv < len(errors):
        _warn(f"{len(errors) - nconv} of {len(errors)} eigenpairs have a relative residual above "
              f"tol={tol:g} (largest {np.max(errors):.1e}), eigenvalues may be "
              "missing. Try more subdomains, nodes or node_vectors")
    if truncated:
        _warn(f"more than nev={nev} eigenvalues lie below b, so the result is not complete")
    if unclear:
        _warn("a pair outside [a, b] is too inaccurate to tell whether the interval holds its "
              "eigenvalue, try more subdomains, nodes or node_vectors, or move the end away")
    if short:
        _warn(f"the search space holds only {rank} vectors for nev={nev} eigenvalues, try more "
              "node_vectors or subdomains")
    info = dict(ritz_values=w, shifts=shifts, ndom=parts, n_interface=nc, basis_rank=rank,
                interior_modes=len(poles), matvecs=matvecs, unconverged_shifts=unconverged,
                relative_residuals=errors, nconv=nconv, truncated=truncated,
                converged=nconv == len(errors)
                and complete and not (unconverged or truncated or unclear or short))
    return EigResult(w[inside], V[:, inside] if eigvecs else None, residuals[inside], info)
