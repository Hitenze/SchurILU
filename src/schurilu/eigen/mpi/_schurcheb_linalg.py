# SPDX-License-Identifier: LGPL-2.1-only
"""Distributed Gram-Schmidt, orthonormalization and thick-restart Lanczos.

Vectors are distributed by rows over a communicator: each rank holds a
contiguous set of rows of every vector.  These routines follow the
sequential ones in :mod:`schurilu.eigen.linalg` step by step (same restart rule,
convergence test and dropping tolerance); only the inner products become
global sums.  Small dense problems (the projected Lanczos matrix, Gram
matrices) are solved on rank 0 and broadcast, so all ranks take the same
decisions.

References: K. Wu, H. Simon, Thick-restart Lanczos method for large symmetric
eigenvalue problems, SIMAX 22 (2000); J. W. Daniel, W. B. Gragg, L. Kaufman,
G. W. Stewart, Reorthogonalization and stable algorithms for updating the
Gram-Schmidt QR factorization, Math. Comp. 30 (1976).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.linalg import norm

from schurilu.eigen.linalg._trlanczos import TRLanResult, trlan

from schurilu.eigen.mpi._schurcheb_comm import (
    allgather_rows, root_eigh, sum_all)

ORTH_TOL = 1e-14
REORTH_TOL = 1.0 / np.sqrt(2.0)
# Blocked mode: a column that keeps less than this fraction of its (unit)
# length is orthogonalized against the whole basis once more (as serially).
_FULL_REORTH = 1e-2


def _sum_and_norm(comm, dots, x):
    """Sum a projection and compute a stable global norm in one ordinary reduction."""
    local = float(norm(x, check_finite=False))
    if comm.size == 1:
        return dots, local
    # Flag exceptional squares in the same packet as the coefficients.
    # Every rank then makes the same decision about the extra collective.
    square = local * local
    limits = np.finfo(float)
    safe = local == 0. or limits.tiny <= square <= .5 * limits.max / comm.size
    s = sum_all(comm, np.concatenate([dots, [square if safe else 0., float(not safe)]]))
    if s[-1]:
        length = np.hypot.reduce(comm.allgather(local))
    else:
        length = np.sqrt(s[-2])
    return s[:-2], float(length)


def dcgs2_column(comm, Q: np.ndarray, x: np.ndarray, reorth_tol: float = REORTH_TOL):
    """Distributed Gram-Schmidt of ``x`` against the columns of ``Q``.

    Returns ``(x, coefficients, norm_before, norm_after)`` (global norms).
    Same decisions as the sequential ``cgs2_column`` (another pass only when
    the norm dropped below ``reorth_tol`` times the previous one), but with fewer
    global sums: the next pass's coefficients are reduced together with the
    norm after the last pass, and the final norm comes from Pythagoras
    (``||x - Q h2||^2 = ||x||^2 - ||h2||^2``).
    """
    k = Q.shape[1]
    h, nrm0 = _sum_and_norm(comm, Q.T @ x, x)
    if k == 0:
        return x, np.zeros(0), nrm0, nrm0
    x -= Q @ h
    h2, nrm = _sum_and_norm(comm, Q.T @ x, x)
    before = nrm0
    for _ in range(4):
        if not nrm < reorth_tol * before:
            break
        x -= Q @ h2
        h = h + h2
        correction = float(norm(h2, check_finite=False))
        if correction < np.sqrt(1. - reorth_tol**2) * nrm:
            nrm *= float(np.sqrt(1. - (correction / nrm)**2))
            break
        before = nrm
        h2, nrm = _sum_and_norm(comm, Q.T @ x, x)
    return x, h, nrm0, nrm


def dorthonormalize(comm, X: np.ndarray, n_global: int, *, method: str = "mgs",
                    block: int = 1, drop_tol: float = ORTH_TOL) -> np.ndarray:
    """Orthonormal basis (local rows) of the range of the distributed block ``X``.

    Same rules as :func:`schurilu.eigen.linalg.orthonormalize`: columns are
    first scaled to unit length, then (``"mgs"``) orthogonalized one by one
    with two-pass Gram-Schmidt, dropping those whose remaining norm is at most
    ``drop_tol``; ``"cholqr"`` uses a rank-revealing eigen decomposition of the
    Gram matrix, twice.
    """
    X = np.array(X, dtype=np.float64, copy=True, order="F")
    nloc, ncol = X.shape
    norms = np.sqrt(sum_all(comm, np.einsum("ij,ij->j", X, X)))
    keep = norms > 0
    X = X[:, keep] / norms[keep]
    ncol = X.shape[1]
    if method == "cholqr":
        return _dcholqr(comm, X)
    if method != "mgs":
        raise ValueError("method must be 'mgs' or 'cholqr'")
    block = max(1, int(block))
    Q = np.empty((nloc, min(n_global, ncol)), dtype=np.float64, order="F")
    r = 0
    for j0 in range(0, ncol, block):
        Xb = X[:, j0:j0 + block]
        r0 = r
        if block > 1 and r:
            # Project the block on the finished basis twice (one global sum
            # each); the columns then only need the vectors added inside this
            # block, unless most of a column cancels.  Same rule as the serial
            # :func:`schurilu.eigen.linalg.orthonormalize`.
            for _ in range(2):
                Xb -= Q[:, :r] @ sum_all(comm, Q[:, :r].T @ Xb)
        for j in range(Xb.shape[1]):
            if r >= n_global:
                break
            x = Xb[:, j].copy()
            if block > 1:
                x, _, _, nrm = dcgs2_column(comm, Q[:, r0:r], x)
                if nrm < _FULL_REORTH:
                    x, _, _, nrm = dcgs2_column(comm, Q[:, :r], x)
            else:
                x, _, _, nrm = dcgs2_column(comm, Q[:, :r], x)
            if nrm <= drop_tol:
                continue
            Q[:, r] = x / nrm
            r += 1
    return Q[:, :r].copy()


def _dcholqr(comm, X: np.ndarray) -> np.ndarray:
    eps = np.finfo(np.float64).eps
    for _ in range(2):
        G = sum_all(comm, X.T @ X)
        G = 0.5 * (G + G.T)
        w, U = root_eigh(comm, lambda G=G: np.linalg.eigh(G))
        wmax = w[-1] if w.size else 0.0
        good = w > 100 * eps * wmax
        X = (X @ U[:, good]) / np.sqrt(w[good])
    return np.ascontiguousarray(X)


def _dense_operator(comm, matvec, nloc: int, n: int) -> np.ndarray:
    """The whole operator as a dense matrix on every rank (small problems only)."""
    cnt = comm.allgather(nloc)
    start = int(np.sum(cnt[:comm.rank]))
    S_loc = np.empty((nloc, n))
    e = np.zeros(nloc)
    for j in range(n):
        if start <= j < start + nloc:
            e[j - start] = 1.0
        S_loc[:, j] = matvec(e)
        if start <= j < start + nloc:
            e[j - start] = 0.0
    S = allgather_rows(comm, np.arange(start, start + nloc), S_loc, n)
    return 0.5 * S + 0.5 * S.T


class DistSpace:
    """Row-distributed vectors for :func:`schurilu.eigen.linalg.trlan`: global
    sums for the inner products, dense problems solved on rank 0 and
    broadcast, random vectors from ``rand()`` (consistent pieces on all ranks)."""

    def __init__(self, comm, nloc: int, rand: Callable[[], np.ndarray]) -> None:
        self.comm = comm
        self.nloc = nloc
        self._rand = rand

    def norm(self, v: np.ndarray) -> float:
        return _sum_and_norm(self.comm, (), v)[1]

    def orth(self, Q: np.ndarray, x: np.ndarray):
        return dcgs2_column(self.comm, Q, x)

    def eigh(self, T: np.ndarray):
        return root_eigh(self.comm, lambda T=T: np.linalg.eigh(T))

    def random(self) -> np.ndarray:
        return self._rand()

    def dense(self, matvec: Callable[[np.ndarray], np.ndarray], n: int) -> np.ndarray:
        return _dense_operator(self.comm, matvec, self.nloc, n)

    def local_rows(self, U: np.ndarray) -> np.ndarray:
        cnt = self.comm.allgather(self.nloc)
        start = int(np.sum(cnt[:self.comm.rank]))
        return U[start:start + self.nloc]


def dtrlan(comm, matvec: Callable[[np.ndarray], np.ndarray], nloc: int, n: int, nev: int, *,
           which: str = "SA", m: Optional[int] = None, maxiter: int = 100,
           tol: Optional[float] = None,
           tr_factor: float = 0.25, v0: Optional[np.ndarray] = None,
           rand: Optional[Callable[[], np.ndarray]] = None,
           nreturn: Optional[int] = None) -> TRLanResult:
    """Distributed thick-restart Lanczos: the sequential ``trlan`` in a :class:`DistSpace`.

    ``matvec`` maps the local part of a vector to the local part of the
    product (and communicates inside).  ``nloc`` is this rank's number of rows,
    ``n`` the global size; ranks hold consecutive row ranges in rank order.
    ``v0`` is the local part of the start vector; ``rand()`` returns the local
    part of a fresh random vector and must give consistent pieces on all ranks.
    The eigenvectors returned are this rank's rows.
    """
    if rand is None:
        raise ValueError("rand must be given")
    # Match the serial SchurCheb node solve, which collects interpolation
    # vectors and performs a separate global Rayleigh-Ritz step.
    return trlan(matvec, n, nev, which=which, m=m, maxiter=maxiter, tol=tol,
                 tr_factor=tr_factor, v0=v0, nreturn=nreturn,
                 space=DistSpace(comm, nloc, rand), check_multiplicity=False,
                 check_residuals=False)


def projected_pair(comm, Q, AQ, MQ, block):
    """Reduce row panels of the two Gram matrices into rank zero only.

    The other ranks allocate one panel independent of their local row count.
    Even a process without basis rows participates with an all-zero product.
    """
    from schurilu.eigen.mpi._schurcheb_comm import agree, mpi

    MPI = mpi()
    r = Q.shape[1]
    width = min(r, block)
    if MPI.Get_version()[0] < 4:
        width = min(width, np.iinfo(np.int32).max // r)
    G = H = None
    exc = None
    try:
        if width < 1:
            raise OverflowError("projected row does not fit in one MPI reduction")
        if comm.rank == 0:
            G, H = np.empty((r, r)), np.empty((r, r))
        panel = np.empty((width, r))
    except Exception as error:
        exc = error
    agree(comm, exc)

    for matrix, target in ((AQ, G), (MQ, H)):
        for i in range(0, r, width):
            rows = slice(i, min(i + width, r))
            send = panel[:rows.stop - i]
            np.matmul(Q[:, rows].T, matrix, out=send)
            recv = target[rows] if target is not None else None
            comm.Reduce(send, recv, op=MPI.SUM, root=0)
    return G, H, width


def symmetric_inplace(X, width):
    """Symmetrize a root matrix with at most one diagonal block of workspace."""
    for i in range(0, X.shape[0], width):
        block = slice(i, i + width)
        lower = X[block, :i]
        upper = X[:i, block].T
        lower += upper
        lower *= 0.5
        upper[:] = lower
        diag = X[block, block]
        diag[:] = (diag + diag.T) * 0.5
    return X
