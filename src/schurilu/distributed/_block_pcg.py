"""Block CG recurrence for a row-distributed Hermitian system."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from schurilu.krylov._block_pcg import _basis, _Breakdown


class _Reductions:
    """Inner products of local rows, and small factorizations shared by all ranks."""

    def __init__(self, v):
        self.v = v
        self.rows = v.rows

    def product(self, X, Y):
        wide = np.result_type(X.dtype, Y.dtype, np.float64)
        shape = X.shape[1], Y.shape[1]

        def local():
            G = X.astype(wide, copy=False).conj().T @ Y.astype(wide, copy=False)
            return np.ascontiguousarray(G).ravel().view(np.float64)

        size = shape[0] * shape[1] * (2 if wide.kind == "c" else 1)
        return self.v.sums("block inner products", size, local).view(wide).reshape(shape)

    def norms(self, V):
        return np.sqrt(self.v.sums("norms", V.shape[1], self.v.squares, V))

    def once(self, factor, *args):
        """Factor on rank zero, so that all ranks use the same numbers and rank decisions."""
        out = self.v.checked("block PCG projection",
                             lambda: factor(*args) if self.rows.rank == 0 else None)
        return self.rows.comm.bcast(out, root=0) if self.rows.size > 1 else out


def _inverse(G):
    """Inverse of a positive definite matrix, or None for any other one."""
    d = G.diagonal().real
    if not np.isfinite(G).all() or not (d > 0.).all():
        return None
    size = 1. / np.sqrt(d)
    H = G * size * size[:, None]
    # The rounding of A S leaves a skew part of about eps * cond.
    if np.max(np.abs(H - H.conj().T)) > 1.:
        return None
    try:
        factor = cho_factor(.5*H + .5*H.conj().T, check_finite=False)
    except np.linalg.LinAlgError:
        return None
    return size[:, None] * cho_solve(factor, np.diag(size).astype(G.dtype))


class BlockCG:
    """Dubrulle's block CG (DR-BCG), the recurrence of the serial solver.

    R = Q sigma with orthonormal Q in the inner product of M^-1 replaces the
    residual block. Its columns become dependent as some of them converge, or
    in an ill-conditioned system, while Q and the directions S stay independent.
    A column leaves the block with its column of sigma. Raise _Breakdown if A
    or M is not positive definite on the block.
    """

    def __init__(self, v, psolve, R):
        self.v = v
        self.spare = R    # stands in for a result that a rank failed to compute
        self.sums = _Reductions(v)
        self.psolve = psolve
        self.Q, self.Z, self.sigma = self._basis(R, np.zeros(R.shape[1]))
        self.S = self.Z
        G = self.sums.product(self.Q, self.Z)
        eps = np.finfo(R.dtype).eps
        # The Hermitian part of G is the identity. As in flexible CG, project
        # explicitly if M is not quite Hermitian.
        skew = np.abs(G - G.conj().T).max()
        if skew > 1.:
            raise _Breakdown
        self.flexible = skew > 1000 * eps * np.abs(G).max()

    def _basis(self, T, scale):
        s = self.sums
        return _basis(T, scale, self.psolve, norms=s.norms, product=s.product, once=s.once,
                      attempt=self.v.attempt)

    def lengths(self):
        """Norms of the residuals in the inner product of M^-1."""
        return np.linalg.norm(self.sigma, axis=0)

    def step(self, product):
        """Return the updates of the solutions, the exponent of A in them and the residuals."""
        S, Q = self.S, self.Q
        self.W, shift = product(S)
        self.xi = self.sums.once(_inverse, self.sums.product(S, self.W))
        if self.xi is None:
            raise _Breakdown
        size = self.xi @ self.sums.product(S, Q) if self.flexible else self.xi
        attempt, spare = self.v.attempt, self.spare[:, :self.sigma.shape[1]]
        self.T = attempt(lambda: (Q - self.W @ size).astype(Q.dtype), default=Q)
        return (attempt(lambda: S @ (size @ self.sigma), default=spare), shift,
                attempt(lambda: (self.T @ self.sigma).astype(Q.dtype), default=spare))

    def follow(self, columns):
        """Prepare the next step for some columns. Return whether a residual is left."""
        Q, Z, zeta = self._basis(self.T, self.sums.norms(self.Q))
        if not Q.shape[1]:
            return False
        turn = -self.xi @ self.sums.product(self.W, Z) if self.flexible else zeta.conj().T
        S = self.S
        self.S = self.v.attempt(lambda: Z + (S @ turn).astype(Q.dtype), default=Z)
        self.Q, self.Z, self.sigma = Q, Z, zeta @ self.sigma[:, columns]
        return True
