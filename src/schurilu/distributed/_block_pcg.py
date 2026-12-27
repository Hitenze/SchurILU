"""A-conjugate block directions for a row-distributed Hermitian system."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ._layout import _mpi


def _gram(rows, X, Y):
    """Global block product. The owning PCG loop agrees on active columns."""
    wide = np.result_type(X.dtype, Y.dtype, np.float64)
    G = X.astype(wide, copy=False).conj().T @ Y.astype(wide, copy=False)
    if rows.size > 1:
        mpi = _mpi()
        rows.comm.Allreduce(mpi.IN_PLACE, G, op=mpi.SUM)
    return G


def _basis(G, eps):
    """Find L with Lᴴ G L = I, dropping dependent block directions.

    Scale the small diagonal to one before rank revelation, so separately
    scaled right-hand sides have the same chance of entering the block.
    A definite negative direction is different from a zero singular value.
    In that case ask the driver to isolate breakdowns by column.
    """
    d = G.diagonal().real
    if not np.isfinite(G).all() or np.any(d <= 0.):
        return None
    s = 1. / np.sqrt(d)
    H = G * s * s[:, None]
    if np.max(np.abs(H - H.conj().T)) > 1024 * eps * np.max(np.abs(H)):
        return None
    try:
        w, U = np.linalg.eigh(.5*H + .5*H.conj().T)
    except np.linalg.LinAlgError:
        return None
    cutoff = 32 * eps * len(G) * w[-1]
    keep = w > cutoff
    if w[0] < -cutoff or not keep.any():
        return None
    return (s[:, None] * U[:, keep]) / np.sqrt(w[keep])


class BlockCG:
    """Retain only the previous normalized search block and its image.

    For a fixed positive definite preconditioner, conjugacy against the
    latest block implies conjugacy against earlier blocks in exact arithmetic.
    A common binary scale on A cancels from the search-space projection.
    """

    def __init__(self, rows, dtype):
        self.rows = rows
        self.eps = np.finfo(dtype).eps
        self.Q: Optional[np.ndarray] = None
        self.AQ: Optional[np.ndarray] = None

    def conjugate(self, Z):
        if self.Q is None:
            return Z
        P = Z
        for _ in range(2):
            P = P - self.Q @ _gram(self.rows, self.AQ, P)
        return P

    def projection(self, P, AP, R):
        """Return solution and residual increments, or None on breakdown."""
        G = _gram(self.rows, P, AP)
        # All ranks use exactly the same basis, including signs and rotations
        # in repeated eigenspaces. Only the small Gram matrix is factored.
        L = self.rows.checked("block PCG projection",
                              lambda: _basis(G, self.eps) if self.rows.rank == 0 else None)
        if self.rows.size > 1:
            L = self.rows.comm.bcast(L, root=0)
        if L is None:
            return None
        self.Q, self.AQ = P @ L, AP @ L
        C = _gram(self.rows, self.Q, R)
        return self.Q @ C, self.AQ @ C
