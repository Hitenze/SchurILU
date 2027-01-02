# SPDX-License-Identifier: LGPL-2.1-only
"""The shifted Schur complement S(sigma) of a reordered pencil.

With ``P A P^T = [[B, F], [F^T, C]]`` and ``M`` split the same way,

    S(sigma) = (C - sigma MC) - (F - sigma MF)^T (B - sigma MB)^{-1} (F - sigma MF).

``B - sigma MB`` is block diagonal with one block per subdomain. A sparse LU of the
whole matrix has no fill between the blocks.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from ._dd import DomainDecomposition


class SplitPencil:
    """``A`` and ``M`` permuted and cut into the B, F, C blocks.

    Of a distributed pencil it holds the rows of this process. The interiors are not coupled to
    other processes, so only C, a distributed matrix, has entries of other interfaces.
    """

    def __init__(self, A: sp.csr_matrix, M: Optional[sp.csr_matrix], dd: DomainDecomposition):
        self.dd = dd
        if M is None:
            M = sp.identity(A.shape[0], format="csr")
        self.B, self.F, self.C = self._blocks(A)
        self.MB, self.MF, self.MC = self._blocks(M)

    def _blocks(self, X):
        ni = self.dd.n_interior
        X = X[self.dd.perm][:, self.dd.perm].tocsr()
        return X[:ni, :ni], X[:ni, ni:], X[ni:, ni:]

    def interface(self, sigma: float):
        return (self.C - sigma * self.MC).tocsr()


class DistributedSplit(SplitPencil):
    """The same for the rows of one process of distributed matrices."""

    def __init__(self, A, M, dd: DomainDecomposition):
        from schurilu.distributed import RowLayout

        checked = A.layout.checked
        checked("blocks", super().__init__, A.diag, None if M is None else M.diag, dd)
        rows = dd.perm[dd.n_interior:]
        self.rows = RowLayout.from_local_size(len(rows), A.layout.comm)
        number = np.full(A.layout.nloc, -1.)
        number[rows] = self.rows.start + np.arange(len(rows))
        self.C = self._coupled(A, self.C, rows, number)
        self.MC = (checked("interface", self._own, self.MC) if M is None else
                   self._coupled(M, self.MC, rows, number))

    def _own(self, C):
        C = C.tocoo()
        return sp.csr_matrix((C.data, (C.row, C.col + self.rows.start)),
                             shape=(self.rows.nloc, self.rows.n))

    def _coupled(self, A, C, rows, number):
        """Interface rows with the global numbers of the interface unknowns as columns."""
        ghosts = A.exchange(number).astype(np.int64)

        def assemble():
            other = A.offdiag[rows].tocoo()
            # An entry without its transpose is zero up to rounding, and the other unknown can
            # be interior.
            kept = ghosts[other.col] >= 0
            return self._own(C) + sp.csr_matrix(
                (other.data[kept], (other.row[kept], ghosts[other.col[kept]])),
                shape=(self.rows.nloc, self.rows.n))

        return self.rows.checked("interface", assemble)

    def interface(self, sigma: float):
        from schurilu.distributed import matrix

        return matrix(super().interface(sigma), layout=self.rows)


class ShiftedSchur:
    """Products with ``S(sigma)`` and the extension of interface vectors to the interior.

    ``C`` is ``split.interface(sigma)``.
    """

    def __init__(self, split: SplitPencil, sigma: float, C: Any):
        self.F = (split.F - sigma * split.MF).tocsr()
        self.Ft = self.F.T.tocsr()
        self.C = C
        self.lu = None
        if not self.F.shape[0]:
            return
        # B - sigma MB is indefinite, so the symmetric ordering keeps partial pivoting.
        try:
            self.lu = splu((split.B - sigma * split.MB).tocsc(), permc_spec="MMD_AT_PLUS_A")
        except RuntimeError as exc:
            raise RuntimeError(f"an interior block has an eigenvalue at the node {sigma:g}, try "
                               "another number of nodes or subdomains") from exc

    def matvec(self, z: np.ndarray) -> np.ndarray:
        y = self.C @ z
        return y if self.lu is None else y - self.Ft @ self.lu.solve(self.F @ z)

    def extend(self, Z: np.ndarray) -> np.ndarray:
        """The vectors ``[-(B - sigma MB)^{-1} (F - sigma MF) Z; Z]``."""
        return Z if self.lu is None else np.vstack([-self.lu.solve(self.F @ Z), Z])
