# SPDX-License-Identifier: LGPL-2.1-only
"""The shifted Schur complement S(sigma) of a reordered pencil.

With ``P A P^T = [[B, F], [F^T, C]]`` and ``M`` split the same way,

    S(sigma) = (C - sigma MC) - (F - sigma MF)^T (B - sigma MB)^{-1} (F - sigma MF).

``B - sigma MB`` is block diagonal; each block gets its own sparse LU.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from schurilu import backend as _backend
from schurilu.eigen._kernels import csr_matvec
from schurilu.eigen._schurcheb._dd import DomainDecomposition
from schurilu.eigen._schurcheb._structure import ShiftStructure


class SplitLike(Protocol):
    """What :class:`ShiftedSchur` needs: the blocks of ``A`` and ``M`` and the
    decomposition (``SplitPencil``, or one process's part of it in the
    parallel solver)."""

    @property
    def B(self) -> Any: ...

    @property
    def F(self) -> Any: ...

    @property
    def C(self) -> Any: ...

    @property
    def MB(self) -> Any: ...

    @property
    def MF(self) -> Any: ...

    @property
    def MC(self) -> Any: ...

    @property
    def dd(self) -> Any: ...

    @property
    def structure(self) -> ShiftStructure: ...


class SplitPencil:
    """``A`` and ``M`` permuted and cut into the B, F, C blocks."""

    def __init__(self, A: sp.csr_matrix, M: Optional[sp.csr_matrix], dd: DomainDecomposition):
        p, ni = dd.perm, dd.n_interior
        self.dd = dd
        Ap = A[p][:, p].tocsr()
        self.B, self.F, self.C = Ap[:ni, :ni].tocsc(), Ap[:ni, ni:].tocsr(), Ap[ni:, ni:].tocsr()
        if M is None:
            n = A.shape[0]
            self.MB = sp.identity(ni, format="csc")
            self.MF = sp.csr_matrix((ni, n - ni))
            self.MC = sp.identity(n - ni, format="csr")
        else:
            Mp = M[p][:, p].tocsr()
            self.MB, self.MF, self.MC = Mp[:ni, :ni].tocsc(), Mp[:ni, ni:].tocsr(), Mp[ni:, ni:].tocsr()
        self.structure = ShiftStructure(self)

    def shifted(self, sigma: float, backend: Optional[str] = None) -> "ShiftedSchur":
        return ShiftedSchur(self, sigma, backend)


class ShiftedSchur:
    """Matrix-free ``S(sigma)`` and the extension ``z -> -(B - sigma MB)^{-1} (F - sigma MF) z``."""

    def __init__(self, split: SplitLike, sigma: float, backend: Optional[str] = None):
        self.sigma = float(sigma)
        self.backend = _backend._resolve(backend)
        self.Fs = split.structure.F.at(self.sigma)
        self.FsT = split.structure.Ft.at(self.sigma)
        self.Cs = split.structure.C.at(self.sigma)
        self.n = self.Cs.shape[0]
        # B - sigma*MB is block diagonal (one block per subdomain); one LU of
        # the whole matrix keeps the blocks separate (no fill between them) and
        # needs one solve call per product instead of one per subdomain.  The
        # minimum-degree ordering of the symmetric pattern cuts fill; partial
        # pivoting stays on because B - sigma*MB is indefinite.
        try:
            self.lu, self._order = split.structure.factor(split, self.sigma, splu)
        except RuntimeError as exc:
            raise RuntimeError(
                f"B - sigma*MB is singular at sigma = {self.sigma:g} (an interior block "
                "has an eigenvalue at the shift); try another number of nodes or "
                "subdomains") from exc
        self.matvecs = 0

    def solve_B(self, X: np.ndarray) -> np.ndarray:
        if self._order is None:
            return self.lu.solve(np.ascontiguousarray(X))
        Y = self.lu.solve(np.ascontiguousarray(X[self._order]))
        out = np.empty_like(Y)
        out[self._order] = Y
        return out

    def matvec(self, z: np.ndarray) -> np.ndarray:
        self.matvecs += 1
        be = self.backend
        y = self.solve_B(csr_matvec(self.Fs, z, be))
        return csr_matvec(self.Cs, z, be) - csr_matvec(self.FsT, y, be)

    def extend(self, Z: np.ndarray) -> np.ndarray:
        """Interior part ``-(B - sigma MB)^{-1} (F - sigma MF) Z`` of the eigenvectors."""
        return -self.solve_B(csr_matvec(self.Fs, Z, self.backend))
