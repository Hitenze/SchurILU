"""
ARMS: algebraic recursive multilevel solver (Saad and Suchomel 2002;
nonsymmetric ddPQ version, Saad 2005). With nlev=1 it is a two-level ILU.

Each level permutes the current matrix with ddPQ so that a diagonally
dominant block B comes first, factors it with a partial ILUT that also
returns the Schur complement S ~ C - E B^{-1} F, and recurses on S. The
last Schur complement is factored with ILUT.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csr_matrix, spmatrix

from schurilu.preconditioners._base import ILUResult
from schurilu.preconditioners.ilut import ilut
from schurilu.reordering.ddpq import ddpq
from schurilu.utils import ensure_csr


def _triple(value, name):
    v = list(value) if isinstance(value, (list, tuple)) else [value] * 3
    if len(v) != 3:
        raise ValueError(f"{name} must be a number or a list of 3")
    return v


class _Level:
    __slots__ = ("p", "q", "nB", "lower", "upper", "E", "F")


class ARMSResult:
    """Multilevel factorization from :func:`arms`; apply with :meth:`solve`."""

    def __init__(self, levels: List[_Level], last, n: int, dtype) -> None:
        self.levels = levels
        self.last = last
        self.n = n
        self.dtype = dtype
        self.nlev = len(levels)

    @property
    def nnz(self) -> int:
        total = self.last.nnz
        for lv in self.levels:
            total += lv.lower.L.nnz + lv.upper.U.nnz + lv.nB + lv.E.nnz + lv.F.nnz
        return total

    def _solve(self, b, lev):
        if lev == self.nlev:
            return self.last.solve(b)
        lv = self.levels[lev]
        nB = lv.nB
        y = b[lv.p]
        y1 = lv.lower.solve(y[:nB])               # L_B^{-1} b_B
        y2 = y[nB:] - lv.E @ y1                   # b_C - E U^{-1} y1
        x2 = self._solve(y2, lev + 1)
        x1 = lv.upper.solve(y1 - lv.F @ x2)       # U_B^{-1} (y1 - L^{-1} F x2)
        x = np.empty_like(y)
        x[lv.q] = np.concatenate([x1, x2])
        return x

    def solve(self, b: npt.ArrayLike) -> npt.NDArray[Any]:
        b = np.asarray(b).reshape(-1)
        if b.shape[0] != self.n:
            raise ValueError(f"Input size {b.shape[0]} != matrix size {self.n}")
        return self._solve(b.astype(np.result_type(self.dtype, b.dtype), copy=False), 0)

    def __call__(self, b):
        return self.solve(b)

    def __repr__(self) -> str:
        sizes = [lv.nB for lv in self.levels] + [self.last.n]
        return f"ARMSResult(n={self.n}, nlev={self.nlev}, block sizes={sizes}, nnz={self.nnz})"


def arms(
    A: Union[spmatrix, npt.ArrayLike],
    nlev: int = 4,
    tol_ind: float = 0.2,
    droptol: Union[float, Sequence[float]] = 1e-2,
    lfil: Union[int, Sequence[int]] = 100,
    droptol_last: float = 1e-3,
    lfil_last: int = 100,
    min_block: int = 0,
    last: str = "superlu",
    drop_fill: bool = False,
) -> ARMSResult:
    """
    ARMS preconditioner with ddPQ orderings.

    Parameters
    ----------
    A : sparse matrix
        Square matrix.
    nlev : int
        Maximum number of reduction levels; ``nlev=1`` is a two-level ILU.
    tol_ind : float
        ddPQ tolerance for diagonal dominance (MATLAB armsC ``tolInd``).
    droptol, lfil : number or list of 3
        Partial ILUT parameters per level, for [B, E/F, S] as in :func:`ilut`.
    droptol_last, lfil_last : float, int
        ILUT parameters for the last Schur complement.
    min_block : int
        Stop reducing when ddPQ finds fewer than this many pivots.
    last : {"superlu", "ilut"}
        Factorization of the last Schur complement. "superlu" pivots
        (``spilu`` after nested dissection, droptol_last; ``droptol_last=0``
        gives a complete LU), as MATLAB armsC does with ``luinc``.
    drop_fill : bool
        Passed to :func:`ilut` (skip small fill during elimination).
    """
    A = ensure_csr(A, finite=True)
    n = A.shape[0]
    if A.shape[1] != n:
        raise ValueError("Matrix A must be square")
    if nlev < 0:
        raise ValueError("nlev must be >= 0")
    if last not in ("ilut", "superlu"):
        raise ValueError("last must be 'ilut' or 'superlu'")
    droptol = _triple(droptol, "droptol")
    lfil = _triple(lfil, "lfil")
    dtype = np.result_type(A.dtype, np.float64)
    S = A.astype(dtype, copy=False)
    levels: List[_Level] = []
    while len(levels) < nlev and S.shape[0] > 0:
        m = S.shape[0]
        p, q, nB = ddpq(S, tol=tol_ind)
        if nB >= m or nB == 0 or nB < min_block:
            break
        A1 = S[p][:, q].tocsr()
        r = ilut(A1, droptol=droptol, lfil=lfil, nB=nB, drop_fill=drop_fill)
        lv = _Level()
        lv.p, lv.q, lv.nB = p, q, nB
        LB = r.L[:nB, :nB].tocsr()
        UB = r.U[:nB, :nB].tocsr()
        empty = csr_matrix((nB, nB), dtype=dtype)
        lv.lower = ILUResult(LB, np.ones(nB, dtype=dtype), empty, n=nB, nB=nB)
        lv.upper = ILUResult(empty, np.asarray(r.D[:nB]), UB, n=nB, nB=nB)
        lv.E = r.E
        lv.F = r.F
        levels.append(lv)
        S = r.S.tocsr()
        S.sum_duplicates()
    factor = None
    if last == "superlu":
        from schurilu.preconditioners.superlu import superlu
        for dt in dict.fromkeys([droptol_last or None, None]):
            try:
                factor = superlu(S, droptol=dt)
                break
            except RuntimeError as e:
                err = e
        if factor is None:
            warnings.warn(f"SuperLU failed on the last level ({err}); using ILUT there",
                          RuntimeWarning, stacklevel=2)
        elif dt != (droptol_last or None):
            warnings.warn("incomplete SuperLU failed on the last level; using a complete LU there",
                          RuntimeWarning, stacklevel=2)
    if factor is None:
        factor = ilut(S, droptol=droptol_last, lfil=lfil_last, drop_fill=drop_fill)
    return ARMSResult(levels, factor, n, dtype)
