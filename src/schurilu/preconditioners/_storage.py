"""Fill counts for comparing factorizations with different storage conventions."""

import numpy as np
from scipy.sparse import issparse
from scipy.sparse.linalg import SuperLU

from ._arms_superlu import ExportedLU
from ._base import ILUResult
from ._schur import TwoLevel
from .arms import ARMSResult
from .fsai import FSAI0Result
from .gemslr import GeMSLR
from .superlu import SuperLUResult


def factor_nnz(M) -> int:
    """Count numerical entries used to apply a factor, counting each pivot once.

    Include the reduced matrix for a partial ILU. A completed two-level
    preconditioner counts the supplied interface solver in its place.
    Exclude indices, permutations, scaling vectors and workspace.
    """
    if isinstance(M, ILUResult):
        return M.nnz + M.nB
    if isinstance(M, TwoLevel):
        f = M.factors
        return factor_nnz(f) - f.S.nnz + factor_nnz(M.schur_solver)
    if isinstance(M, GeMSLR):
        couplings = sum(lv["E"].nnz + lv["F"].nnz for lv in M.levels[:-1])
        return M.nnz + M.n + couplings
    if isinstance(M, ARMSResult):
        if M.variant == "itsol":
            return M.nnz
        return sum(lv.nnz for lv in M.levels) + factor_nnz(M.last)
    if isinstance(M, (SuperLUResult, ExportedLU)):
        return M.nnz - M.n
    if isinstance(M, SuperLU):
        return M.L.nnz + M.U.nnz - M.shape[0]
    if isinstance(M, FSAI0Result) or issparse(M):
        return M.nnz
    if isinstance(M, np.ndarray):
        return M.size
    raise TypeError("factor storage is unknown for this operator")
