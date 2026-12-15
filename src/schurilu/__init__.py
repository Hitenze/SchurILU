"""
SchurILU - Incomplete LU factorization with Schur complement support

A Python package for ILU preconditioners and Krylov solvers.
"""

from schurilu import backend
from schurilu.backend import get_backend, set_backend, use_backend
from schurilu.preconditioners import ilu0, iluk, ilut, ilutp, ILUTPResult, iluc, ILUResult, GeMSLR, arnoldi, fsai0, FSAI0Result, superlu, SuperLUResult, arms, ARMSResult
from schurilu.krylov import fgmres, fgmrez, pcg, planczos
from schurilu.reordering import (
    multilevel_partition,
    spectral_kway,
    unweighted_laplacian,
    connected_components,
    rcm,
    amd,
    nested_dissection,
    reorder,
    permute,
    ddpq,
)

__version__ = "0.1.3"

__all__ = [
    # Backend selection
    "backend",
    "get_backend",
    "set_backend",
    "use_backend",
    # Preconditioners
    "ilu0",
    "iluk",
    "ilut",
    "ilutp",
    "ILUTPResult",
    "iluc",
    "ILUResult",
    "fsai0",
    "FSAI0Result",
    "superlu",
    "arms",
    "ARMSResult",
    "SuperLUResult",
    # Krylov solvers
    "fgmres",
    "fgmrez",
    "pcg",
    "planczos",
    # GeMSLR preconditioner
    "GeMSLR",
    "arnoldi",
    # Reordering / partitioning
    "multilevel_partition",
    "spectral_kway",
    "unweighted_laplacian",
    "connected_components",
    # Fill-reducing orderings
    "rcm",
    "amd",
    "nested_dissection",
    "reorder",
    "permute",
    # Nonsymmetric ordering for diagonal dominance
    "ddpq",
]
