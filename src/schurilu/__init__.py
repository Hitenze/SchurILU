"""Sparse ILU preconditioners, Schur complements and Krylov solvers."""

from schurilu import backend
from schurilu.backend import get_backend, set_backend, use_backend
from schurilu.preconditioners import (
    ARMSResult,
    FSAI0Result,
    GeMSLR,
    ILUResult,
    TwoLevel,
    ILUTPResult,
    SuperLUResult,
    arms,
    arnoldi,
    fsai0,
    ilu0,
    iluc,
    iluk,
    ilut,
    ilutp,
    superlu,
)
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

__version__ = "0.2.0"

__all__ = [
    "backend",
    "get_backend",
    "set_backend",
    "use_backend",
    "ilu0",
    "iluk",
    "ilut",
    "ilutp",
    "ILUTPResult",
    "iluc",
    "ILUResult",
    "TwoLevel",
    "fsai0",
    "FSAI0Result",
    "superlu",
    "arms",
    "ARMSResult",
    "SuperLUResult",
    "fgmres",
    "fgmrez",
    "pcg",
    "planczos",
    "GeMSLR",
    "arnoldi",
    "multilevel_partition",
    "spectral_kway",
    "unweighted_laplacian",
    "connected_components",
    "rcm",
    "amd",
    "nested_dissection",
    "reorder",
    "permute",
    "ddpq",
]
