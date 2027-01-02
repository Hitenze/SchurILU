"""Sparse ILU preconditioners, Schur complements and Krylov solvers."""

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

from schurilu import backend
from schurilu.backend import get_backend, set_backend, use_backend
from schurilu.krylov import (
    LanczosResult,
    PCGSnapshots,
    fgmres,
    fgmrez,
    lanczos_tridiagonal,
    pcg,
    pcg_snapshots,
    planczos,
    solve,
)
from schurilu.mixed import mixed
from schurilu.preconditioners import (
    ARMSResult,
    FSAI0Result,
    GeMSLR,
    ILUResult,
    ILUTPResult,
    SuperLUResult,
    TwoLevel,
    arms,
    arnoldi,
    factor_nnz,
    fsai0,
    ilu0,
    iluc,
    iluk,
    ilut,
    ilutp,
    superlu,
)
from schurilu.reordering import (
    amd,
    connected_components,
    ddpq,
    multilevel_partition,
    nested_dissection,
    permute,
    rcm,
    reorder,
    spectral_kway,
    unweighted_laplacian,
)

__version__ = "0.3.0"

if TYPE_CHECKING:
    from schurilu import distributed as distributed
    from schurilu import eigen as eigen
    from schurilu import estimators as estimators
    from schurilu import gp as gp
    from schurilu import kernels as kernels


_SUBMODULES = ("distributed", "eigen", "estimators", "gp", "kernels")


def __getattr__(name: str) -> ModuleType:
    if name in _SUBMODULES:
        return import_module(f"schurilu.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(_SUBMODULES))


__all__ = [
    "distributed",
    "eigen",
    "estimators",
    "gp",
    "kernels",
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
    "factor_nnz",
    "fsai0",
    "FSAI0Result",
    "superlu",
    "arms",
    "ARMSResult",
    "SuperLUResult",
    "mixed",
    "fgmres",
    "fgmrez",
    "pcg",
    "planczos",
    "lanczos_tridiagonal",
    "LanczosResult",
    "pcg_snapshots",
    "PCGSnapshots",
    "solve",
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
