"""Matrix-free covariance operators for CPU solvers."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._afn import AFN, afn
from ._custom import CustomKernel
from ._fsai import KernelFSAI, fsai
from ._hierarchy._operator import h2, hss
from ._matrix import KernelOperator, matrix
from ._neighbors import NeighborPattern, neighbor_pattern
from ._nystrom import Nystrom, nystrom

if TYPE_CHECKING:
    from . import ptss as ptss


def __getattr__(name: str):
    if name == "ptss":
        return import_module("schurilu.kernels.ptss")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CustomKernel", "KernelOperator", "matrix", "h2", "hss",
    "NeighborPattern", "neighbor_pattern", "KernelFSAI", "fsai",
    "Nystrom", "nystrom", "AFN", "afn", "ptss",
]
