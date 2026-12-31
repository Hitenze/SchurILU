"""Kernel matrices applied block by block and their preconditioners, for CPU solvers."""

from ._afn import AFN, afn
from ._custom import CustomKernel
from ._fsai import KernelFSAI, fsai
from ._hierarchy._operator import h2, hss
from ._matrix import KernelOperator, matrix
from ._neighbors import NeighborPattern, neighbor_pattern
from ._nystrom import Nystrom, nystrom

__all__ = ["CustomKernel", "KernelOperator", "matrix", "h2", "hss",
           "Nystrom", "nystrom", "KernelFSAI", "fsai", "AFN", "afn",
           "NeighborPattern", "neighbor_pattern"]
