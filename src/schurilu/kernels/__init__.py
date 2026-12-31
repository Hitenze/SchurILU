"""Kernel matrices applied block by block, for CPU solvers."""

from ._custom import CustomKernel
from ._matrix import KernelOperator, matrix

__all__ = ["CustomKernel", "KernelOperator", "matrix"]
