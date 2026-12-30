"""Matrices and preconditioners on an NVIDIA GPU. Needs PyTorch with CUDA support."""
from ._csr import GpuMatrix
from ._fsai import FSAI0
from ._ilu0 import ILU0

__all__ = ["FSAI0", "GpuMatrix", "ILU0"]
