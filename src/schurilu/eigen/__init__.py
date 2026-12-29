# SPDX-License-Identifier: LGPL-2.1-only
"""Eigenvalue solvers for symmetric, Hermitian and general operators."""

from schurilu.eigen._eigs import GeneralEigResult, eigs
from schurilu.eigen._extreme import ExtremeResult, extreme
from schurilu.eigen._result import EigResult
from schurilu.eigen.linalg import TRLanResult, trlan

__all__ = ["extreme", "ExtremeResult", "trlan", "TRLanResult",
           "eigs", "GeneralEigResult", "EigResult"]
