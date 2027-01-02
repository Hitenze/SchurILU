# SPDX-License-Identifier: LGPL-2.1-only
"""Eigenvalue solvers for symmetric, Hermitian and general operators."""

from schurilu.eigen._eigs import GeneralEigResult, eigs
from schurilu.eigen._evsl._solver import evsl
from schurilu.eigen._extreme import ExtremeResult, extreme
from schurilu.eigen._near import near
from schurilu.eigen._schurcheb._solver import schurcheb
from schurilu.eigen._result import EigResult, SliceResult
from schurilu.eigen.linalg import TRLanResult, trlan
from schurilu.eigen.spectrum import (SpectralDensity, eigenvalue_count, exact_density,
                                     slice_spectrum, spectral_density, spectrum_bounds)

__all__ = ["extreme", "ExtremeResult", "near", "trlan", "TRLanResult",
           "eigs", "GeneralEigResult", "EigResult",
           "evsl", "SliceResult", "schurcheb",
           "spectrum_bounds", "spectral_density", "SpectralDensity", "exact_density",
           "eigenvalue_count", "slice_spectrum"]
