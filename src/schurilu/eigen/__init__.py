# SPDX-License-Identifier: LGPL-2.1-only
"""Sparse eigenproblems and spectral density estimates."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Any, Tuple

from schurilu import backend, get_backend, set_backend, use_backend
from schurilu.eigen import evsl_tools, spectrum, utils
from schurilu.eigen._evsl import evsl
from schurilu.eigen._eigs import GeneralEigResult, eigs
from schurilu.eigen._extreme import ExtremeResult, extreme
from schurilu.eigen._interface import solve_interval as _solve_interval
from schurilu.eigen._near import near
from schurilu.eigen._result import DDQualityWarning, EigResult, NoConvergence, SliceResult
from schurilu.eigen._schurcheb import SchurCheb, schurcheb
from schurilu.eigen.linalg import TRLanResult, trlan
from schurilu.eigen.spectrum import (eigenvalue_count, exact_density, slice_spectrum,
                                    spectral_density, spectrum_bounds)

if TYPE_CHECKING:
    from schurilu.eigen import mpi as mpi

__all__ = [
    "solve", "near", "evsl", "schurcheb", "SchurCheb", "trlan", "TRLanResult",
    "extreme", "ExtremeResult",
    "eigs", "GeneralEigResult",
    "EigResult", "SliceResult", "NoConvergence", "DDQualityWarning",
    "spectrum", "spectrum_bounds", "spectral_density", "exact_density",
    "eigenvalue_count", "slice_spectrum", "evsl_tools", "utils", "mpi",
    "backend", "get_backend", "set_backend", "use_backend",
]


def __getattr__(name: str) -> ModuleType:
    if name == "mpi":
        return import_module("schurilu.eigen.mpi")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def solve(A: Any, interval: Tuple[float, float], *, M: Any = None,
          solver: str = "evsl", **options: Any) -> EigResult:
    """Find eigenpairs of A v = λ M v in the closed interval [a, b].

    M is an SPD mass matrix, with identity as the default. Pass driver
    options directly, e.g. solve(A, (0., 0.5), method="PLanR", nslices=2).
    For the low end of an explicit pencil, solver="schurcheb" selects from
    the neig lowest projected values. See evsl and schurcheb for details.
    """
    return _solve_interval(A, interval, M, solver, options, evsl, schurcheb)
