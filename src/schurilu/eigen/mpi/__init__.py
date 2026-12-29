# SPDX-License-Identifier: LGPL-2.1-only
"""Distributed eigensolvers. Install schurilu[distributed] with an MPI runtime."""

from __future__ import annotations

from inspect import signature
from typing import Any, Tuple, Union

from schurilu.eigen._interface import interval_request
from schurilu.eigen._result import EigResult
from schurilu.eigen.mpi._inputs import input_layout
from schurilu.eigen.mpi._near import near
from schurilu.eigen.mpi._eigs import RowGeneralEigResult, eigs
from schurilu.eigen.mpi._extreme import extreme
from schurilu.eigen.mpi._row_result import RowEigResult
from schurilu.eigen.mpi._schurcheb_comm import agree
from schurilu.eigen.mpi.evsl import evsl
from schurilu.eigen.mpi.schurcheb import SchurCheb, schurcheb
from schurilu.eigen.mpi.spectrum import (
    eigenvalue_count, slice_spectrum, spectral_density, spectrum_bounds,
)

__all__ = ["solve", "near", "extreme", "eigs", "RowGeneralEigResult", "evsl", "SchurCheb", "schurcheb", "RowEigResult",
           "spectrum_bounds", "spectral_density", "eigenvalue_count", "slice_spectrum"]


def solve(A: Any, interval: Tuple[float, float], *, M: Any = None,
          solver: str = "evsl", **options: Any) -> Union[EigResult, RowEigResult]:
    """Collectively solve an interval, retaining local vectors for row operators.

    Use the same interval, solver and options on every rank. The default
    communicator is MPI.COMM_WORLD. See mpi.evsl and mpi.schurcheb for the
    distribution of the input and the driver-specific options.
    """
    comm, _ = input_layout(A, getattr(options.get("layout"), "comm", options.get("comm")))
    error = None
    try:
        name, a, b = interval_request(interval, solver, options)
        driver = evsl if name == "evsl" else schurcheb
        signature(driver).bind(A, M, a, b, **options)
    except Exception as exc:
        error = exc
    agree(comm, error)
    if any(item != (name, a, b) for item in comm.allgather((name, a, b))):
        raise ValueError("interval and solver must agree on all ranks")
    return driver(A, M, a, b, **options)
