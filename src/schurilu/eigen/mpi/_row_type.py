# SPDX-License-Identifier: LGPL-2.1-only
"""MPI datatype for whole rows of a float64 block."""

from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def row_type(width: int):
    """Datatype of ``width`` consecutive doubles.

    MPI-3 counts and displacements are 32-bit. In units of rows they stay
    small, while the number of values in a wide block can pass 2**31 on one
    rank only, which would leave the others waiting.
    """
    from mpi4py import MPI

    if width == 1:
        yield MPI.DOUBLE
        return
    kind = MPI.DOUBLE.Create_contiguous(width).Commit()
    try:
        yield kind
    finally:
        kind.Free()
