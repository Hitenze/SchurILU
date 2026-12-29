# SPDX-License-Identifier: LGPL-2.1-only
"""Input conventions shared by MPI symmetric eigensolvers."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from schurilu.distributed import RowLayout, RowOperator, _messages, as_row_operator
from schurilu.eigen._hermitian import check_products, hermitian_mode
from schurilu.eigen._params import check_operator_metadata, check_pencil
from schurilu.eigen.mpi._evsl_comm import root_call


def input_layout(A: Any, comm: Any) -> Tuple[Any, Optional[RowLayout]]:
    """Identify the communicator before branching on explicit vs local input."""
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise ImportError("schurilu.eigen.mpi needs mpi4py, pip install schurilu[distributed]") from exc

    layout = getattr(A, "layout", None)
    world = layout.comm if isinstance(layout, RowLayout) else (
        MPI.COMM_WORLD if comm is None else comm)
    if not isinstance(world, MPI.Comm):
        raise TypeError("comm must be an mpi4py communicator or None")
    if world == MPI.COMM_NULL or world.Is_inter():
        raise ValueError("comm must be a valid MPI intracommunicator")
    modes = world.allgather(layout is not None)
    if any(modes) and not all(modes):
        raise ValueError("all ranks must use the same explicit or row operator input mode")
    if layout is not None:
        if not all(world.allgather(isinstance(layout, RowLayout))):
            raise TypeError("a distributed operator must have a RowLayout")
        layout.require_same(comm is None or comm == world, "comm matches operator")
        if comm is not None and comm != world:
            raise ValueError("comm must match the operator layout")
    return world, layout


def collective_hermitian(comm, hermitian):
    flags = [hermitian_mode(f) for f in comm.allgather(hermitian)]
    if any(f != flags[0] for f in flags):
        raise ValueError("hermitian must agree on all ranks")
    return flags[0]


def row_pencil(A: Any, M: Any, layout: RowLayout, *,
               hermitian: bool = False) -> Tuple[RowOperator, Optional[RowOperator]]:
    """Accept exactly a single layout and double-precision products."""
    layout.require_same(M is not None, "mass matrix presence")
    def validate():
        for name, op in (("A", A), ("M", M)):
            if op is None:
                continue
            if not layout.compatible(getattr(op, "layout", None)):
                raise ValueError("A and M must match the requested row layout")
            if np.dtype(op.dtype) == np.dtype(np.complex128) and not hermitian:
                raise TypeError("complex row operators require hermitian=True")
            if np.dtype(op.dtype) not in (np.dtype(np.float64), np.dtype(np.complex128)):
                raise TypeError("row operators require float64 or complex128 products")
            check_operator_metadata(op, name)
    layout.checked("row pencil", validate)

    def adapt(op):
        base = as_row_operator(op)
        if not hermitian or base.dtype.kind == "c":
            return base

        def apply(x):
            return base @ x.real + 1j * (base @ x.imag)

        op = RowOperator(layout, apply, matmat=apply, dtype=np.complex128)
        op._local_rows = base._local_rows
        return op

    A, M = adapt(A), None if M is None else adapt(M)
    if hermitian:
        check_products(A, M, layout)
    return A, M


def explicit_rows(A: Any, M: Any, comm: Any, *,
                  hermitian: bool = False) -> Tuple[RowOperator, Optional[RowOperator], Any]:
    """Scatter the root's explicit pencil once. Retain it only for root solves."""
    pencil = root_call(comm, lambda: check_pencil(A, M, hermitian=hermitian))
    n, generalized = comm.bcast((pencil[0].shape[0], pencil[1] is not None)
                                if comm.rank == 0 else None, root=0)
    layout = RowLayout.from_global_size(n, comm)
    A, M = scatter_pencil(layout, pencil, generalized)
    return A, M, pencil


def scatter_pencil(layout: RowLayout, pencil: Any,
                   generalized: bool) -> Tuple[RowOperator, Optional[RowOperator]]:
    """Scatter an already validated sparse pencil from this layout's root."""
    comm = layout.comm

    def scatter(index):
        pieces = root_call(comm, lambda: [
            pencil[index][start:stop] for start, stop in zip(layout.offsets, layout.offsets[1:])])
        return RowOperator.from_local_matrix(layout, _messages.scatter(comm, pieces))

    return scatter(0), scatter(1) if generalized else None
