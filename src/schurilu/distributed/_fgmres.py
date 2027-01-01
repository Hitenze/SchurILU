"""Restarted flexible GMRES over distributed rows."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from schurilu import backend as _backend
from schurilu._operators import own_action
from schurilu.krylov import _shared
from schurilu.krylov._common import iteration_limit
from schurilu.krylov._vectors import blocks_and_tolerances, columns_only

from ._layout import _gathered, _nested
from ._operator import as_row_operator
from ._pcg import _inverse, _iteration_operator, _local_inputs, _supported, _vectors


def _prepare(v, kind, A, op, b, x0, M, tol, maxiter, restart, atol, callback, complex_work, method,
             block_size, deflation, backend):
    restart = iteration_limit(restart, "restart", 1)
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable")
    b, x0, preconditioner = _local_inputs(v, A, op, b, x0, M)
    columns_only("distributed FGMRES", 1 if b.ndim == 1 else b.shape[1], method,
                 block_size=block_size, deflation=deflation)
    kinds = [np.dtype(kind), *(v.dtype_of(x) for x in (op, x0) if getattr(x, "dtype", None) is not None)]
    complex_work = complex_work or any(k.kind == "c" for k in kinds)
    dtype = np.result_type(v.dtype_of(b), np.complex128 if complex_work else np.float32)
    if x0 is not None:
        dtype = np.result_type(dtype, v.dtype_of(x0))
    _supported(dtype, "FGMRES")
    resolved = _backend._resolve(backend, dtype)
    scalar, B, X, rt, at = blocks_and_tolerances(v, b, x0, tol, atol, dtype)
    solve, blocks = _inverse(v, M, dtype)
    # The factors and solvers of this package take blocks without saying so.
    blocks = blocks or hasattr(M, "solve") and own_action(M, blocks=True)
    ours = M is None or own_action(M)
    signature = (scalar, B.shape[1], dtype.str, maxiter, restart, rt.tolist(), at.tolist(),
                 x0 is None, preconditioner, callback is None, method, resolved, v.device is None)
    data = [B, X, rt, at, scalar, maxiter, restart, solve, blocks, callback, x0 is None]
    return (data, signature), (blocks, ours)


def _watched(v, solve):
    """solve, with a check of errors after each call if the first one communicates.

    Otherwise it could fail on one rank while the others wait in it. A function of the user
    does not tell.
    """
    communicates = None

    def watched(x):
        nonlocal communicates
        if communicates is False:
            return solve(x)
        before = _nested.checks
        y = v.checked("FGMRES preconditioner", solve, x)
        if communicates is None:
            communicates = bool(v.rows.max(_nested.checks > before + 1))
        return y

    return watched


def serial_operator(A):
    """The rows or products of an A on one process, for the serial solver."""
    op = as_row_operator(A)
    rows = getattr(op, "_local_rows", None)
    if rows is not None:
        return rows
    return SimpleNamespace(shape=op.shape, dtype=op.dtype, matvec=op.matvec, matmat=op.matmat,
                           accepts_blocks=True)


def fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback, *, complex_work, method, block_size,
           deflation, backend):
    op = as_row_operator(A)
    rows = op.layout
    v, kind = _vectors("FGMRES inputs", op, M)
    (data, signature), kinds = _gathered(
        rows.comm, "FGMRES inputs", _prepare, v, kind, A, op, b, x0, M, tol, maxiter, restart, atol,
        callback, complex_work, method, block_size, deflation, backend)
    rows.require_same(signature, "FGMRES options")
    blocks, ours = zip(*kinds)
    data[8] = all(blocks)    # every rank makes the same calls
    if not all(ours):
        data[7] = _watched(v, data[7])
    with _backend.use_backend(signature[-2]):
        info = _shared.fgmres(v, op, *data, scaled=_iteration_operator)
    X, scalar = data[1], data[4]
    return (X[:, 0], int(info[0])) if scalar else (X, info)
