"""Solvers for tensors of one process, on any PyTorch device."""

from __future__ import annotations

import numpy as np

from schurilu import backend as _backend

from . import _shared
from ._common import iteration_limit
from ._vectors import (
    OneProcess, TensorOperator, TorchVectors, blocks_and_tolerances, columns_only, layout_of,
    require_serial, torch_module,
)


def _setup(A, b, M, backend):
    _backend._resolve(backend)    # the device does all work, but reject unknown names
    torch = torch_module(A, b)
    require_serial("but A is not a RowOperator", A=A, M=M)
    if layout_of(M) is not None:
        raise TypeError("M is distributed, but A is not")
    if isinstance(A, torch.Tensor) or getattr(A, "tensors", False):
        device = getattr(A, "device", None)
        if device is None:
            raise TypeError("a matrix with tensors = True needs an attribute device")
    elif isinstance(A, np.ndarray) or type(A).__module__.startswith(("scipy.", "schurilu.")):
        raise TypeError(f"b is on {b.device}, but A takes NumPy arrays")
    else:
        device = b.device
    v = TorchVectors(None, torch, device)
    b = v.rhs(b)
    v.rows = OneProcess(len(b))
    op = TensorOperator(v, A)
    solve, blocks = (None, False) if M is None else v.action(M, "preconditioner", True)
    shape = tuple(getattr(M, "shape", op.shape))
    if shape != op.shape:
        raise ValueError(f"preconditioner must have shape {op.shape}, got {shape}")
    return v, op, b, solve, blocks


def _dtype(v, value, default):
    return default if getattr(value, "dtype", None) is None else v.dtype_of(value)


def _result(X, info, scalar):
    return (X[:, 0], int(info[0])) if scalar else (X, info)


def pcg(A, b, x0, M, tol, maxiter, atol, callback, *, method, block_size,
        backend):
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    v, op, b, solve, blocks = _setup(A, b, M, backend)
    columns_only("PCG on torch tensors", 1 if b.ndim == 1 else b.shape[1], method,
                 block_size=block_size)
    kind = v.dtype_of(b)
    dtype = np.result_type(kind, _dtype(v, A, kind), _dtype(v, M, kind), np.float32)
    if x0 is not None:
        x0 = v.guess(x0, b)
        dtype = np.result_type(dtype, v.dtype_of(x0))
    scalar, B, X, rt, at = blocks_and_tolerances(v, b, x0, tol, atol, dtype)
    info = _shared.pcg(v, op, B, X, rt, at, scalar, maxiter, solve, blocks, callback, x0 is None,
                       scaled=TensorOperator.scaled)
    return _result(X, info, scalar)


def fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback, *, complex_work, method,
           block_size, deflation, backend):
    restart = iteration_limit(restart, "restart", 1)
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    v, op, b, solve, blocks = _setup(A, b, M, backend)
    columns_only("FGMRES on torch tensors", 1 if b.ndim == 1 else b.shape[1], method,
                 block_size=block_size, deflation=deflation)
    kind = v.dtype_of(b)
    if x0 is not None:
        x0 = v.guess(x0, b)
    # As in the serial solver, a complex b alone keeps its precision.
    complex_work = complex_work or any(_dtype(v, x, np.dtype("f")).kind == "c"
                                       for x in (A, M, x0))
    dtype = np.result_type(kind, np.complex128 if complex_work else np.float32)
    if x0 is not None:
        dtype = np.result_type(dtype, v.dtype_of(x0))
    scalar, B, X, rt, at = blocks_and_tolerances(v, b, x0, tol, atol, dtype)
    info = _shared.fgmres(v, op, B, X, rt, at, scalar, maxiter, restart, solve, blocks, callback,
                          x0 is None, scaled=TensorOperator.scaled)
    return _result(X, info, scalar)
