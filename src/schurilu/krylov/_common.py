"""Operator dispatch and stopping rules shared by the Krylov solvers."""

import operator
from math import frexp, isfinite
from typing import Any, Callable, Union

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse
from scipy.sparse.linalg import LinearOperator

Preconditioner = Union[LinearOperator, Callable[[np.ndarray], np.ndarray], Any]


def _matvec(A):
    return getattr(A, "matvec", None) or getattr(A, "__matmul__", A)


def operators(A, M):
    matvec = _matvec(A)
    if M is None:
        return matvec, np.copy
    if hasattr(M, "solve"):
        return matvec, _checked(M.solve)
    if hasattr(M, "matvec"):
        return matvec, _checked(M.matvec)
    return matvec, _checked(M if callable(M) else getattr(M, "__matmul__", np.copy))


def _checked(psolve):
    def apply(v):
        z = psolve(v)
        if not np.isfinite(z).all():
            raise ValueError("preconditioner returned NaN or Inf (zero or tiny pivots?)")
        return z
    return apply


def iteration_limit(value, name, minimum):
    try:
        value = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer >= {minimum}") from None
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def scale_power2(v, exponent):
    if np.iscomplexobj(v):
        return np.ldexp(v.real, exponent) + 1j * np.ldexp(v.imag, exponent)
    return np.ldexp(v, exponent)


def _scaled_vector(v):
    largest = np.max(np.abs(v.real), initial=0)
    if np.iscomplexobj(v):
        largest = max(largest, np.max(np.abs(v.imag), initial=0))
    exponent = int(np.frexp(largest)[1])
    return scale_power2(v, -exponent), exponent


def initial_state(b, x0, dtype, tol, atol):
    tol = float(tol)
    absolute = 0. if atol is None else float(atol)
    if not isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")
    if not isfinite(absolute) or absolute < 0:
        raise ValueError("atol must be finite and nonnegative")

    if x0 is None:
        x = np.zeros_like(b, dtype=dtype)
    else:
        x0 = np.asarray(x0)
        x = np.array(x0, dtype=np.result_type(x0.dtype, dtype))
    wide = np.result_type(x.dtype, np.float64)
    scaled_b, b_exp = _scaled_vector(b.astype(wide, copy=False))
    tol_fraction, tol_exp = frexp(tol)
    relative = tol_fraction * norm(scaled_b)
    relative_exp = tol_exp + b_exp

    def tolerance(exponent):
        """Stopping threshold in units of 2**exponent."""
        with np.errstate(over="ignore", under="ignore"):
            return max(np.ldexp(absolute, -exponent),
                       np.ldexp(relative, relative_exp - exponent))

    return x, tolerance


def true_residual(A, b, x):
    wide = np.result_type(x.dtype, np.float64)
    v = x.astype(wide, copy=False) if isinstance(A, np.ndarray) or issparse(A) else x
    r = b.astype(wide, copy=False) - _matvec(A)(v)
    return _scaled_vector(r)
