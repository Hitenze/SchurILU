"""Operator dispatch and stopping rules shared by the Krylov solvers."""

from math import frexp, isfinite
from typing import Any, Callable, NamedTuple, Union

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse
from scipy.sparse.linalg import LinearOperator

from schurilu import backend
from schurilu._operators import checked, native, vector
from schurilu._params import check_int

Preconditioner = Union[LinearOperator, Callable[[np.ndarray], np.ndarray], Any]


def operators(A, M, n, dtype):
    return checked(A, n, dtype, inverse=False), np.copy if M is None else checked(M, n, dtype)


def iteration_limit(value, name, minimum):
    try:
        return check_int(value, name, minimum)
    except TypeError as exc:
        raise ValueError(str(exc)) from None


def working_dtype(A, b, M):
    """Use the precision of all declared operators, including the inverse."""
    return np.result_type(b.dtype, getattr(A, "dtype", b.dtype),
                          getattr(M, "dtype", b.dtype), np.float32)


def scale_power2(v, exponent):
    if np.iscomplexobj(v):
        return np.ldexp(v.real, exponent) + 1j * np.ldexp(v.imag, exponent)
    return np.ldexp(v, exponent)


def vector_exponent(v):
    largest = np.max(np.abs(v.real), initial=0)
    if np.iscomplexobj(v):
        largest = max(largest, np.max(np.abs(v.imag), initial=0))
    return int(np.frexp(largest)[1])


def scaled_vector(v):
    exponent = vector_exponent(v)
    return scale_power2(v, -exponent), exponent


class Tolerance(NamedTuple):
    absolute: float
    relative: float
    exponent: int

    def __call__(self, exponent):
        """Stopping threshold in units of 2**exponent."""
        with np.errstate(over="ignore", under="ignore"):
            return max(np.ldexp(self.absolute, -exponent),
                       np.ldexp(self.relative, self.exponent - exponent))


def rhs(b):
    b = np.asarray(b)
    if not b.ndim:
        raise ValueError("expected a right-hand side vector")
    b = vector(b, len(b))
    if not np.isfinite(b).all():
        raise ValueError("b contains NaN or Inf")
    return b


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
        x0 = vector(x0, len(b), "x0")
        if not np.isfinite(x0).all():
            raise ValueError("x0 contains NaN or Inf")
        x = np.array(x0, dtype=np.result_type(x0.dtype, dtype))
    wide = np.result_type(x.dtype, np.float64)
    scaled_b, b_exp = scaled_vector(b.astype(wide, copy=False))
    tol_fraction, tol_exp = frexp(tol)
    relative = tol_fraction * norm(scaled_b)
    relative_exp = tol_exp + b_exp

    return x, Tolerance(absolute, relative, relative_exp)


def iterate(A, M, b, x, tolerance, maxiter, restart, callback):
    n, dtype = len(b), x.dtype
    matvec = native(A, n, dtype, inverse=False)
    wide = np.result_type(dtype, np.float64)
    verify = None
    if dtype != wide and (isinstance(A, np.ndarray) or issparse(A)):
        verify = native(A, n, wide, inverse=False)
    return backend._core.iterate(
        matvec, native(M, n, dtype), verify, np.ascontiguousarray(b, dtype=dtype),
        x, maxiter, restart, *tolerance, callback,
    )


def true_residual(A, b, x):
    wide = np.result_type(x.dtype, np.float64)
    v = x.astype(wide, copy=False) if isinstance(A, np.ndarray) or issparse(A) else x
    product = checked(A, len(b), wide, inverse=False)(v)
    r = b.astype(wide, copy=False) - product
    return scaled_vector(r)
