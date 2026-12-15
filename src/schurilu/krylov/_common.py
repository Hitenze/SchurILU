"""Operator dispatch and stopping rules shared by the Krylov solvers."""

import operator
from math import frexp, isfinite
from typing import Any, Callable, NamedTuple, Union

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse
from scipy.sparse.linalg import LinearOperator

from schurilu import backend
from schurilu._operators import action, native, vector

Preconditioner = Union[LinearOperator, Callable[[np.ndarray], np.ndarray], Any]


def operators(A, M):
    matvec = action(A, inverse=False)
    if M is None:
        return matvec, np.copy
    return matvec, _checked(action(M))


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
    scaled_b, b_exp = _scaled_vector(b.astype(wide, copy=False))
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
    r = b.astype(wide, copy=False) - action(A, inverse=False)(v)
    return _scaled_vector(r)
