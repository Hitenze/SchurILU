from math import frexp, isfinite
from typing import Callable, NamedTuple, Protocol, Union

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse, spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu import backend
from schurilu._operators import _ParallelPlan, checked, native, scale_power2, vector
from schurilu._params import check_int


class _Solver(Protocol):
    def solve(self, b: np.ndarray, /) -> np.ndarray: ...


Operator = Union[np.ndarray, spmatrix, LinearOperator, Callable[[np.ndarray], np.ndarray]]
Preconditioner = Union[Operator, _Solver]


def operators(A, M, n, dtype):
    return checked(A, n, dtype, inverse=False), np.copy if M is None else checked(M, n, dtype)


def iteration_limit(value, name, minimum):
    try:
        return check_int(value, name, minimum)
    except TypeError as exc:
        raise ValueError(str(exc)) from None


def working_dtype(A, b, M):
    return np.result_type(b.dtype, getattr(A, "dtype", b.dtype),
                          getattr(M, "dtype", b.dtype), np.float32)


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
        with np.errstate(over="ignore", under="ignore"):
            return max(np.ldexp(self.absolute, -exponent),
                       np.ldexp(self.relative, self.exponent - exponent))


def rhs(b) -> np.ndarray:
    b = np.asarray(b)
    if not b.ndim:
        raise ValueError("expected a right-hand side vector")
    b = vector(b, len(b))
    if not np.isfinite(b).all():
        raise ValueError("b contains NaN or Inf")
    return b


def lift_matrix(A, dtype, b_exp=0, *, tiny_rhs=False, x=None):
    if not (isinstance(A, np.ndarray) or issparse(A)):
        return A, 0
    matrix = A.tocsr() if issparse(A) and A.format in ("lil", "dok") else A
    values = matrix.data if issparse(matrix) else matrix
    limits = np.finfo(dtype)
    if not values.size or values.dtype.kind not in "fc":
        return A, 0
    first = values.flat[0]
    half = limits.minexp // 2
    if not tiny_rhs and max(abs(first.real), abs(first.imag)) >= np.ldexp(1., half):
        return A, 0

    a_exp = vector_exponent(values)
    if a_exp <= half:
        exponent = half
    elif tiny_rhs:
        exponent = -limits.nmant - 2
    else:
        return A, 0
    x_exp = max(0, vector_exponent(x)) if x is not None else 0
    headroom = int(matrix.shape[1]).bit_length() + 2
    exponent = max(exponent, b_exp + limits.minexp,
                   a_exp + x_exp + headroom - limits.maxexp)
    if exponent >= 0:
        return A, 0
    return _scaled_matrix(matrix, dtype, exponent), exponent


def _scaled_matrix(A, dtype, exponent):
    data = A.data if issparse(A) else A
    data = data.astype(np.result_type(data.dtype, dtype), copy=False)
    values = scale_power2(data, -exponent)
    if not issparse(A):
        return values
    scaled = A.copy()
    scaled.data = values
    return scaled


def iteration_matrix(A, dtype):
    if not (isinstance(A, np.ndarray) or issparse(A)) or A.ndim != 2:
        return A, 0
    matrix = A.tocsr() if issparse(A) and A.format in ("lil", "dok") else A
    values = matrix.data if issparse(matrix) else matrix
    if not values.size or values.dtype.kind not in "fc":
        return A, 0
    peak = max(abs(values.real.min()), abs(values.real.max()))
    if np.iscomplexobj(values):
        peak = max(peak, abs(values.imag.min()), abs(values.imag.max()))
    headroom = 2 * int(matrix.shape[0]).bit_length() + 2
    shift = int(np.frexp(peak)[1]) + headroom - np.finfo(dtype).maxexp
    if shift <= 0:
        return A, 0
    return _scaled_matrix(matrix, dtype, shift), shift


def add_scaled(x, step, exponent):
    with np.errstate(over="ignore", invalid="ignore"):
        delta = scale_power2(step, exponent)
        result = x + delta
    overflow = ~np.isfinite(delta) & np.isfinite(step)
    if np.any(overflow):
        result[overflow] = scale_power2(scale_power2(x[overflow], -exponent)
                                        + step[overflow], exponent)
    return result


def initial_state(A, b, x0, dtype, tol, atol, callback):
    runtime = None
    if isinstance(A, _ParallelPlan) and A._matrix is not None:
        runtime = A._executor
        A = A._matrix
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
    b_norm = norm(scaled_b)
    tiny_rhs = b_norm == 0 or b_exp <= np.finfo(x.dtype).minexp
    A, shift = lift_matrix(A, x.dtype, b_exp, tiny_rhs=tiny_rhs, x=x)
    report = callback
    if shift:
        b = scale_power2(b.astype(x.dtype, copy=False), -shift)
        with np.errstate(over="ignore"):
            absolute = np.ldexp(absolute, -shift)
        if callback is not None:
            def report(value):
                callback(np.ldexp(value, shift))
    tolerance = Tolerance(absolute, tol_fraction * b_norm, tol_exp + b_exp - shift)
    return A, b, x, tolerance, report, runtime


def iterate(A, M, b, x, tolerance: Tolerance, maxiter, restart, callback, runtime):
    n, dtype = len(b), x.dtype
    A_work, shift = iteration_matrix(A, dtype)
    precond = None if M is None else native(M, n, dtype)
    if isinstance(M, _ParallelPlan):
        runtime = M._executor
    matvec = native(A_work, n, dtype, inverse=False, compact=runtime is not None)
    wide = np.result_type(dtype, np.float64)
    verify = None
    if dtype != wide or shift:
        if matvec[0] == "callback":
            apply = checked(A, n, wide, inverse=False)
            verify = ("callback", lambda v: apply(v.astype(dtype)))
        else:
            verify = native(A, n, wide, inverse=False, compact=runtime is not None)
    return backend._core.iterate(
        matvec, precond, verify, np.ascontiguousarray(b, dtype=dtype),
        x, maxiter, restart, *tolerance, callback, shift, runtime,
    )


def true_residual(A, b, x):
    wide = np.result_type(x.dtype, np.float64)
    v = x.astype(wide, copy=False) if isinstance(A, np.ndarray) or issparse(A) else x
    product = checked(A, len(b), wide, inverse=False)(v)
    b = b.astype(wide, copy=False)
    with np.errstate(over="ignore"):
        r = b - product
    if not np.isfinite(r).all():
        scaled, exponent = scaled_vector(0.5 * b - 0.5 * product)
        return scaled, exponent + 1
    return scaled_vector(r)
