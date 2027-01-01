from math import frexp, isfinite
from typing import Callable, NamedTuple, Protocol, Tuple, Union

import numpy as np
from scipy.linalg import norm
from scipy.sparse import issparse, spmatrix
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend
from schurilu._operators import (
    _ParallelPlan, checked, native, own_action, python_action, scale_power2, takes_blocks, unwrap_product, vector,
    vectors,
)
from schurilu._params import check_int
from schurilu.mixed import is_mixed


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


def block_rhs(b) -> np.ndarray:
    """Like rhs, but let (n, k) blocks through."""
    b = np.asarray(b)
    if b.ndim != 2 or b.shape[1] == 1:
        return rhs(b)
    b = vectors(b, len(b))
    if not np.isfinite(b).all():
        raise ValueError("b contains NaN or Inf")
    return b


def use_block(b, x0, dtype, method, block_size, **options) -> bool:
    """Whether to solve for the columns of b in one Krylov space.

    "auto" does so for every block of two or more columns. The input does not show how hard
    a problem is. In timings of about 500 matrix and preconditioner pairs where both converge,
    sharing the space took up to 2.4 times as long on easy problems, separate recurrences up
    to 5.3 times as long on hard ones. Some problems converged only with a shared space.
    """
    if method not in ("auto", "pseudo", "block"):
        raise ValueError(f'method must be "auto", "pseudo" or "block", got {method!r}')
    if block_size is not None:
        iteration_limit(block_size, "block_size", 1)
    if method == "pseudo":
        for name, value in {"block_size": block_size, **options}.items():
            if value is not None:
                raise ValueError(f'{name} is not an option of method="pseudo"')
        return False
    if x0 is not None:
        dtype = np.result_type(dtype, np.asarray(x0).dtype)
    supported = dtype.char not in "gG"
    if method == "block" and not supported:
        raise TypeError(f'method="block" does not support dtype {dtype}')
    return supported and b.ndim == 2 and b.shape[1] >= 2


def block_guess(x0, b) -> np.ndarray:
    """x0 as an array of the shape of b, which has passed block_rhs."""
    if b.ndim == 1:
        x0 = vector(x0, len(b), "x0")
    else:
        x0 = np.asarray(x0)
        if x0.shape != b.shape:
            raise ValueError(f"x0 must have shape {b.shape}, got {x0.shape}")
        x0 = vectors(x0, len(b), "x0")
    if not np.isfinite(x0).all():
        raise ValueError("x0 contains NaN or Inf")
    return x0


def tolerances(value, k, name) -> np.ndarray:
    """One tolerance per column from a number or a sequence of k numbers."""
    try:
        value = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        value = np.empty(0)
    if value.shape not in ((), (k,)):
        raise ValueError(f"{name} must be a number or a sequence of {k} numbers")
    if not np.isfinite(value).all() or (value < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    return np.broadcast_to(value, (k,))


def _csr_values(A):
    matrix = A.tocsr() if issparse(A) and A.format in ("lil", "dok") else A
    return matrix, matrix.data if issparse(matrix) else matrix


def lift_exponent(A, dtype, b_exp=0, *, tiny_rhs=False, x=None):
    if not (isinstance(A, np.ndarray) or issparse(A)):
        return 0
    matrix, values = _csr_values(A)
    limits = np.finfo(dtype)
    if not values.size or values.dtype.kind not in "fc":
        return 0
    first = values.flat[0]
    half = limits.minexp // 2
    if not tiny_rhs and max(abs(first.real), abs(first.imag)) >= np.ldexp(1., half):
        return 0

    a_exp = vector_exponent(values)
    if a_exp <= half:
        exponent = half
    elif tiny_rhs:
        exponent = -limits.nmant - 2
    else:
        return 0
    x_exp = max(0, vector_exponent(x)) if x is not None else 0
    headroom = int(matrix.shape[1]).bit_length() + 2
    bound = a_exp + x_exp
    room = limits.maxexp - headroom
    if x_exp and a_exp < room and bound > room + exponent:
        # The largest entry of x can multiply a tiny column of A. The crude
        # bound would then prevent lifting a subnormal coefficient, and the
        # reciprocal of the curvature in CG could overflow.
        if issparse(matrix) and not getattr(matrix, "has_canonical_format", False):
            matrix = matrix.copy()  # abs may sum duplicates in place
        with np.errstate(over="ignore", invalid="ignore"):
            product = abs(matrix) @ abs(x)
        if np.isfinite(product).all():
            bound = max(a_exp, vector_exponent(product))
    exponent = max(exponent, b_exp + limits.minexp, bound - room)
    return min(exponent, 0)


def lift_matrix(A, dtype, exponent=None):
    if exponent is None:
        exponent = lift_exponent(A, dtype)
    return (_scaled_matrix(_csr_values(A)[0], dtype, exponent) if exponent else A), exponent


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
    matrix, values = _csr_values(A)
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


class State(NamedTuple):
    """One right-hand side, start and tolerance, scaled for A * 2**-lift."""
    b: np.ndarray
    x: np.ndarray
    tolerance: Tolerance
    lift: int


def _number(value) -> float:
    """float(value), or the entry of a sequence of one number."""
    if isinstance(value, (list, tuple, np.ndarray)) and np.shape(value) == (1,):
        value = value[0]
    return float(value)


def check_tolerances(tol, atol) -> Tuple[float, float]:
    tol = _number(tol)
    absolute = 0. if atol is None else _number(atol)
    if not isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")
    if not isfinite(absolute) or absolute < 0:
        raise ValueError("atol must be finite and nonnegative")
    return tol, absolute


def initial_state(A, b, x0, dtype, tol, atol) -> State:
    tol, absolute = check_tolerances(tol, atol)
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
    lift = lift_exponent(A, x.dtype, b_exp, tiny_rhs=tiny_rhs, x=x)
    if lift:
        b = scale_power2(b.astype(x.dtype, copy=False), -lift)
        with np.errstate(over="ignore"):
            absolute = np.ldexp(absolute, -lift)
    return State(b, x, Tolerance(absolute, tol_fraction * b_norm, tol_exp + b_exp - lift), lift)


def parallel_inputs(A, M):
    """Unwrap a schurilu.parallel matrix plan; return (A, executor or None).

    The executor of a parallel plan, given as A or as M, runs the products with A and the
    vector operations of the compiled solvers.
    """
    if A is None:  # only M=None stands for the identity
        raise TypeError("expected a matrix, callable, or object with solve or matvec")
    A, runtime = unwrap_product(A)
    if isinstance(M, _ParallelPlan):
        runtime = M._executor
    return A, runtime


def native_matrix(A, n, dtype, compact=False):
    """Descriptors of A for the iterations and for the residuals, and the scaling of the first."""
    A_work, shift = iteration_matrix(A, dtype)
    matvec = native(A_work, n, dtype, inverse=False, compact=compact)
    wide = np.result_type(dtype, np.float64)
    verify = None
    if dtype != wide or shift:
        if matvec[0] == "callback":
            apply = checked(A, n, wide, inverse=False, owned=True)
            verify = python_action(precise(A, apply, dtype), takes_blocks(A, inverse=False))
        else:
            verify = native(A, n, wide, inverse=False, compact=compact)
    return matvec, verify, shift


def on_apple_gpu(op) -> bool:
    """Whether op is a matrix or preconditioner there, whose vectors are tensors."""
    return (getattr(op, "tensors", False) is True
            and str(getattr(op, "device", "")).startswith("mps"))


# A Python solver is a generator called with (A, M, State, maxiter, restart, reports). It
# yields (iterations, scaled residual norm, exponent, done) first at the start and then after
# each iteration, and returns (x, info). Without reports a breakdown yields no valid norm.
def run_solver(steps, A, M, b, x0, dtype, tol, atol, maxiter, restart, callback, backend):
    if backend is None and b.ndim == 1 and is_mixed(M) and on_apple_gpu(M.M):
        from schurilu.gpu._krylov import corrected

        x0, info, used = corrected(A, M, b, x0, dtype, tol, atol, maxiter, restart, callback)
        if info is not None:
            return x0, info
        if used:    # the solver on the CPU goes on
            x, info = run_solver(steps, A, M, b, x0, dtype, tol, atol, maxiter - used, restart,
                                 callback, _backend._resolve(None))
            return x, info and info + (used if info > 0 else -used)
    A, runtime = parallel_inputs(A, M)
    if b.ndim == 2:
        return _solve_block(steps, A, M, b, x0, dtype, tol, atol, maxiter, restart, callback,
                            backend, runtime)
    state = initial_state(A, b, x0, dtype, tol, atol)
    A, lift = lift_matrix(A, state.x.dtype, state.lift)
    report = callback
    if lift and callback is not None:
        def report(value):
            callback(np.ldexp(value, lift))
    if _backend._use_compiled(state.x.dtype, backend):
        matvec, verify, shift = native_matrix(A, len(b), state.x.dtype, runtime is not None)
        precond = None if M is None else native(M, len(b), state.x.dtype)
        return _backend._core.iterate(
            matvec, precond, verify,
            np.ascontiguousarray(state.b, dtype=state.x.dtype), state.x, maxiter, restart,
            *state.tolerance, report, shift, runtime,
        )
    run = steps(A, M, state, maxiter, restart, report is not None)
    while True:
        try:
            k, value, exponent, _ = next(run)
        except StopIteration as stop:
            return stop.value
        if report is not None and k:
            report(np.ldexp(value, exponent))


def _group_width(A, M, n, restart):
    """Number of columns that share the products with A and M.

    Sharing has to make up for the copies and the larger working set, so it needs enough
    stored entries per row. The limits come from timings. Results do not depend on them.
    A user operator that takes blocks always gets them.
    """
    entries = 0
    callback = False
    parts = [A, M]
    while parts:
        part = parts.pop()
        if isinstance(part, tuple):
            if len(part) == 3 and callable(part[2]):
                return 8
            parts.extend(part)
        elif isinstance(part, str):
            callback = callback or part == "callback"
        elif isinstance(part, np.ndarray) and part.dtype.kind in "fc":
            entries += part.size
    limit = (20 if restart else 0) + (20 if callback else 0)
    return 8 if entries >= limit * n else 1


def _solve_block(steps, A, M, B, x0, dtype, tol, atol, maxiter, restart, callback, backend,
                 runtime=None, snapshots=None):
    n, k = B.shape
    tols = tolerances(tol, k, "tol")
    atols = tolerances(0. if atol is None else atol, k, "atol")
    if x0 is not None:
        x0 = block_guess(x0, B)
        dtype = np.result_type(x0.dtype, dtype)
    if not k:
        return np.empty(B.shape, dtype=dtype), np.zeros(0, dtype=np.int64)
    states = [initial_state(A, B[:, j], None if x0 is None else x0[:, j], dtype, tols[j], atols[j])
              for j in range(k)]
    lifts = np.array([s.lift for s in states])
    report = None
    if callback is not None:
        def report(norms):
            callback(np.ldexp(norms, lifts))
    groups = [(lift, np.flatnonzero(lifts == lift)) for lift in np.unique(lifts)[::-1].tolist()]
    if _backend._use_compiled(dtype, backend):
        systems = [(*native_matrix(lift_matrix(A, dtype, lift)[0], n, dtype, runtime is not None),
                    ids) for lift, ids in groups]
        absolute, relative, exponent = zip(*(s.tolerance for s in states))
        precond = native(M, n, dtype)
        X, info = _backend._core.iterate_block(
            systems, precond,
            np.array([s.b for s in states], dtype=dtype), np.array([s.x for s in states]),
            maxiter, restart,
            np.array(absolute, dtype=np.float64), np.array(relative, dtype=np.float64),
            np.array(exponent, dtype=np.int64), report,
            _group_width(systems[0][0], precond, n, restart), runtime,
            **({} if snapshots is None else {"snapshots": snapshots}),
        )
        return X.reshape(k, n).T, info
    lifted = {lift: lift_matrix(A, dtype, lift)[0] for lift, _ in groups}
    if snapshots is None:
        runs = [steps(lifted[s.lift], M, s, maxiter, restart, report is not None) for s in states]
    else:
        depths, record = snapshots
        wanted = set(depths)
        runs = [steps(lifted[s.lift], M, s, maxiter, restart, False, (j, wanted, record))
                for j, s in enumerate(states)]
    results = _finish(runs, report)
    return np.array([x for x, _ in results]).T, np.array([info for _, info in results])


def _finish(runs, report):
    """Finish all runs, one after another or, to report every norm, one iteration at a time."""
    results: list = [None] * len(runs)
    norms = np.empty(len(runs))

    def advance(j):
        try:
            _, value, exponent, done = next(runs[j])
            if report is not None:
                norms[j] = np.ldexp(value, exponent)
            if done:
                next(runs[j])
        except StopIteration as stop:
            results[j] = stop.value
        return results[j] is None

    if report is None:
        for j in range(len(runs)):
            while advance(j):
                pass
        return results
    active = [j for j in range(len(runs)) if advance(j)]
    while active:
        active = [j for j in active if advance(j)]
        report(norms.copy())
    return results


def precise(A, apply, dtype):
    """The product of A with a vector in double precision, for a residual.

    A function gets its usual dtype, because it may not expect another one. So does a product
    of several threads that the user has replaced, if it raises in double precision. An
    error that has another reason comes again.
    """
    if isinstance(A, np.ndarray) or issparse(A) or isinstance(A, _ParallelPlan) and own_action(A, False):
        return apply

    def call(v, *width):
        if isinstance(A, _ParallelPlan):
            try:
                return apply(v.copy(order="K"), *width)
            except Exception:
                pass
        return apply(v.astype(dtype, copy=False), *width)

    return call


def true_residual(A, b, x):
    wide = np.result_type(x.dtype, np.float64)
    product = precise(A, checked(A, len(b), wide, inverse=False), x.dtype)(x.astype(wide, copy=False))
    b = b.astype(wide, copy=False)
    with np.errstate(over="ignore"):
        r = b - product
    if not np.isfinite(r).all():
        scaled, exponent = scaled_vector(0.5 * b - 0.5 * product)
        return scaled, exponent + 1
    return scaled_vector(r)
