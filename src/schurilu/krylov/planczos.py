from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import eigh_tridiagonal, norm
from scipy.sparse import csr_matrix, issparse

from schurilu import backend as _backend
from schurilu._operators import native, unwrap_product
from schurilu._params import check_int

from ._common import (
    Operator,
    Preconditioner, iteration_limit, lift_matrix, operators, rhs, scale_power2, scaled_vector,
    working_dtype,
)
from ._vectors import require_serial


def _check_hermitian(A, M, dtype):
    for op, label in ((A, "A"), (M, "M")):
        declared = getattr(op, "dtype", None)
        kind = np.dtype(dtype if declared is None else declared).kind
        # A complex Hermitian operator need not be transpose symmetric.
        flags = ("is_hermitian",) if kind == "c" else ("is_hermitian", "is_symmetric")
        for name in flags:
            marker = getattr(op, name, None)
            if marker is not None and not marker:
                raise ValueError(f"{label} must be Hermitian")


def _check_entries(A, name, limit=.05, real=False):
    """Reject an explicit complex or, if asked, real matrix with ||A - A*|| above limit ||A||."""
    explicit = (issparse(A) or isinstance(A, np.ndarray)) and (real or np.iscomplexobj(A))
    if explicit and A.ndim == 2 and A.shape[0] == A.shape[1]:
        A = csr_matrix(A) if issparse(A) else A
        if A.dtype.kind in "biu":
            A = A.astype(np.float64)
        parts = [X.data if issparse(X) else np.ravel(X) for X in (A - A.conj().T, A)]
        skew, size = [norm(X, check_finite=False) if X.size else 0. for X in parts]
        if skew > limit * size:
            raise ValueError(f"{name} must be {'Hermitian' if np.iscomplexobj(A) else 'symmetric'}")


def _rounding_error(apply, x):
    """Norm of apply(x) - apply(u) - apply(x - u) for a random u of the size of x."""
    u = np.random.default_rng(0).normal(size=len(x)).astype(x.dtype)
    u *= norm(x) / norm(u)
    return float(norm(apply(x) - apply(u) - apply(x - u)))


def _real_energy(x, y, name, apply, exponent=0, definite=False):
    """Return x* y for y = apply(x) / 2**exponent. Reject a clearly complex value."""
    value = np.vdot(x, y)
    imag, size = abs(float(value.imag)), float(norm(x))
    valid = np.isfinite(value)
    # The rounding of a solve has a complex part of about a tenth of eps * cond.
    if valid and imag > .5 * (abs(float(value.real)) if definite else size * float(norm(y))):
        # For x close to the null space y is only rounding error.
        valid = imag <= 10. * size * float(np.ldexp(_rounding_error(apply, x), -exponent))
    if not valid:
        raise ValueError(f"{name} must be Hermitian with finite products")
    return value.real


def _weighted_direction(v, psolve):
    q, q_exp = scaled_vector(v)
    magnitude = norm(q)
    q = q / magnitude
    z, z_exp = scaled_vector(psolve(q))
    metric = _real_energy(q, z, "M", psolve, z_exp, definite=True)
    if not metric > 0:
        raise ValueError("M must apply a positive definite inverse")
    half, odd = divmod(z_exp, 2)
    length = np.sqrt(np.ldexp(metric, odd))
    q = scale_power2(q / length, -half)
    z = scale_power2(z / length, z_exp - half)
    return q, z, np.ldexp(magnitude * length, q_exp + half)


def planczos(
    A: Operator,
    v0: npt.ArrayLike,
    M: Optional[Preconditioner] = None,
    m: int = 50,
    *,
    backend: Optional[str] = None,
) -> npt.NDArray[Any]:
    """Estimate Ritz values for Hermitian A with a fixed positive definite inverse M."""
    require_serial("use schurilu.distributed.lanczos_tridiagonal", A=A, M=M)
    start = rhs(v0)
    m = min(iteration_limit(m, "m", 0), len(start))
    dtype = working_dtype(A, start, M)
    compiled = _backend._use_compiled(dtype, backend)
    if m == 0:
        return np.empty(0, dtype=np.finfo(dtype).dtype)
    d, e, _, scale, _ = _project(A, start, M, m, dtype, compiled, None)
    eigs = np.asarray(d) if len(d) == 1 else eigh_tridiagonal(d, e, eigvals_only=True)
    return np.ldexp(eigs, scale)


@dataclass(frozen=True)
class LanczosResult:
    """Unscaled tridiagonal data and starting quadratic form for one probe."""

    d: np.ndarray
    e: np.ndarray
    weight: float
    reason: str
    reorth: int
    backend: str

    @property
    def steps(self) -> int:
        return len(self.d)

    def nodes_weights(self, k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Gaussian nodes and unit-sum weights from the leading k by k projection."""
        size = self.steps if k is None else check_int(k, "k", 1)
        if size > self.steps:
            raise ValueError("k exceeds the number of completed Lanczos steps")
        if size == 1:
            return self.d[:1].copy(), np.ones(1, dtype=self.d.dtype)
        w, U = eigh_tridiagonal(self.d[:size], self.e[:size-1])
        return w, U[0] ** 2

    def quadrature(self, function: Callable, k: Optional[int] = None,
                   *, normalized: bool = False) -> Any:
        """Evaluate a vectorized function on a prefix. Include v0* M v0 by default."""
        nodes, weights = self.nodes_weights(k)
        values = np.asarray(function(nodes))
        if values.shape != nodes.shape or values.dtype.kind not in "biufc":
            raise ValueError("function must return one number per node")
        if not np.isfinite(values).all():
            raise ValueError("function is not finite at the quadrature nodes")
        q = weights @ values
        return q if normalized else self.weight * q


def lanczos_tridiagonal(
    A: Operator,
    v0: npt.ArrayLike,
    M: Optional[Preconditioner] = None,
    m: int = 50,
    *,
    reorth: Optional[int] = None,
    backend: Optional[str] = None,
) -> LanczosResult:
    """Run preconditioned Lanczos and retain one-dimensional quadrature data.

    M applies a fixed positive definite inverse. With M = F^{-T} F^{-1}
    the projected operator is F^{-1} A F^{-T} with start F^{-1} v0
    (conjugate transposes for complex data). The default fully reorthogonalizes.
    Set reorth to a window length, or zero to use only the three-term recurrence.
    """
    require_serial("use schurilu.distributed.lanczos_tridiagonal", A=A, M=M)
    start = rhs(v0)
    if not start.size:
        raise ValueError("v0 must be nonempty")
    limit = min(check_int(m, "m", 1), len(start))
    window = limit if reorth is None else min(check_int(reorth, "reorth"), limit)
    dtype = working_dtype(A, start, M)
    compiled = _backend._use_compiled(dtype, backend)
    d, e, initial, scale, exponent = _project(A, start, M, limit, dtype, compiled, window)
    real = np.finfo(dtype).dtype
    mantissa, power = np.frexp(float(initial))
    with np.errstate(over="ignore", under="ignore"):
        weight = float(np.ldexp(mantissa ** 2, exponent + 2 * int(power)))
        d = np.ldexp(np.asarray(d, dtype=real), scale)
        e = np.ldexp(np.asarray(e, dtype=real), scale)
    if not 0 < weight < np.inf:
        raise FloatingPointError("initial quadratic form is outside float64 range")
    if not (np.isfinite(d).all() and np.isfinite(e).all()):
        raise FloatingPointError("Lanczos coefficients are not finite")
    reason = "invariant_subspace" if len(d) < limit else (
        "dimension" if limit == len(start) else "steps")
    return LanczosResult(d, e, weight, reason, window, "cpp" if compiled else "python")


def _project(A, start, M, m, dtype, compiled, window):
    _check_hermitian(A, M, dtype)
    start, start_exp = scaled_vector(start.astype(dtype, copy=False))
    # Multiply by the matrix of a plan in native code on its thread pool.
    A, runtime = unwrap_product(A)
    A, a_exp = lift_matrix(A, dtype)
    _check_entries(A, "A")
    m_runtime = None
    matrix, executor = unwrap_product(M)
    if executor is not None:
        lifted, m_exp = lift_matrix(matrix, dtype)
        if m_exp:
            m_runtime, M = executor, lifted
    else:
        M, m_exp = lift_matrix(M, dtype)
        _check_entries(M, "M")
    if compiled:
        n = len(start)
        product = native(A, n, dtype, inverse=False)
        if runtime is not None:
            product = ("parallel", runtime, product)
        inverse = native(M, n, dtype)
        if m_runtime is not None:
            inverse = ("parallel", m_runtime, inverse)
        if window is None:
            d, e = _backend._core.planczos(product, inverse, np.ascontiguousarray(start), m)
            initial = None
        else:
            d, e, initial = _backend._core.lanczos_data(
                product, inverse, np.ascontiguousarray(start), m, window)
    else:
        d, e, initial = _recurrence(A, start, M, m, dtype, m if window is None else window)
    return d, e, initial, a_exp + m_exp, 2 * start_exp + m_exp


def _tridiagonal(A, v0, M, m, dtype):
    return _recurrence(A, v0, M, m, dtype, m)[:2]


def _recurrence(A, v0, M, m, dtype, window):
    matvec, psolve = operators(A, M, len(v0), dtype)
    if not np.any(v0):
        raise ValueError("v0 must be nonzero")
    q, z, initial = _weighted_direction(v0, psolve)

    history: Any = deque(maxlen=window)
    previous = None
    diagonal = []
    offdiag: list[float] = []
    for j in range(m):
        history.append((q, z))
        w = matvec(z)
        if previous is not None:
            w = w - offdiag[-1] * previous
        alpha = _real_energy(z, w, "A", matvec)
        diagonal.append(alpha)
        if j + 1 == m:
            break
        w = w - alpha * q
        for qi, zi in history:
            w = w - np.vdot(zi, w) * qi

        if not np.any(w):
            break
        previous = q
        q, z, beta = _weighted_direction(w, psolve)
        eps = np.finfo(q.dtype).eps
        if beta <= eps * abs(alpha) + (eps * offdiag[-1] if j else 0):
            break
        offdiag.append(beta)

    return diagonal, offdiag, initial
