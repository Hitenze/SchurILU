from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple, overload

import numpy as np
import numpy.typing as npt

from schurilu._arith import _div, _div_real, _dot, _length, _mul, _scale

from ._block_fgmres import DEFLATION, block_fgmres
from ._common import (
    Operator,
    Preconditioner,
    add_scaled,
    block_rhs,
    iteration_limit,
    iteration_matrix,
    on_apple_gpu,
    operators,
    run_solver,
    true_residual,
    use_block,
)
from ._vectors import layout_of, torch_module


if TYPE_CHECKING:
    import torch

    from schurilu.gpu import GpuMatrix


def _rotation(a, b):
    """Givens rotation zeroing the real b below a: return (c, s, r)."""
    mag = abs(a)
    h = np.hypot(mag, b)
    phase = a.dtype.type(1) if mag == 0 else _div_real(a, mag)
    c = mag.dtype.type(1) if h == 0 else mag / h
    s = a.dtype.type(0) if h == 0 else _scale(phase, b / h)
    return c, s, _scale(phase, h)


def _rotate(c, s, x, y):
    return _scale(x, c) + _mul(s, y), _scale(y, c) - _mul(s.conj(), x)


def _back_substitute(R, rhs, count):
    for j in range(count - 1, -1, -1):
        rhs[j] = _div(rhs[j], R[j, j])
        rhs[:j] += _mul(-rhs[j], R[:j, j])
    return rhs


def _coefficients(R, g, k, breakdown, eps):
    """Least-squares coefficients of the Arnoldi cycle, as the compiled backend computes them.

    After a breakdown whose last pivot is below k * eps times the largest one, return the
    minimum-norm solution with that pivot treated as zero (a rank-one correction of the
    leading block's solution); otherwise back-substitute.
    """
    y = g[:k].copy()
    if breakdown:
        largest = np.max(np.abs(R.diagonal()[:k]))
        if abs(R[k - 1, k - 1]) <= k * eps * largest:
            u = R[:k - 1, k - 1].copy()
            _back_substitute(R, u, k - 1)
            _back_substitute(R, y, k - 1)
            t = _div(_dot(u, y[:k - 1]), 1 + _dot(u, u))
            y[:k - 1] += _mul(-t, u)
            y[k - 1] = t
            return y
    return _back_substitute(R, y, k)


@overload
def fgmres(
    A: GpuMatrix,
    b: torch.Tensor,
    x0: Optional[torch.Tensor] = None,
    M: Any = None,
    tol: float = 1e-6,
    maxiter: int = 1000,
    restart: int = 20,
    atol: Optional[float] = None,
    callback: Optional[Callable[[Any], None]] = None,
) -> Tuple[torch.Tensor, int]: ...


@overload
def fgmres(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: npt.ArrayLike = 1e-6,
    maxiter: int = 1000,
    restart: int = 20,
    atol: Optional[npt.ArrayLike] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    method: str = "auto",
    block_size: Optional[int] = None,
    deflation: Optional[str] = None,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], Any]: ...


def fgmres(
    A: Any,
    b: Any,
    x0: Any = None,
    M: Any = None,
    tol: npt.ArrayLike = 1e-6,
    maxiter: int = 1000,
    restart: int = 20,
    atol: Optional[npt.ArrayLike] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    method: str = "auto",
    block_size: Optional[int] = None,
    deflation: Optional[str] = None,
    backend: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Solve Ax = b by restarted flexible GMRES. Return (x, info).

    For b of shape (n, k), return X of this shape and an array info of length k. tol and atol
    take one number or k numbers, and the callback receives k norms. A and M get several
    vectors at once if they are a LinearOperator with matmat or have a true attribute
    ``accepts_blocks``.

    A can also be a RowOperator of schurilu.distributed, with the local rows of b, or a matrix
    on a PyTorch device, with b as a tensor there. x is a tensor if A takes tensors. These run
    "pseudo" only. A column that does not converge returns its best iterate, and stops early if
    its residual has grown by 1/eps.

    Parameters that matter only for k >= 2:

    method : {"auto", "pseudo", "block"}
        "pseudo" runs separate recurrences that share the products with A and M. Every column
        matches a separate solve bit for bit. "block" searches all columns of a group in one
        Krylov space, which takes fewer iterations, and maxiter and restart count
        block iterations. "auto" is "block" in single and double precision.
    block_size : int, default 8
        Largest group for "block". Columns are solved in groups of equal size.
    deflation : {"step", "restart", "rank"}, default "step"
        For "block". "step" applies A and M only to the directions whose residual exceeds the
        tolerance. The others are set aside and return when they matter. "restart" makes that
        choice once per cycle. "rank" leaves out only numerically dependent directions.

    A block cycle stores up to 2 * restart * block_size vectors. Blocks narrowed by deflation
    run longer cycles in them. M may change between steps. info is 0 for a column whose
    recomputed residual meets its tolerance, otherwise the number of iterations used.

    A can be a matrix on an Apple GPU, from ``sip.SpMV(A, device="mps")``. Then b, x0 and x are
    float32 tensors of shape (n,) there, M is a preconditioner there or None, and all vectors
    stay on the GPU. With b in double precision on the CPU and ``M=si.mixed(M)`` for such an M,
    the iterations run on the GPU and x has the accuracy of double precision. This is for one
    right-hand side at a time and can take more iterations than a solve on the CPU.
    """
    return _fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback,
                   complex_work=False, method=method, block_size=block_size, deflation=deflation,
                   backend=backend)


def _fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback, *, complex_work, method,
            block_size, deflation, backend):
    solvers: Any = None
    if layout_of(A) is not None:
        from schurilu.distributed import _fgmres as solvers
    elif on_apple_gpu(A):    # before the tensors of other devices, whose sums take double precision
        from schurilu.gpu._krylov import single

        restart = iteration_limit(restart, "restart", 1)
        if complex_work:
            raise TypeError("fgmrez works in complex double precision, which an Apple GPU does not "
                            "have; use fgmres")
        return single(A, b, x0, M, tol, atol, maxiter, restart, callback, backend, method=method,
                      block_size=block_size, deflation=deflation)
    elif torch_module(A, b) is not None:
        from . import _tensors as solvers
    if solvers is not None:
        return solvers.fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback,
                              complex_work=complex_work, method=method, block_size=block_size,
                              deflation=deflation, backend=backend)
    restart = iteration_limit(restart, "restart", 1)
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    b = block_rhs(b)
    complex_basis = complex_work or any(np.iscomplexobj(v) for v in (A, M, x0))
    dtype = np.result_type(b.dtype, np.complex128 if complex_basis else np.float32)
    if deflation is not None and deflation not in DEFLATION:
        raise ValueError(f"deflation must be one of {tuple(DEFLATION)}, got {deflation!r}")
    if use_block(b, x0, dtype, method, block_size, deflation=deflation):
        return block_fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback, int(block_size or 8),
                            deflation or "step", dtype, backend)
    return run_solver(_iterations, A, M, b, x0, dtype, tol, atol, maxiter, restart, callback, backend)


def _iterations(A, M, state, maxiter, restart, reports):
    b, x, tolerance, _ = state
    dtype = x.dtype
    A_work, matrix_shift = iteration_matrix(A, dtype)
    matvec, psolve = operators(A_work, M, len(b), dtype)
    eps = np.finfo(dtype).eps
    real = np.finfo(dtype).dtype.type
    used = 0
    r, exponent = true_residual(A, b, x)
    threshold = tolerance(exponent)
    beta = _length(r)
    stop = beta <= threshold or maxiter == 0
    yield 0, beta, exponent, stop
    if stop:
        return x, 0 if beta <= threshold else 1

    while True:
        m = min(restart, maxiter - used, len(b))
        V = np.empty((m + 1, len(b)), dtype=dtype)
        Z = np.empty((m, len(b)), dtype=dtype)
        R = np.zeros((m + 1, m), dtype=dtype)
        cs = np.empty(m, dtype=real)
        sn = np.empty(m, dtype=dtype)
        g = np.zeros(m + 1, dtype=dtype)
        g[0] = 1
        V[0] = _div_real(r.astype(dtype, copy=False), real(beta))

        for j in range(m):
            Z[j] = psolve(V[j])
            w = matvec(Z[j]).copy()
            col_norm = _length(w)
            for i in range(j + 1):
                R[i, j] = _dot(V[i], w)
                w += _mul(-R[i, j], V[i])
            subdiag = real(_length(w))
            breakdown = subdiag <= eps * col_norm
            if not breakdown:
                V[j + 1] = _div_real(w, subdiag)

            for i in range(j):
                R[i, j], R[i + 1, j] = _rotate(cs[i], sn[i], R[i, j], R[i + 1, j])

            cs[j], sn[j], R[j, j] = _rotation(R[j, j], subdiag)
            g[j], g[j + 1] = _rotate(cs[j], sn[j], g[j], g[j + 1])
            used += 1
            estimate = abs(g[j + 1]) * beta
            k = j + 1
            if breakdown or estimate <= threshold or k == m:
                y = _coefficients(R, g, k, breakdown, eps)
                dx = np.zeros(len(b), dtype=dtype)
                for i in range(k):
                    dx += _mul(y[i], Z[i])
                x = add_scaled(x, _scale(dx, real(beta)), exponent - matrix_shift)
                r, exponent = true_residual(A, b, x)
                threshold = tolerance(exponent)
                beta = _length(r)
                stop = beta <= threshold or used == maxiter
                yield used, beta, exponent, stop
                if stop:
                    return x, 0 if beta <= threshold else used
                break

            yield used, estimate, exponent, False
