from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple, overload

import numpy as np
import numpy.typing as npt
from scipy.linalg import norm

from ._block_pcg import block_pcg
from ._common import (
    Operator,
    Preconditioner,
    add_scaled,
    block_rhs,
    iteration_limit,
    iteration_matrix,
    on_apple_gpu,
    operators,
    scale_power2,
    run_solver,
    true_residual,
    use_block,
    vector_exponent,
    working_dtype,
)
from ._vectors import layout_of, torch_module


if TYPE_CHECKING:
    import torch

    from schurilu.gpu import GpuMatrix


@overload
def pcg(
    A: GpuMatrix,
    b: torch.Tensor,
    x0: Optional[torch.Tensor] = None,
    M: Any = None,
    tol: float = 1e-6,
    maxiter: int = 1000,
    atol: Optional[float] = None,
    callback: Optional[Callable[[Any], None]] = None,
) -> Tuple[torch.Tensor, int]: ...


@overload
def pcg(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    tol: npt.ArrayLike = 1e-6,
    maxiter: int = 1000,
    atol: Optional[npt.ArrayLike] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    method: str = "auto",
    block_size: Optional[int] = None,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], Any]: ...


def pcg(
    A: Any,
    b: Any,
    x0: Any = None,
    M: Any = None,
    tol: npt.ArrayLike = 1e-6,
    maxiter: int = 1000,
    atol: Optional[npt.ArrayLike] = None,
    callback: Optional[Callable[[Any], None]] = None,
    *,
    method: str = "auto",
    block_size: Optional[int] = None,
    backend: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Solve a positive definite Hermitian system with preconditioned CG. Return (x, info).

    For b of shape (n, k), return X of this shape and an array info of length k. tol and atol
    take one number or k numbers, and the callback receives k norms. A and M get several
    vectors at once if they are a LinearOperator with matmat or have a true attribute
    ``accepts_blocks``.

    A can also be a RowOperator of schurilu.distributed, with the local rows of b, or a matrix
    on a PyTorch device, with b as a tensor there. x is a tensor if A takes tensors. On a
    device only "pseudo" is available.

    Parameters that matter only for k >= 2:

    method : {"auto", "pseudo", "block"}
        "pseudo" runs separate recurrences that share the products with A and M. Every column
        matches a separate solve bit for bit. "block" searches all columns of a group in one
        Krylov space, which takes fewer iterations, and maxiter counts
        block iterations. "auto" is "block" in single and double precision.
    block_size : int, default 8
        Largest group for "block". Columns are solved in groups of equal size.
        16 can pay off for hard problems and needs more memory. A group that breaks down goes
        on in halves, each with its own iterations and calls of the callback.

    info is 0 for a column whose recomputed residual meets its tolerance, a positive iteration
    count without convergence and -i for breakdown at iteration i: A or M is not positive
    definite. "block" detects an M that is not Hermitian, such as ILUT, and orthogonalizes
    explicitly. This often converges, but there is no guarantee.

    A can be a matrix on an Apple GPU, from ``sip.SpMV(A, device="mps")``. Then b, x0 and x are
    float32 tensors of shape (n,) there, M is a preconditioner there or None, and all vectors
    stay on the GPU. With b in double precision on the CPU and ``M=si.mixed(M)`` for such an M,
    the iterations run on the GPU and x has the accuracy of double precision. This is for one
    right-hand side at a time and can take more iterations than a solve on the CPU.
    """
    solvers: Any = None
    if layout_of(A) is not None:
        from schurilu.distributed import _pcg as solvers
    elif on_apple_gpu(A):    # before the tensors of other devices, whose sums take double precision
        from schurilu.gpu._krylov import single

        return single(A, b, x0, M, tol, atol, maxiter, 0, callback, backend, method=method,
                      block_size=block_size)
    elif torch_module(A, b) is not None:
        from . import _tensors as solvers
    if solvers is not None:
        return solvers.pcg(A, b, x0, M, tol, maxiter, atol, callback, method=method,
                           block_size=block_size, backend=backend)
    maxiter = iteration_limit(maxiter, "maxiter", 0)
    right = block_rhs(b)
    dtype = working_dtype(A, right, M)
    if use_block(right, x0, dtype, method, block_size):
        result = block_pcg(A, right, x0, M, tol, maxiter, atol, callback, int(block_size or 8),
                           backend)
        if result is not None:
            return result
    return run_solver(_pcg, A, M, right, x0, dtype, tol, atol, maxiter, 0, callback, backend)


def _pcg(A, M, state, maxiter, restart, reports, snapshots=None):
    right, x, tolerance, _ = state
    A_work, matrix_shift = iteration_matrix(A, x.dtype)
    matvec, psolve = operators(A_work, M, len(right), x.dtype)
    r, exponent = true_residual(A, right, x)
    threshold = tolerance(exponent)
    rnorm = norm(r)
    stop = rnorm <= threshold or maxiter == 0
    yield 0, rnorm, exponent, stop
    if stop:
        return x, 0 if rnorm <= threshold else 1

    r = r.astype(x.dtype)
    precision = np.finfo(x.dtype)
    p = None
    rho_prev = None
    for k in range(1, maxiter + 1):
        z = psolve(r)
        if p is None:
            shift = vector_exponent(z)
            if abs(shift) <= np.finfo(x.dtype).maxexp // 4:
                shift = 0
        if shift:
            z = scale_power2(z, -shift)
        rho = np.vdot(r, z)
        p = z.copy() if p is None else z + (rho / rho_prev) * p
        Ap = matvec(p)
        curvature = np.vdot(p, Ap)
        if not (np.isfinite(curvature) and np.isfinite(rho) and curvature.real > 0 and rho.real > 0):
            rnorm = np.nan
            if reports:
                verified, exponent = true_residual(A, right, x)
                rnorm = norm(verified)
            yield k, rnorm, exponent, True
            return x, -k
        step_exp = exponent - matrix_shift
        # The quotient can overflow before the step is scaled back. Lift
        # both the denominator and A p so that the residual update is unchanged.
        if curvature.real < precision.tiny and abs(curvature.imag) < precision.tiny:
            lift = precision.nmant + 2
            curvature = x.dtype.type(scale_power2(curvature, lift))
            Ap = scale_power2(Ap, lift)
            step_exp += lift
        alpha = rho / curvature
        x = add_scaled(x, alpha * p, step_exp)
        r = r - alpha * Ap
        rnorm = norm(r)
        rho_prev = rho
        if rnorm <= threshold or k == maxiter:
            residual, exponent = true_residual(A, right, x)
            threshold = tolerance(exponent)
            rnorm = norm(residual)
            r = residual.astype(x.dtype)
            p = None
        stop = rnorm <= threshold or k == maxiter
        if snapshots is not None:
            column, depths, record = snapshots
            if stop or k in depths:
                record(column, k, x)
        yield k, rnorm, exponent, stop
        if stop:
            return x, 0 if rnorm <= threshold else maxiter
