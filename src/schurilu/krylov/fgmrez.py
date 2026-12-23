from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy.typing as npt

from ._common import Operator, Preconditioner
from .fgmres import _fgmres


def fgmrez(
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
) -> Tuple[npt.NDArray[Any], Any]:
    """Solve Ax = b by flexible GMRES in complex arithmetic. Return (x, info).

    Everything else, also for b of shape (n, k), is as for ``fgmres``.
    """
    return _fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback,
                   complex_work=True, method=method, block_size=block_size, deflation=deflation,
                   backend=backend)
