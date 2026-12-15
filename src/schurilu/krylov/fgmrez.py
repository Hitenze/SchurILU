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
    tol: float = 1e-6,
    maxiter: int = 1000,
    restart: int = 20,
    atol: Optional[float] = None,
    callback: Optional[Callable[[float], None]] = None,
    *,
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], int]:
    """Solve Ax = b by flexible GMRES in complex arithmetic. Return (x, info)."""
    return _fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback,
                   complex_work=True, backend=backend)
