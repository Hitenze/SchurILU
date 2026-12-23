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
    backend: Optional[str] = None,
) -> Tuple[npt.NDArray[Any], Any]:
    """Solve Ax = b by flexible GMRES in complex arithmetic. Return (x, info).

    For b of shape (n, k), solve for every column. Then info is an array and tol, atol take
    one number or k numbers.
    """
    return _fgmres(A, b, x0, M, tol, maxiter, restart, atol, callback,
                   complex_work=True, backend=backend)
