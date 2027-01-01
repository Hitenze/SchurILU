from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, Optional, Tuple

import numpy.typing as npt

from ._common import Operator, Preconditioner
from .fgmres import fgmres
from .fgmrez import fgmrez
from .pcg import pcg

_SOLVERS: Dict[str, Callable[..., Any]] = {"pcg": pcg, "fgmres": fgmres, "fgmrez": fgmrez}


def solve(
    A: Operator,
    b: npt.ArrayLike,
    x0: Optional[npt.ArrayLike] = None,
    M: Optional[Preconditioner] = None,
    *,
    solver: str,
    **options: Any,
) -> Tuple[npt.NDArray[Any], Any]:
    """Call the solver named "pcg", "fgmres" or "fgmrez". Return its (x, info).

    The options are those of the solver, such as tol, maxiter and method. The result is that
    of the direct call.
    """
    if not isinstance(solver, str) or solver not in _SOLVERS:
        names = ", ".join(f'"{name}"' for name in _SOLVERS)
        raise ValueError(f"solver must be one of {names}, got {solver!r}")
    function = _SOLVERS[solver]
    for name in options:
        if name not in inspect.signature(function).parameters:
            raise TypeError(f'solver "{solver}" has no option {name!r}')
    return function(A, b, x0, M, **options)
