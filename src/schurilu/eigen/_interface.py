# SPDX-License-Identifier: LGPL-2.1-only
"""Common interval semantics for serial and distributed drivers."""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

from schurilu.eigen._params import check_interval
from schurilu.eigen._result import EigResult


def interval_request(interval: Any, solver: str,
                     options: Dict[str, Any]) -> Tuple[str, float, float]:
    if not isinstance(solver, str):
        raise TypeError("solver must be a string")
    if solver.lower() not in ("evsl", "schurcheb"):
        raise ValueError("solver must be 'evsl' or 'schurcheb'")
    if "a" in options or "b" in options:
        raise TypeError("use interval=(a, b) instead of passing a or b to solve")
    a, b = check_interval(interval)
    return solver.lower(), a, b


def solve_interval(A: Any, interval: Any, M: Any, solver: str, options: Dict[str, Any],
                   evsl: Callable[..., EigResult], schurcheb: Callable[..., EigResult]) -> EigResult:
    name, a, b = interval_request(interval, solver, options)
    driver = evsl if name == "evsl" else schurcheb
    return driver(A, M, a, b, **options)
