from __future__ import annotations

import math
import numbers
from operator import index
from typing import Any, Tuple

import numpy as np


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def check_int(value: Any, name: str, minimum: int = 0) -> int:
    if _is_bool(value):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        result = index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return int(result)


def check_real(value: Any, name: str, minimum: float = 0.0) -> float:
    if _is_bool(value) or not isinstance(value, (numbers.Real, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result}")
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def check_nB(nB: Any, n: int) -> int:
    if nB is None:
        return n
    value = check_int(nB, "nB", minimum=-(2**62))
    if value < 0 or value > n:
        raise ValueError(f"nB must be between 0 and n={n}, got {value}")
    return value


def split_three(value: Any, name: str) -> Tuple[Any, Any, Any]:
    if isinstance(value, np.ndarray):
        if value.ndim > 1:
            raise ValueError(f"{name} must be a scalar or a sequence of length 1 to 3")
        value = value.tolist() if value.ndim == 1 else value.item()
    if isinstance(value, (list, tuple)):
        if not 1 <= len(value) <= 3:
            raise ValueError(
                f"{name} must be a scalar or a sequence of length 1 to 3, got length {len(value)}"
            )
        if len(value) == 1:
            return value[0], value[0], value[0]
        if len(value) == 2:
            return value[0], value[1], value[0]
        return value[0], value[1], value[2]
    return value, value, value


def check_levels(lfil: Any) -> Tuple[int, int, int]:
    b, ef, s = split_three(lfil, "lfil")
    return (check_int(b, "lfil (B part)"), check_int(ef, "lfil (E/F part)"),
            check_int(s, "lfil (S part)"))


def check_fill_limits(lfil: Any) -> Tuple[int, int, int]:
    return check_levels(lfil)


def check_droptols(droptol: Any) -> Tuple[float, float, float]:
    b, ef, s = split_three(droptol, "droptol")
    return (check_real(b, "droptol (B part)"), check_real(ef, "droptol (E/F part)"),
            check_real(s, "droptol (S part)"))


def check_finite_matrix(A: Any, name: str = "A") -> None:
    data = A.data if hasattr(A, "data") and hasattr(A, "nnz") else np.asarray(A)
    if data.dtype.kind in "fc" and data.size and not np.all(np.isfinite(data)):
        raise ValueError(f"{name} contains NaN or Inf entries")
