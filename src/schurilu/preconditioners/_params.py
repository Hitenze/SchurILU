"""
Argument checks shared by the factorizations and GeMSLR.

The parameters keep the meanings they have in parGeMSLR's IluClass
(``SetLevelOfFill``, ``SetMaxNnzPerRow``, ``SetDropTolerance``, ``SetNB``):
a level of fill and a per-row fill limit are non-negative integers, a drop
tolerance is a non-negative real, and the B block has 0 <= nB <= n rows.
parGeMSLR itself stores these values unchecked; here a bad value is refused
with a clear error instead of producing an empty or silently wrong factor.
"""

from __future__ import annotations

import math
import numbers
from operator import index
from typing import Any, Tuple

import numpy as np


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def check_int(value: Any, name: str, minimum: int = 0) -> int:
    """Return ``value`` as an int, refusing bools, floats and values < minimum."""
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
    """Return ``value`` as a finite float >= minimum."""
    if _is_bool(value) or not isinstance(value, (numbers.Real, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result}")
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def check_nB(nB: Any, n: int) -> int:
    """Size of the B block: an integer with 0 <= nB <= n (None means n)."""
    if nB is None:
        return n
    value = check_int(nB, "nB", minimum=-(2**62))
    if value < 0 or value > n:
        raise ValueError(f"nB must be between 0 and n={n}, got {value}")
    return value


def split_three(value: Any, name: str) -> Tuple[Any, Any, Any]:
    """
    Expand a per-part parameter into its (B, E/F, S) values.

    A scalar applies to all three parts. A sequence gives
    ``[b]``, ``[b, ef]`` (S takes the B value) or ``[b, ef, s]``.
    """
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
    """Levels of fill for ILU(k): non-negative integers for B, E/F and S."""
    b, ef, s = split_three(lfil, "lfil")
    return (check_int(b, "lfil (B part)"), check_int(ef, "lfil (E/F part)"),
            check_int(s, "lfil (S part)"))


def check_fill_limits(lfil: Any) -> Tuple[int, int, int]:
    """Per-row fill limits for ILUT: non-negative integers for B, E/F and S."""
    return check_levels(lfil)


def check_droptols(droptol: Any) -> Tuple[float, float, float]:
    """Drop tolerances for ILUT: finite non-negative reals for B, E/F and S."""
    b, ef, s = split_three(droptol, "droptol")
    return (check_real(b, "droptol (B part)"), check_real(ef, "droptol (E/F part)"),
            check_real(s, "droptol (S part)"))


def check_finite_matrix(A: Any, name: str = "A") -> None:
    """Refuse a matrix with NaN or Inf entries (sparse or dense input)."""
    data = A.data if hasattr(A, "data") and hasattr(A, "nnz") else np.asarray(A)
    if data.dtype.kind in "fc" and data.size and not np.all(np.isfinite(data)):
        raise ValueError(f"{name} contains NaN or Inf entries")
