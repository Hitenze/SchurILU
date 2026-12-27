"""Array boundaries shared by local Krylov and spectral operator adapters."""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np


def product_array(value: Any, shape: Tuple[int, ...], name: str,
                  *, allow_column: bool = False) -> np.ndarray:
    """Check the exact shape *before* casting. Never flatten an arbitrary block."""
    a = np.asarray(value)
    if allow_column and len(shape) == 1 and a.shape == (shape[0], 1):
        a = a[:, 0]
    if a.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {a.shape}")
    if a.dtype.kind not in "biufc":
        raise TypeError(f"{name} must be numeric")
    return a


def real_product(value: Any, name: str, shape: Optional[Tuple[int, ...]] = None,
                 *, allow_column: bool = False) -> np.ndarray:
    """Own a finite real FP64 result even for views or reusable user buffers."""
    a = np.asarray(value)
    a = product_array(a, a.shape if shape is None else shape, name, allow_column=allow_column)
    if np.iscomplexobj(a):
        if np.any(a.imag != 0):
            raise TypeError(f"{name} must be real, got complex values")
        a = a.real
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.array(a, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite in float64")
    return out
