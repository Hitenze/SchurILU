"""Shape and type checks for the results of operator callbacks."""
from __future__ import annotations

from typing import Any, Tuple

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
