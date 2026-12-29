# SPDX-License-Identifier: LGPL-2.1-only
"""Damping of truncated Chebyshev expansions."""

from __future__ import annotations

import numpy as np


def damping_factors(deg: int, kind: int) -> np.ndarray:
    """Damping multipliers ``g_0..g_deg``: 0 none, 1 Jackson, 2 Lanczos sigma."""
    k = np.arange(deg + 1, dtype=np.float64)
    if kind == 0:
        return np.ones(deg + 1)
    th = np.pi / (deg + 1)
    if kind == 1:
        return ((deg + 1 - k) * np.cos(k * th) + np.sin(k * th) / np.tan(th)) / (deg + 1)
    if kind == 2:
        x = k * np.pi / (deg + 1)
        g = np.ones(deg + 1)
        g[1:] = np.sin(x[1:]) / x[1:]
        return g
    raise ValueError("damping must be 0 (none), 1 (Jackson) or 2 (Lanczos sigma)")
