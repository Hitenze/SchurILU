# SPDX-License-Identifier: LGPL-2.1-only
"""Classical Gram-Schmidt with a second pass when a column loses too much of
its norm (the "twice is enough" criterion of Daniel, Gragg, Kaufman and Stewart).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import norm

REORTH_TOL = 1.0 / np.sqrt(2.0)


def cgs2_column(Q: np.ndarray, x: np.ndarray, reorth_tol: float = REORTH_TOL):
    """Orthogonalize ``x`` against the orthonormal columns of ``Q`` in place.

    Returns ``(x, coefficients, norm_before, norm_after)``.
    """
    # BLAS nrm2 scales its sum of squares even for extreme spectral units.
    nrm0 = norm(x, check_finite=False)
    if Q.shape[1] == 0:
        return x, np.zeros(0), nrm0, nrm0
    h = Q.T @ x
    x -= Q @ h
    nrm = norm(x, check_finite=False)
    if nrm < reorth_tol * nrm0:
        h2 = Q.T @ x
        x -= Q @ h2
        h += h2
        nrm = norm(x, check_finite=False)
    return x, h, nrm0, nrm
