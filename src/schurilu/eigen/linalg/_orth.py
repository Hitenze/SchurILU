# SPDX-License-Identifier: LGPL-2.1-only
"""Rank-revealing orthonormalization of a set of columns.

Classical Gram-Schmidt, repeated while a column loses too much of its norm (the
criterion of Daniel, Gragg, Kaufman and Stewart), and dropping columns that are
numerically in the span of the earlier ones.

Two passes are enough unless the column lies in the basis almost up to rounding.
Then the loss of orthogonality would square and grow from column to column.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.linalg import norm

ORTH_TOL = 1e-14
REORTH_TOL = 1.0 / np.sqrt(2.0)
# In blocked mode a column that keeps less than this fraction of its (unit)
# length is orthogonalized against the whole basis once more.
_FULL_REORTH = 1e-2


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
    before = nrm0
    for _ in range(4):
        if not nrm < reorth_tol * before:
            break
        h2 = Q.T @ x
        x -= Q @ h2
        h += h2
        before, nrm = nrm, norm(x, check_finite=False)
    return x, h, nrm0, nrm


def orthonormalize(X: np.ndarray, *, method: str = "mgs", block: int = 1,
                   drop_tol: float = ORTH_TOL, Q0: Optional[np.ndarray] = None) -> np.ndarray:
    """Return an orthonormal basis of ``range(X)`` (2-norm), dropping dependent columns.

    ``method="mgs"`` works column by column with two-pass Gram-Schmidt; ``block``
    columns are first projected together against the finished basis.
    ``method="cholqr"`` uses CholeskyQR on a rank-revealing eigen decomposition
    of the Gram matrix, done twice.
    ``Q0`` is an optional orthonormal block the result is made orthogonal to
    (and which is not returned).
    """
    X = np.array(X, dtype=np.float64, copy=True, order="F")
    n, ncol = X.shape
    # Columns are scaled to unit length first, so ``drop_tol`` is relative.
    norms = np.linalg.norm(X, axis=0)
    keep = norms > 0
    X = X[:, keep] / norms[keep]
    ncol = X.shape[1]
    if method == "cholqr":
        return _cholqr(X, drop_tol, Q0)
    if method != "mgs":
        raise ValueError("method must be 'mgs' or 'cholqr'")
    block = max(1, int(block))
    Q = np.empty((n, min(n, ncol)), dtype=np.float64, order="F")
    r = 0
    base = Q0 if Q0 is not None else np.zeros((n, 0))
    for j0 in range(0, ncol, block):
        Xb = X[:, j0:j0 + block]
        if base.shape[1]:
            for _ in range(2):
                Xb -= base @ (base.T @ Xb)
        r0 = r
        if block > 1 and r:
            # Project the whole block on the finished basis twice (matrix-matrix
            # products); the columns then only need the vectors added inside
            # this block, unless most of a column cancels (see below).
            for _ in range(2):
                Xb -= Q[:, :r] @ (Q[:, :r].T @ Xb)
        for j in range(Xb.shape[1]):
            if r >= n:
                break
            x = Xb[:, j].copy()
            if block > 1:
                x, _, _, nrm = cgs2_column(Q[:, r0:r], x)
                if nrm < _FULL_REORTH:
                    # Little is left of the (unit) column: rounding errors from
                    # the block projection are no longer small relative to it,
                    # so orthogonalize against the whole basis again.
                    x, _, _, nrm = cgs2_column(Q[:, :r], x)
            else:
                x, _, _, nrm = cgs2_column(Q[:, :r], x)
            if nrm <= drop_tol:
                continue
            if base.shape[1]:
                x, _, _, nrm = cgs2_column(base, x)
                if nrm <= drop_tol:
                    continue
            Q[:, r] = x / nrm
            r += 1
    return Q[:, :r].copy()


def _cholqr(X: np.ndarray, drop_tol: float, Q0: Optional[np.ndarray]) -> np.ndarray:
    for _ in range(2):
        if Q0 is not None and Q0.shape[1]:
            X = X - Q0 @ (Q0.T @ X)
        G = X.T @ X
        G = 0.5 * (G + G.T)
        w, U = np.linalg.eigh(G)
        wmax = w[-1] if w.size else 0.0
        good = w > 100 * np.finfo(np.float64).eps * wmax
        X = (X @ U[:, good]) / np.sqrt(w[good])
    return np.ascontiguousarray(X)
