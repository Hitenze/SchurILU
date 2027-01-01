# SPDX-License-Identifier: LGPL-2.1-only
"""Residuals of sparse matrices in twice the working precision."""

from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
import scipy.sparse as sp

_SPLIT = 134217729.    # 2**27 + 1


def _two_product(a, b):
    """a*b rounded and the rounding error (Dekker)."""
    p = a * b
    t = _SPLIT * a
    ah = t - (t - a)
    t = _SPLIT * b
    bh = t - (t - b)
    al, bl = a - ah, b - bh
    return p, ((ah*bh - p) + ah*bl + al*bh) + al*bl


def _two_sum(a, b):
    """a+b rounded and the rounding error (Knuth)."""
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def _sizes(X):
    """Largest component of each row."""
    return np.maximum(np.abs(X.real), np.abs(X.imag)).max(1)


def _split(x, top, bits):
    """Two parts with this many bits each below the power of two in top, and the rest."""
    parts = []
    for _ in range(2):
        grid = np.ldexp(1.5, top - bits + 52)
        if x.dtype.kind == "c":
            grid = grid * (1 + 1j)
        part = (x + grid) - grid
        parts.append(part)
        x, top = x - part, top - bits
    return parts + [x]


class _Product:
    """Products in twice the precision.

    Parts with few bits have exact products and sums (Ozaki, Ogita, Oishi and Rump).
    """

    def __init__(self, A: sp.csr_matrix):
        self.diagonal = A.diagonal()
        A = (A - sp.diags(self.diagonal)).tocsr()
        A.eliminate_zeros()
        self.A, self.lengths = A, np.diff(A.indptr)
        self.rows = np.flatnonzero(self.lengths)
        self.bits = int((52 - np.log2(max(self.lengths.max(), 1))) / 2)

    def _matrix(self, data):
        return sp.csr_matrix((data, self.A.indices, self.A.indptr), self.A.shape)

    def add(self, high, low, X):
        """high + low += A X."""
        d = self.diagonal[:, None]
        for c, unit in ((d.real, 1.), (d.imag, 1j)) if d.dtype.kind == "c" else ((d, 1.),):
            p, e = _two_product(X, c)
            high, t = _two_sum(high, unit * p)
            low = low + (unit * e + t)
        if self.rows.size:
            # Move the size of the rows of X into A, so that only sizes of products count.
            sizes = np.frexp(_sizes(X))[1]
            X = X * np.ldexp(1., -sizes)[:, None]
            data = self.A.data * np.ldexp(1., sizes)[self.A.indices]
            top = np.frexp(np.maximum.reduceat(_sizes(data[:, None]),
                                               self.A.indptr[self.rows]))[1]
            a1, a2, a3 = _split(data, np.repeat(top, self.lengths[self.rows]), self.bits)
            x1, x2, x3 = _split(X, 0, self.bits)
            A1, A2 = self._matrix(a1), self._matrix(a2)
            for p in (A1 @ x1, A1 @ x2, A2 @ x1):
                high, t = _two_sum(high, p)
                low = low + t
            low = low + (A1 @ x3 + A2 @ (x2 + x3) + self._matrix(a3) @ X)
        return high, low


class AccurateResidual:
    """A X - M X s for sparse A and M (identity without M) and one s per column."""

    def __init__(self, A: sp.csr_matrix, M: Any = None):
        self.A, self.M = _Product(A), None if M is None else _Product(M)

    def __call__(self, X: np.ndarray, s: Any) -> np.ndarray:
        if X.ndim == 1:
            return self(X[:, None], s)[:, 0]
        X = np.ascontiguousarray(X)
        high, low = _two_product(X, -np.broadcast_to(np.asarray(s, dtype=float), X.shape[1:]))
        if self.M is not None:
            zero = np.zeros_like(high)
            high, low = self.M.add(zero, self.M.add(zero, zero, low)[0], high)
        return np.add(*self.A.add(high, low, X))


def shifted(A: sp.csr_matrix, M: Any, sigma: float) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    """A - sigma M and its rounding error."""
    if M is None:
        M = sp.eye(A.shape[0], format="csr")
    P, E = M.copy(), M.copy()
    if M.dtype.kind == "c":
        P.data = sigma * M.data
        E.data = _two_product(M.data.real, sigma)[1] + 1j * _two_product(M.data.imag, sigma)[1]
    else:
        P.data, E.data = _two_product(M.data, sigma)
    S = A - P
    back = S - A    # as in _two_sum, entry by entry
    return S, (A - (S - back)) - (P + back) - E
