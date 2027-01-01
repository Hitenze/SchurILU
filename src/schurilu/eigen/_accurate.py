# SPDX-License-Identifier: LGPL-2.1-only
"""Residuals of sparse matrices in twice the working precision."""

from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
import scipy.sparse as sp

_SPLIT = 134217729.    # 2**27 + 1
_CHUNK = 1 << 20    # products at a time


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


class _Rows:
    """Row sums of the products of a real CSR matrix, as a tree of exact sums."""

    def __init__(self, A: sp.csr_matrix):
        self.A = A
        lengths = np.diff(A.indptr)
        self.rows = np.flatnonzero(lengths)
        lengths = lengths[self.rows]
        self.levels: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        while lengths.size and lengths.max() > 1:
            place = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
            keep = np.flatnonzero(place % 2 == 0)
            paired = np.flatnonzero(np.repeat(lengths, lengths)[keep] > place[keep] + 1)
            self.levels.append((keep, paired, keep[paired] + 1))
            lengths = (lengths + 1) // 2

    def add(self, high, low, X):
        """high + low += A X."""
        step = max(1, _CHUNK // max(self.A.nnz, 1))
        for k in range(0, X.shape[1], step):
            p, e = _two_product(self.A.data[:, None], X[self.A.indices, k:k+step])
            for keep, paired, right in self.levels:
                q, f = p[right], e[right]
                p, e = p[keep], e[keep]
                p[paired], t = _two_sum(p[paired], q)
                e[paired] += f + t
            columns = np.s_[self.rows, k:k+step]
            high[columns], t = _two_sum(high[columns], p)
            low[columns] += e + t


def _parts(A: Any) -> List[Tuple[complex, _Rows]]:
    if A.dtype.kind == "c":
        return [(1., _Rows(A.real.tocsr())), (1j, _Rows(A.imag.tocsr()))]
    return [(1., _Rows(A))]


class AccurateResidual:
    """A X - M X s for sparse A and M (identity without M) and one s per column."""

    def __init__(self, A: sp.csr_matrix, M: Any = None):
        self.A = _parts(A)
        self.M = _parts(sp.eye(A.shape[0], format="csr") if M is None else M)

    def __call__(self, X: np.ndarray, s: Any) -> np.ndarray:
        if X.ndim == 1:
            return self(X[:, None], s)[:, 0]
        s = np.broadcast_to(np.asarray(s, dtype=float), X.shape[1:])
        parts = [(1., X)] if X.dtype.kind == "f" else [(1., X.real), (1j, X.imag)]
        high, low = np.zeros((2, 2) + X.shape)    # each for real and imaginary part

        def add(matrix, factor, Y):
            for unit, rows in matrix:
                turn = factor * unit
                j = int(turn.imag != 0)
                rows.add(high[j], low[j], Y * (turn.imag if j else turn.real))

        for unit, Y in parts:
            add(self.A, complex(unit), Y)
            Ys, error = _two_product(Y, -s)
            add(self.M, complex(unit), Ys)
            add(self.M, complex(unit), error)
        total = high + low
        real = X.dtype.kind == "f" and all(unit == 1. for unit, _ in self.A + self.M)
        return total[0] if real else total[0] + 1j * total[1]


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
