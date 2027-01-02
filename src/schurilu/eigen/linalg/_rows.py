# SPDX-License-Identifier: LGPL-2.1-only
"""Vectors of TRLan that are distributed by rows over MPI processes."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.linalg import norm

from ._orth import REORTH_TOL


class RowSpace:
    """Global sums for the inner products, small dense problems on rank 0 for all ranks.

    The random vectors do not depend on how the rows are split.
    """

    def __init__(self, rows, seed: int) -> None:
        self.rows, self.comm, self.nloc = rows, rows.comm, rows.nloc
        self.checked = rows.checked
        self._bits = np.random.PCG64(seed).advance(rows.start)
        self._rng = np.random.Generator(self._bits)

    def _sum_and_norm(self, dots, x):
        """Sum the coefficients and compute the norm of x in the same reduction."""
        local = float(norm(x, check_finite=False)) if x.size else 0.    # SciPy 1.6 rejects size 0
        square, limits = local * local, np.finfo(float)
        safe = local == 0. or limits.tiny <= square <= .5 * limits.max / self.comm.size
        sums = np.concatenate([dots, [square if safe else 0., float(not safe)]])
        total = np.empty_like(sums)
        self.comm.Allreduce(sums, total)
        length = np.sqrt(total[-2]) if total[-1] == 0. else np.hypot.reduce(
            self.comm.allgather(local))
        return total[:-2], float(length)

    def norm(self, v: np.ndarray) -> float:
        return self._sum_and_norm((), v)[1]

    def orth(self, Q: np.ndarray, x: np.ndarray):
        """The passes of cgs2_column. Each reduction takes the norm after a pass and the
        coefficients of the next one, and Pythagoras gives the last norm."""
        h, first = self._sum_and_norm(Q.T @ x, x)
        if not Q.shape[1]:
            return x, h, first, first
        x -= Q @ h
        more, length = self._sum_and_norm(Q.T @ x, x)
        before = first
        for _ in range(4):
            if not length < REORTH_TOL * before:
                break
            x -= Q @ more
            h = h + more
            change = float(norm(more, check_finite=False))
            if change < np.sqrt(1. - REORTH_TOL**2) * length:
                length *= float(np.sqrt(1. - (change / length)**2))
                break
            before = length
            more, length = self._sum_and_norm(Q.T @ x, x)
        return x, h, first, length

    def eigh(self, T: np.ndarray):
        return self.comm.bcast(self.rows.checked(
            "projected eigenproblem", lambda: tuple(np.linalg.eigh(T)) if self.comm.rank == 0
            else None))

    def random(self) -> np.ndarray:
        x = self._rng.random(self.nloc)
        self._bits.advance(self.rows.n - self.nloc)
        return x

    def dense(self, matvec: Callable[[np.ndarray], np.ndarray], n: int) -> np.ndarray:
        S = np.empty((self.nloc, n))
        for j in range(n):
            e = np.zeros(self.nloc)
            if self.rows.start <= j < self.rows.stop:
                e[j - self.rows.start] = 1.
            S[:, j] = matvec(e)
        S = self.rows.allgather(S)
        return .5 * S + .5 * S.T

    def local_rows(self, U: np.ndarray) -> np.ndarray:
        return U[self.rows.rows]
