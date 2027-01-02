"""Lanczos for several probes at once, with one product of the block in each step."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from schurilu._operators import on_columns
from schurilu.krylov import LanczosResult


class _Basis:
    """The last `window` directions of every probe, and their images under the inverse of P."""

    def __init__(self, n, window, count, dtype, preconditioned):
        self.Q = np.empty((n, window, count), dtype=dtype, order="F")
        self.Z = np.empty_like(self.Q) if preconditioned else self.Q
        self.window, self.size = window, 0

    def add(self, Q, Z):
        if self.window:
            self.Q[:, self.size % self.window] = Q
            if self.Z is not self.Q:
                self.Z[:, self.size % self.window] = Z
            self.size += 1

    def coefficients(self, W, columns):
        k = min(self.size, self.window)
        C = np.zeros((k, W.shape[1]), dtype=W.dtype, order="F")
        for j in columns:
            C[:, j] = (W[:, j].conj() @ self.Z[:, :k, j]).conj()
        return C

    def subtract(self, W, C, columns):
        for j in columns:
            W[:, j] -= self.Q[:, :len(C), j] @ C[:, j].astype(W.dtype, copy=False)


def lanczos(plan, A, P, V, m, window) -> list[Optional[LanczosResult]]:
    """Run Lanczos from each column of V, for F^-1 A F^-* if P = F F*. None for a zero column."""
    n, count = V.shape
    m = min(m, plan.n)
    window = m if window is None else min(window, m)
    eps = np.finfo(plan.dtype).eps
    solve = None if P is None else on_columns(P, n, plan.dtype)

    def vectors(function, *args):
        # A process that runs out of memory for its rows ends the others too.
        return plan.local("Lanczos vectors", function, *args)

    def product(X):
        return plan.product(A, X, plan.dtype)

    def inverse(X):
        # P can overwrite its input, and it can communicate.
        X = vectors(lambda: X.copy(order="F"))
        return plan.local("preconditioning solve", solve, X)

    def apply(function, X, active):
        """The columns of function(X) for the active probes, zero for the others."""
        part = function(vectors(lambda: X[:, active]))

        def full():
            Y = np.zeros((n, count), dtype=plan.dtype, order="F")
            Y[:, active] = part
            return Y
        return vectors(full)

    def direction(W, active):
        """Normalize the columns of W. Returns Q, its image under the inverse of P, and lengths."""
        sizes = plan.column_norms(W)
        active = active & (sizes > 0.)
        scale = np.where(active, sizes, 1.)
        Q = vectors(lambda: np.asfortranarray((W / scale).astype(plan.dtype)))
        if solve is None:
            return Q, Q, np.where(active, sizes, 0.), active
        Z = apply(inverse, Q, active)
        metric = plan.forms(inverse, Q, Z, "P")
        if np.any(metric[active] <= 0.):
            raise ValueError("P must be positive definite")
        root = np.sqrt(np.where(active, metric, 1.))

        def scaled():
            return tuple(np.asfortranarray((X / root).astype(plan.dtype)) for X in (Q, Z))
        return *vectors(scaled), np.where(active, sizes * root, 0.), active

    basis = vectors(_Basis, n, window, count, plan.dtype, P is not None)
    Q, Z, first, active = direction(V, np.ones(count, dtype=bool))
    started = active
    with np.errstate(over="ignore", under="ignore"):
        weights = first**2
    if not np.all((weights > 0.) & np.isfinite(weights) | ~started):
        raise FloatingPointError("initial quadratic form is outside float64 range")
    d: list[list[float]] = [[] for _ in range(count)]
    e: list[list[float]] = [[] for _ in range(count)]
    before: Any = None
    beta = np.zeros(count)
    for step in range(m):
        if not np.any(active):
            break
        basis.add(Q, Z)
        W = apply(product, Z, active)
        alpha = plan.forms(product, Z, W, "A")
        for j in np.flatnonzero(active):
            d[j].append(alpha[j])
        if step + 1 == m:
            break

        def recurrence():
            W[:] -= Q * alpha
            if before is not None:
                W[:] -= before * beta
        vectors(recurrence)
        columns = np.flatnonzero(active)
        for _ in range(2 if window else 0):
            C = vectors(basis.coefficients, W, columns)
            if plan.rows is not None:
                C = plan.rows.sum(C)
            vectors(basis.subtract, W, C, columns)
        before, last = Q, beta
        Q, Z, beta, active = direction(W, active)
        active = active & (beta > eps * (np.abs(alpha) + last))
        Q[:, ~active] = 0.
        Z[:, ~active] = 0.
        for j in np.flatnonzero(active):
            e[j].append(beta[j])
    name = "python" if plan.rows is None else "mpi"
    return [LanczosResult(np.array(d[j]), np.array(e[j]), float(weights[j]),
                          "invariant_subspace" if len(d[j]) < m else
                          "dimension" if m == plan.n else "steps", window, name)
            if started[j] else None for j in range(count)]
