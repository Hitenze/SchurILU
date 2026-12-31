"""Analytic fixed-support differentials of geometric FSAI and AFN."""
from __future__ import annotations

import numpy as np

from ._afn import AFN, _gather_blocks
from ._fsai import _batches, _blocks, _complete, _normalize
from ._nystrom import _checked, _rhs, _same, _sum
from ._triangular import _Lower


def _row_derivatives(R, dR, mask, size=None):
    """If g = R^-1 e / sqrt(e.T R^-1 e), differentiate at fixed indices."""
    R = _complete(R, mask)
    dR = _complete(dR, mask, derivative=True)
    g = _normalize(R, size)
    h = np.linalg.solve(R, dR @ g[:, :, None])[:, :, 0]
    dg = .5*(h[:, -1:]/g[:, -1:])*g - h
    if not np.isfinite(dg).all():
        raise FloatingPointError("nonfinite derivative of inverse factor rows")
    return dg


class SparseFactorDerivative:
    """Apply dP, including landmark and residual terms for AFN."""

    accepts_blocks = True

    def __init__(self, P, name, axis):
        K, rows = P.kernel, P.layout
        self._P, self.layout, self.shape, self.dtype = P, rows, P.shape, P.dtype
        _same(rows, (name, axis), "inverse factor derivative")
        if name not in K.derivative_names or name in ("x", "y", "xy"):
            raise ValueError("expected a kernel parameter derivative")
        dK = K.derivative(name, axis=axis)
        self._trace = 0.
        low_rank = isinstance(P, AFN)
        if low_rank:
            ids = P.landmarks
            block = dK.block(ids, ids, include_noise=True)
            E = self._E = P._cross(dK)

            def coupling():
                # Z = E D^-1. U Z.T + Z U.T differentiates the low-rank
                # correction without differentiating a particular Cholesky basis.
                D = block.astype(float)
                Z = P._tri(P._V.T, True).T.copy()
                return D, Z, E - .5*(Z @ D), float(np.trace(P._tri(P._tri(D), True)))
            self._D, self._Z, self._U, self._trace = _checked(rows, "AFN derivative", coupling)
        drows = _checked(rows, "factor derivative storage", np.zeros, P.pattern.indices.shape)
        for active, ids, valid in _batches(P.pattern, P.batch_size, P.rank if low_rank else 0):
            R, size = P._neighborhoods(ids, valid, active)
            dR = _blocks(dK, ids, 0.)
            U = _gather_blocks(rows, self._U, ids) if low_rank else None
            Z = _gather_blocks(rows, self._Z, ids) if low_rank else None

            def compute():
                if U is not None and Z is not None:
                    part = U @ Z.swapaxes(1, 2)
                    dR[...] -= part + part.swapaxes(1, 2)
                if len(active):
                    drows[active] = _row_derivatives(R, dR, valid, size)
            _checked(rows, "factor derivative rows", compute)
        self._dG = _Lower(P.pattern, drows, halo=P._G.halo, derivative=True)
        partial = _checked(rows, "log determinant derivative",
                           lambda: np.sum(self._dG.diagonal / P._G.diagonal))
        self._trace -= 2.*float(_sum(rows, partial))
        if not np.isfinite(self._trace):
            raise FloatingPointError("nonfinite log determinant derivative")

    def logdet_derivative(self) -> float:
        """Analytic tr(P^-1 dP) including any landmark block."""
        return self._trace

    def _residual(self, X):
        # S = G^-1 G^-T, so dS = -G^-1 dG S - S dG.T G^-T.
        G, dG = self._P._G, self._dG
        q = G.substitute(X, transpose=True)
        z = G.substitute(q)
        left = dG.multiply(z)
        right = G.substitute(dG.multiply(q, True), True)
        return G.substitute(_checked(self.layout, "inverse factor derivative",
                                     lambda: -(left + right)))

    def __matmul__(self, B):
        P = self._P
        b, dtype, X = _rhs(self.layout, P._G.nloc, B, P.dtype, "derivative")
        if isinstance(P, AFN):
            x, y = P._split(X)
            e, z, u = (P._project(V, y) for V in (self._E, self._Z, self._U))
            rest = self._residual(y)

            def total():
                out = self._E @ x + self._U @ z + self._Z @ u + rest
                out[P._local] = (self._D @ x + e)[P._index]
                return out
        else:
            rest = self._residual(X)

            def total():
                return rest

        def finish():
            out = np.asarray(total(), dtype=dtype)
            if not np.isfinite(out).all():
                raise FloatingPointError("inverse factor derivative overflowed")
            return out if b.ndim == 2 else out[:, 0]
        return _checked(self.layout, "inverse factor derivative product", finish)
