"""Analytic fixed-support differentials of geometric FSAI and AFN."""
from __future__ import annotations

import numpy as np

from ._afn import AFN, _gather_blocks
from ._fsai import _batches, _blocks, _complete, _normalize
from ._nystrom import _checked, _rhs, _same, _sum
from ._triangular import _Lower


def _row_derivatives(R, dR, mask):
    """If g = R^-1 e / sqrt(e.T R^-1 e), differentiate at fixed indices."""
    R = _complete(R, mask)
    dR = _complete(dR, mask, derivative=True)
    g = _normalize(R)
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
        if isinstance(P, AFN):
            ids = P.landmarks
            self._D = dK.block(ids, ids, include_noise=True).astype(float)
            self._E = P._cross(dK)
            # Z = E D^-1. U Z.T + Z U.T differentiates the low-rank
            # correction without differentiating a particular Cholesky basis.
            self._Z = P._tri(P._V.T, True).T.copy()
            self._U = self._E - .5 * (self._Z @ self._D)
            self._trace = float(np.trace(P._tri(P._tri(self._D), True)))
        drows = _checked(rows, "factor derivative storage", np.zeros, P.pattern.indices.shape)
        for active, local_ids, valid in _batches(P.pattern, P.batch_size):
            R = P._neighborhoods(local_ids, valid, active)
            dR = _blocks(dK, local_ids, 0.)
            if isinstance(P, AFN):
                U = _gather_blocks(rows, self._U, local_ids)
                Z = _gather_blocks(rows, self._Z, local_ids)
                part = _checked(rows, "Schur derivative", lambda: U @ Z.swapaxes(1, 2))
                dR -= part + part.swapaxes(1, 2)

            def compute():
                if len(active):
                    drows[active] = _row_derivatives(R, dR, valid)
            _checked(rows, "factor derivative rows", compute)
        self._dG = _Lower(P.pattern, drows, halo=P._G.halo, derivative=True)
        partial = np.sum(self._dG.diagonal / P._G.diagonal)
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
        return -G.substitute(dG.multiply(z) + G.substitute(dG.multiply(q, True), True))

    def __matmul__(self, B):
        P = self._P
        b, dtype = _rhs(self.layout, P._G.nloc, B, P.dtype)
        X = (b if b.ndim == 2 else b[:, None]).astype(np.result_type(dtype, float))
        if isinstance(P, AFN):
            x, y = P._split(X)
            top = self._D @ x + P._project(self._E, y)
            result = (self._E @ x + self._U @ P._project(self._Z, y)
                      + self._Z @ P._project(self._U, y) + self._residual(y))
            result[P._local] = top[P._index]
        else:
            result = self._residual(X)

        def finish():
            out = np.asarray(result, dtype=dtype)
            if not np.isfinite(out).all():
                raise FloatingPointError("inverse factor derivative overflowed")
            return out if b.ndim == 2 else out[:, 0]
        return _checked(self.layout, "inverse factor derivative product", finish)
