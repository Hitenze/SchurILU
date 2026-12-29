# SPDX-License-Identifier: LGPL-2.1-only
"""Double-precision Hermitian inputs shared by shift and interval methods."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu._operators import scale_power2, takes_blocks
from schurilu.eigen._params import (SYM_TOL, as_symmetric_csr, check_int, check_operator_metadata,
                                   check_spd, component_maximum)


def hermitian_mode(value):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError("hermitian must be a boolean")
    return bool(value)


def complex_output(value, name, n):
    x = np.asarray(value)
    if x.dtype.kind not in "iufc" or x.shape not in ((n,), (n, 1)):
        raise ValueError(f"{name} must be a numeric vector of length {n}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")
    return np.array(x.ravel(), dtype=np.complex128, copy=True)


class _HermitianOperator(LinearOperator):
    """Detach each product before another column can reuse its buffer."""

    def __init__(self, op, n, name):
        self.name = name
        apply = getattr(op, "matvec", None)
        self.apply: Callable = apply if apply is not None else (op if callable(op) else op.__matmul__)
        self.block: Optional[Callable] = getattr(op, "matmat", None)
        if isinstance(op, LinearOperator) and not takes_blocks(op, inverse=False):
            self.block = None
        dtype = getattr(op, "dtype", None)
        self.real = dtype is not None and np.dtype(dtype).kind != "c"
        super().__init__(np.dtype(np.complex128), (n, n))

    def _one(self, x):
        return complex_output(self.apply(x.ravel().copy()), self.name, self.shape[0])

    def _matvec(self, x):
        if self.real and np.iscomplexobj(x):
            return self._one(x.real) + 1j * self._one(x.imag)
        return self._one(x)

    def _matmat(self, X):
        if self.block is not None and X.shape[1]:
            if self.real and np.iscomplexobj(X):
                return self._block(X.real) + 1j * self._block(X.imag)
            return self._block(X)
        out = np.empty(X.shape, dtype=np.complex128)
        for j in range(X.shape[1]):
            out[:, j] = self._matvec(X[:, j])
        return out

    def _block(self, X):
        assert self.block is not None
        y = np.asarray(self.block(X.copy()))
        if y.dtype.kind not in "iufc" or y.shape != X.shape or not np.isfinite(y).all():
            raise ValueError(f"{self.name} must return a finite numeric block of shape {X.shape}")
        return np.array(y, dtype=np.complex128, copy=True)

    def _rmatvec(self, x):
        return self._matvec(x)


def _operator(op, n, name):
    if getattr(op, "layout", None) is not None:
        raise TypeError("use the MPI eigenproblem interface for row operators")
    if sp.issparse(op) or isinstance(op, (np.ndarray, list, tuple)):
        matrix = as_symmetric_csr(op, name, hermitian=True)
        if n is not None and matrix.shape[0] != n:
            raise ValueError(f"{name} must be square and match n={n}")
        return matrix
    if not (callable(op) or hasattr(op, "matvec") or hasattr(op, "__matmul__")):
        raise TypeError(f"{name} must be an explicit matrix or a linear operator")
    check_operator_metadata(op, name)
    shape = getattr(op, "shape", None)
    if n is None and shape is not None:
        n = check_int(shape[0], "n", 1)
    if n is None or (shape is not None and tuple(shape) != (n, n)):
        raise ValueError(f"{name} must be square, supply n for a plain callback")
    return _HermitianOperator(op, n, name)


def check_products(A, M, layout=None):
    """Reject obvious adjoint or mass errors on two independent probe vectors.

    Explicit inputs are already checked entry by entry. A short test cannot
    certify arbitrary operators, which remain a contract with the caller.
    Serial operators with a real dtype get real probes.
    """
    for name, op in (("A", A), ("M", M)):
        if op is None or sp.issparse(op):
            continue
        n = op.shape[0]
        if not n:
            raise ValueError("Hermitian eigenproblems require a nonempty matrix")
        columns = min(n, 2)

        def draw(seed):
            if layout is None:
                return np.random.default_rng(seed).random((n, columns)) - .5
            return layout.random(seed, columns) - .5

        real = layout is None and np.dtype(op.dtype).kind == "f"
        X = draw(3413) if real else draw(3413) + 1j * draw(3414)
        Y = op @ X
        peak = component_maximum(Y)
        if layout is not None:
            peak = layout.max(peak)
        if 0. < peak < np.inf:
            Y = scale_power2(Y, -int(np.frexp(peak)[1]))
        if layout is None:
            G = X.conj().T @ Y
            scale = np.linalg.norm(X) * np.linalg.norm(Y)
        else:
            G = layout.dot(X, Y)
            scale = layout.norm(X) * layout.norm(Y)
        if not np.isfinite(G).all() or np.linalg.norm(G - G.conj().T) > SYM_TOL * scale:
            raise ValueError(f"{name} failed the {'symmetric' if real else 'Hermitian'} product check")
        if name == "M" and np.min(np.linalg.eigvalsh((G + G.conj().T) / 2)) <= 0:
            raise ValueError(f"M must be {'symmetric' if real else 'Hermitian'} positive definite")


def hermitian_pencil(A, M, n=None):
    if n is not None:
        n = check_int(n, "n", 1)
    A = _operator(A, n, "A")
    if M is not None:
        M = _operator(M, A.shape[0], "M")
        if sp.issparse(M):
            check_spd(M)
    check_products(A, M)
    return A, M
