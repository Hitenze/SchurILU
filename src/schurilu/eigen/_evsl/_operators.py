# SPDX-License-Identifier: LGPL-2.1-only
"""Real pencils given by matrices, operators or functions.

The solve with ``B`` is a sparse LU, a polynomial in ``B`` or a user function,
as in EVSL (``SetAMatvec``, ``SetBMatvec``, ``SetBSol`` and ``SetLTSol``).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu._operator_checks import real_product
from schurilu._operators import block_product, takes_blocks
from schurilu.eigen._evsl._dos import bounds_or_point
from schurilu.eigen._evsl._mass import (PROBE_TOL, apply_series, check_probe, factor_probe,
                                        interpolate_power, positive_bounds)
from schurilu.eigen._evsl._ops import Pencil, _factor_spd
from schurilu.eigen._hermitian import complex_output
from schurilu.eigen._params import as_symmetric_csr, check_int, check_operator_metadata
from schurilu.krylov._vectors import require_serial

Operand = Union[sp.spmatrix, np.ndarray, LinearOperator, Callable[[np.ndarray], np.ndarray]]


class _RealOperator(LinearOperator):
    """Validate products even if a user operator declares a real dtype."""

    def __init__(self, op: LinearOperator, name: str) -> None:
        self.op, self.name = op, name
        self.blocks = takes_blocks(op, inverse=False)
        super().__init__(np.dtype(np.float64), op.shape)

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        return real_product(self.op.matvec(x.ravel().copy()), self.name, (x.size,),
                            allow_column=True)

    def _matmat(self, x: np.ndarray) -> np.ndarray:
        if self.blocks and x.shape[1]:
            return real_product(self.op.matmat(x.copy()), self.name, x.shape)
        # Snapshot before the next matvec. SciPy's default loop stacks views
        # after the last call, which aliases a reused result buffer.
        out = np.empty(x.shape, dtype=np.float64)
        for j in range(x.shape[1]):
            out[:, j] = self._matvec(x[:, j])
        return out


def as_operator(X: Any, n: Optional[int], name: str) -> Any:
    """``X`` as float64 CSR (sparse or dense input) or as a ``LinearOperator``.

    A plain function ``x -> X x`` needs the size ``n``.
    """
    if X is None or getattr(X, "checked", False):
        return X
    if sp.issparse(X) or isinstance(X, (np.ndarray, list, tuple)):
        X = as_symmetric_csr(X, name)
        if n is not None and X.shape[0] != n:
            raise ValueError(f"{name} has shape {X.shape}, expected ({n}, {n})")
        return X
    require_serial("use a serial operator", **{name: X})
    check_operator_metadata(X, name)
    if hasattr(X, "shape") and not isinstance(X, LinearOperator):
        mv = getattr(X, "matvec", getattr(X, "__matmul__", None))
        if callable(mv):
            X = LinearOperator(X.shape, matvec=mv, matmat=block_product(X),
                               dtype=np.float64)
    if isinstance(X, LinearOperator):
        if len(X.shape) != 2 or X.shape[0] != X.shape[1]:
            raise ValueError(f"{name} must be square, got shape {X.shape}")
        if X.shape[0] == 0:
            raise ValueError(f"{name} must be nonempty")
        if n is not None and X.shape[0] != n:
            raise ValueError(f"{name} has shape {X.shape}, expected ({n}, {n})")
        return X if isinstance(X, _RealOperator) else _RealOperator(X, name)
    if callable(X):
        if n is None:
            raise ValueError(f"{name} is a function, give the problem size n")
        n = check_int(n, "n", 1)
        f = X

        def apply(x: np.ndarray) -> np.ndarray:
            return real_product(f(x.ravel().copy()), name, (x.size,), allow_column=True)

        return LinearOperator((n, n), matvec=apply, dtype=np.float64)
    raise TypeError(f"{name} must be a sparse matrix, an array, a LinearOperator or a "
                    f"function x -> {name} x, got {type(X).__name__}")


def _columnwise(f: Callable[[np.ndarray], np.ndarray], *,
                hermitian: bool = False) -> Callable[[np.ndarray], np.ndarray]:
    """Apply a user function written for vectors to a vector or to each column of a block."""

    def column(v: np.ndarray) -> np.ndarray:
        if hermitian:
            return complex_output(f(v.copy()), "callback", v.size)
        return real_product(f(v.copy()), "callback returned value", (v.size,), allow_column=True)

    def g(x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            return column(x)
        out = np.empty_like(x, dtype=np.complex128 if hermitian else np.float64)
        for j in range(x.shape[1]):
            out[:, j] = column(x[:, j])
        return out

    return g


class PolyFunction:
    """``x -> B^exponent x`` by a Chebyshev interpolant on the spectrum of the SPD ``B``.

    ``err`` is the largest relative error of the polynomial, which can exceed
    ``tol`` at degree ``max_deg``.
    """

    def __init__(self, B: Any, exponent: float, *, tol: float, max_deg: int,
                 rng: np.random.Generator, pencil: Any = None):
        ends = bounds_or_point((pencil or OperatorPencil)(B), lanm=100, rng=rng)
        lo, hi = positive_bounds(ends, exponent)
        self.B = B
        self.c, self.cc, self.dd, self.err = interpolate_power(lo, hi, exponent, tol, max_deg,
                                                               strict=False)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return apply_series(self.B, self.c, self.cc, self.dd, x)


class OperatorPencil(Pencil):
    """The pencil ``(A, B)`` with operator inputs and a choice of solves with ``B``.

    ``A``, ``B``: sparse matrices, arrays, ``LinearOperator`` objects or
    functions ``x -> A x`` (then ``n`` is required).  ``B=None`` is the
    standard problem.

    ``bsolve``: how to apply ``B^{-1}``: ``"lu"`` (sparse LU, needs a matrix
    ``B``), ``"poly"`` (Chebyshev polynomial in ``B``, needs only products
    with ``B``) or a function ``x -> B^{-1} x``.

    ``bsqrt``: an operator ``W`` with ``W W^T = B^{-1}`` (for example
    ``B^{-1/2}`` or ``L^{-T}`` from ``B = L L^T``), used for the start vectors
    of the Lanczos density of states: a function, ``"poly"`` (a polynomial for
    ``B^{-1/2}``, built on first use) or ``None``, which replaces an inaccurate
    polynomial by the factors of ``B`` when there are any.
    """

    def __init__(self, A: Operand, B: Optional[Operand] = None, *, n: Optional[int] = None,
                 bsolve: Union[str, Callable, None] = "lu", bsqrt: Union[str, Callable, None] = None,
                 poly_tol: float = 1e-6, poly_deg: int = 200,
                 rng: Optional[np.random.Generator] = None):
        shape = getattr(B, "shape", None)
        if n is None and shape is not None and not hasattr(A, "shape"):
            n = int(shape[0])
        self.A = as_operator(A, n, "A")
        self.n = int(self.A.shape[0])
        self.B = as_operator(B, self.n, "M")
        sparse = sp.issparse(self.A) and (self.B is None or sp.issparse(self.B))
        self.matrix_free = not sparse
        self.blocks = (not callable(bsolve) and all(
            sp.issparse(X) or getattr(X, "blocks", False)
            for X in (self.A, self.B) if X is not None))
        self._lu = None
        self._rng = rng if rng is not None else np.random.default_rng(0)
        self._poly_tol, self._poly_deg = float(poly_tol), int(poly_deg)
        self._bsqrt_spec = bsqrt
        self._inv_sqrt: Optional[Callable] = None
        self.bsolve_kind = "none"
        self._solve: Optional[Callable] = None
        if self.B is None:
            return
        if bsolve is None or (isinstance(bsolve, str) and bsolve == "lu"):
            if not sp.issparse(self.B):
                raise ValueError("bsolve='lu' needs M as a matrix, use bsolve='poly' or a function")
            lu = _factor_spd(self.B)
            self._lu = lu
            self._solve = lu.solve
            self.bsolve_kind = "lu"
        elif isinstance(bsolve, str) and bsolve == "poly":
            p = PolyFunction(self.B, -1., tol=self._poly_tol, max_deg=self._poly_deg,
                             rng=self._rng, pencil=type(self))
            if p.err > self._poly_tol:
                raise ValueError(f"mass polynomial error {p.err:.3g} exceeds bsolve_tol="
                                 f"{self._poly_tol:g} at bsolve_deg={self._poly_deg}, "
                                 "increase the degree or supply a callback")
            self._solve = p
            self.solve_error = p.err
            self.bsolve_kind = "poly"
        elif callable(bsolve):
            self._solve = _columnwise(bsolve)
            self.bsolve_kind = "user"
        else:
            raise ValueError("bsolve must be 'lu', 'poly' or a function x -> M^{-1} x")
        if not (self._bsqrt_spec is None or self._bsqrt_spec == "poly" or callable(self._bsqrt_spec)):
            raise ValueError("bsqrt must be None, 'poly' or a function x -> W x with W W^T = M^{-1}")

    def op(self, x: np.ndarray) -> np.ndarray:
        """``B^{-1} A x`` (``A x`` for the standard problem)."""
        self.matvecs += 1
        y = self.A @ x
        return y if self.B is None else self.solve(y)

    def solve(self, x: np.ndarray) -> np.ndarray:
        assert self._solve is not None
        self.solves += 1
        return self._solve(x)

    @property
    def inv_sqrt(self) -> Optional[Callable]:
        """``W`` with ``W W^T = B^{-1}``, for the density probes (``None`` if ``B = I``)."""
        if self.B is None:
            return None
        if self._inv_sqrt is None:
            spec = self._bsqrt_spec
            if callable(spec):
                self._inv_sqrt = _columnwise(spec)
            else:
                p = PolyFunction(self.B, -.5, tol=min(self._poly_tol, 1e-10),
                                 max_deg=max(self._poly_deg, 500), rng=self._rng, pencil=type(self))
                if p.err > PROBE_TOL and self._lu is not None and spec is None:
                    self._inv_sqrt = factor_probe(self.B, self._lu)
                if self._inv_sqrt is None:
                    check_probe(p.err)
                    self._inv_sqrt, self.rough_sqrt = p, p.err > PROBE_TOL
        return self._inv_sqrt
