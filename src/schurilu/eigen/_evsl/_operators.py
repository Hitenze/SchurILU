# SPDX-License-Identifier: LGPL-2.1-only
"""Pencils given by operators instead of matrices, and solves with ``B`` without a factorization.

EVSL lets a user replace every matrix by a function: the products with ``A``
and ``B`` (``SetAMatvec`` / ``SetBMatvec``), the solve with ``B``
(``SetBSol``) and the solve with a factor of ``B`` used for start vectors
(``SetLTSol``).  Its generalized drivers by default solve with ``B`` through
a polynomial approximation of ``1/t`` on the spectrum of ``B``, so that no
factorization of ``B`` is needed.  This module gives the same choices:

* :class:`OperatorPencil` -- the pencil ``(A, B)`` where ``A`` and ``B`` may be
  sparse matrices, :class:`scipy.sparse.linalg.LinearOperator` objects or
  functions, and the solve with ``B`` is ``"lu"`` (sparse LU), ``"poly"``
  (polynomial) or a user function;
* :class:`PolyFunction` -- ``x -> f(B) x`` for ``f(t) = 1/t`` or ``t^{-1/2}`` by
  Chebyshev interpolation of ``f`` on ``[lmin(B), lmax(B)]`` (any smooth ``f``
  on an interval away from 0 is approximated to the requested accuracy by its
  Chebyshev interpolant, see L. N. Trefethen, *Approximation Theory and
  Approximation Practice*, SIAM 2013, chapters 3 and 8).

With an approximate ``B^{-1}`` the filtered operator is slightly perturbed,
but every eigenpair is still extracted by a Rayleigh-Ritz step on the exact
``(A, B)`` and accepted on its exact residual, so the accuracy of the
returned pairs does not depend on the polynomial's accuracy; a poor
approximation only costs convergence speed.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import backend as _backend
from schurilu._operator_checks import real_product
from schurilu._operators import takes_blocks
from schurilu.eigen._evsl._mass import PROBE_TOL, check_probe, factor_probe
from schurilu.eigen._evsl._ops import Pencil, _factor_spd
from schurilu.eigen._hermitian import complex_output
from schurilu.eigen._params import as_symmetric_csr, check_operator_metadata

from schurilu.eigen._kernels import cheb_apply

__all__ = ["OperatorPencil", "PolyFunction", "as_operator"]

Operand = Union[sp.spmatrix, np.ndarray, LinearOperator, Callable[[np.ndarray], np.ndarray]]


def _real_output(y: Any, name: str) -> np.ndarray:
    return real_product(y, name)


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

    def _rmatvec(self, x: np.ndarray) -> np.ndarray:
        return real_product(self.op.rmatvec(x.ravel().copy()), self.name, (x.size,),
                            allow_column=True)


def as_operator(X: Any, n: Optional[int], name: str) -> Any:
    """``X`` as float64 CSR (sparse or dense input) or as a ``LinearOperator``.

    A plain function ``x -> X x`` needs the size ``n``.  The result is a
    sparse matrix whenever possible, so the compiled kernels can be used.
    """
    if X is None:
        return None
    if sp.issparse(X) or isinstance(X, (np.ndarray, list, tuple)):
        return as_symmetric_csr(X, name)
    if getattr(X, "layout", None) is not None:
        raise TypeError(f"{name} is distributed. Use the MPI solver")
    check_operator_metadata(X, name)
    if hasattr(X, "shape") and not isinstance(X, LinearOperator):
        mv = getattr(X, "matvec", getattr(X, "__matmul__", None))
        if callable(mv):
            X = LinearOperator(X.shape, matvec=mv, matmat=getattr(X, "matmat", None),
                               rmatvec=getattr(X, "rmatvec", None), dtype=np.float64)
    if isinstance(X, LinearOperator):
        if X.shape[0] != X.shape[1]:
            raise ValueError(f"{name} must be square, got shape {X.shape}")
        if X.shape[0] == 0:
            raise ValueError(f"{name} must be nonempty")
        return X if isinstance(X, _RealOperator) else _RealOperator(X, name)
    if callable(X):
        if n is None:
            raise ValueError(f"{name} is a function: give the problem size n")
        if n < 1:
            raise ValueError("n must be positive")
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


def _dense(X: Any, n: int) -> np.ndarray:
    if sp.issparse(X):
        return X.toarray()
    return np.asarray(X @ np.eye(n))


class PolyFunction:
    """``x -> f(B) x`` with ``f(t) = 1/t`` (``kind="inv"``) or ``t^{-1/2}`` (``kind="isqrt"``).

    ``f`` is replaced by its Chebyshev interpolant on ``[lmin, lmax]``, the
    spectrum of the SPD matrix ``B`` (estimated by Lanczos when not given).
    The degree is the smallest one whose largest relative error
    ``|p(t) - f(t)| / f(t)`` on ``[lmin, lmax]`` is at most ``tol``, capped at
    ``max_deg`` (EVSL's generalized drivers use ``tol = 1e-6`` and at most
    degree 200).  ``err`` is the error reached.
    """

    def __init__(self, B: Any, kind: str = "inv", *, tol: float = 1e-6, max_deg: int = 200,
                 bounds: Optional[tuple] = None, rng: Optional[np.random.Generator] = None,
                 backend: Optional[str] = None):
        if kind not in ("inv", "isqrt"):
            raise ValueError("kind must be 'inv' or 'isqrt'")
        n = B.shape[0]
        self.B = as_operator(B, n, "B")
        self.kind = kind
        self.backend = _backend._resolve(backend) if sp.issparse(self.B) else "python"
        if bounds is None:
            from schurilu.eigen._evsl._dos import lanczos_bounds

            rng = rng if rng is not None else np.random.default_rng(0)
            lo, hi = lanczos_bounds(OperatorPencil(self.B, backend=self.backend), lanm=50,
                                    maxit=200, tol=1e-10, rng=rng)
        else:
            lo, hi = (float(t) for t in bounds)
        if kind == "isqrt" and hi > 0 and -1e-3 * hi < lo <= 1e-8 * hi:
            # The lower bound of an ill-conditioned B is lost in its own error margin.
            lo = 1e-8 * hi
        if not hi > 0 or not lo > 0:
            raise ValueError(f"B must be positive definite; its spectrum estimate is [{lo:g}, {hi:g}]")
        if hi <= lo:
            hi = lo * (1.0 + 1e-12) + 1e-300
        self.lmin, self.lmax = float(lo), float(hi)
        self.cc, self.dd = 0.5 * (hi + lo), 0.5 * (hi - lo)
        f = (lambda t: 1.0 / t) if kind == "inv" else (lambda t: t ** -0.5)
        ts = self.cc + self.dd * np.cos(np.linspace(0.0, np.pi, 2001))
        fs = f(ts)
        self.c: Any = None
        self.err = np.inf
        for deg in range(1, int(max_deg) + 1):
            k = np.arange(deg + 1)
            th = (k + 0.5) * np.pi / (deg + 1)                # Chebyshev points, first kind
            c = 2.0 / (deg + 1) * np.cos(np.outer(k, th)) @ f(self.cc + self.dd * np.cos(th))
            c[0] *= 0.5
            p = np.cos(np.outer(np.arccos(np.clip((ts - self.cc) / self.dd, -1, 1)), k)) @ c
            err = float(np.max(np.abs(p - fs) / fs))
            if err < self.err:
                self.c, self.err = c, err
            if err <= tol:
                break
        self.deg = int(self.c.size - 1)
        self.applies = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.applies += 1
        return cheb_apply(self.B, self.c, self.cc, self.dd, np.asarray(x, dtype=np.float64),
                          self.backend)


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
                 rng: Optional[np.random.Generator] = None, backend: Optional[str] = None):
        if n is None:
            for X in (A, B):
                if X is not None and hasattr(X, "shape"):
                    n = int(X.shape[0])
                    break
        self.A = as_operator(A, n, "A")
        self.n = int(self.A.shape[0])
        self.B = as_operator(B, self.n, "B")
        if self.B is not None and self.B.shape != self.A.shape:
            raise ValueError(f"B has shape {self.B.shape}, A has shape {self.A.shape}")
        sparse = sp.issparse(self.A) and (self.B is None or sp.issparse(self.B))
        self.matrix_free = not sparse
        self._kpm_blocks = (not callable(bsolve) and all(
            sp.issparse(X) or getattr(X, "blocks", False)
            for X in (self.A, self.B) if X is not None))
        # The compiled kernels need CSR matrices; operators run in Python.
        self.backend = _backend._resolve(backend) if sparse else "python"
        self.matvecs = 0
        self.solves = 0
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
                raise ValueError("bsolve='lu' needs B as a matrix; use bsolve='poly' or a function")
            lu = _factor_spd(self.B)
            self._lu = lu
            self._solve = lu.solve
            self.bsolve_kind = "lu"
        elif isinstance(bsolve, str) and bsolve == "poly":
            p = PolyFunction(self.B, "inv", tol=self._poly_tol, max_deg=self._poly_deg,
                             rng=self._rng, backend=self.backend)
            self.bpoly = p
            self._solve = p
            self.bsolve_kind = "poly"
        elif callable(bsolve):
            self._solve = _columnwise(bsolve)
            self.bsolve_kind = "user"
        else:
            raise ValueError("bsolve must be 'lu', 'poly' or a function x -> B^{-1} x")
        if not (self._bsqrt_spec is None or self._bsqrt_spec == "poly" or callable(self._bsqrt_spec)):
            raise ValueError("bsqrt must be None, 'poly' or a function x -> W x with W W^T = B^{-1}")

    def op(self, x: np.ndarray) -> np.ndarray:
        """``B^{-1} A x`` (``A x`` for the standard problem)."""
        self.matvecs += 1
        y = self.A @ x
        if self._solve is None:
            return y
        self.solves += 1
        return self._solve(y)

    def bsolve(self, x: np.ndarray) -> np.ndarray:
        if self._solve is None:
            return x
        self.solves += 1
        return self._solve(x)

    @property
    def inv_sqrt(self) -> Optional[Callable]:
        """``W`` with ``W W^T = B^{-1}``, for Lanczos DOS start vectors (``None`` if ``B = I``)."""
        if self.B is None:
            return None
        if self._inv_sqrt is None:
            spec = self._bsqrt_spec
            if callable(spec):
                self._inv_sqrt = _columnwise(spec)
            else:
                p = PolyFunction(self.B, "isqrt", tol=min(self._poly_tol, 1e-10),
                                 max_deg=max(self._poly_deg, 500), rng=self._rng,
                                 backend=self.backend)
                if p.err > PROBE_TOL and self._lu is not None and spec is None:
                    self._inv_sqrt = factor_probe(self.B, self._lu)
                if self._inv_sqrt is None:
                    check_probe(p.err)
                    self._inv_sqrt = p
        return self._inv_sqrt

    def dense(self) -> tuple:
        """``(A, B)`` as dense arrays (``B`` is ``None`` for the standard problem); small n only."""
        return _dense(self.A, self.n), (None if self.B is None else _dense(self.B, self.n))
