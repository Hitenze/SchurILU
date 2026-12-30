# SPDX-License-Identifier: LGPL-2.1-only
"""The pencil ``(A, B)`` on the processes of one group, as ``B^{-1} A`` with the B inner product.

Vectors are the local row blocks of a :class:`RowDist`.  Products with ``A``
and ``B`` are distributed (:class:`DistCSR`).  Solves with ``B`` (generalized
problem) are done in one of two ways:

* ``"cheb"``: ``B^{-1} x`` by a Chebyshev interpolant of ``1/t`` on the
  spectrum of ``B`` (``B`` is diagonally scaled first, so for mass matrices
  the degree is small).  Only products with ``B``, so it stays distributed,
  as the EVSL paper suggests for parallel runs (section 2.1);
* ``"direct"``: the vector is gathered on the group's first process, solved
  with a sparse LU of ``B`` and scattered back.  Exact, but serial; used for
  a group of one process and when ``B`` is too ill-conditioned for ``"cheb"``.

Rational filters need solves with ``z B - A``; they always go the
``"direct"`` way (gather, serial filter, scatter).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from schurilu.distributed._messages import error_text
from schurilu.eigen._evsl._filter import ChebFilter, RatFilter
from schurilu.eigen._evsl._lsrat import LSRatFilter
from schurilu.eigen._evsl._mass import apply_series as cheb_apply_dist
from schurilu.eigen._evsl._ops import NEG_TOL, NotPositiveDefiniteError, Pencil, _factor_spd
from schurilu.eigen._params import component_maximum
from schurilu.eigen.mpi._evsl_comm import (DistCSR, RowDist, allmax, allsum, gcolnorms, gdot,
                                             quiet_wait, root_call, root_eigh)

EPS = np.finfo(np.float64).eps


def cheb_interp(fun, lo: float, hi: float, tol: float, max_deg: int) -> Tuple[np.ndarray, bool]:
    """Chebyshev coefficients of ``fun`` on ``[lo, hi]``, degree doubled until the tail is below ``tol``."""
    cc, dd = 0.5 * (hi + lo), 0.5 * (hi - lo)
    deg = 8
    while True:
        k = np.arange(deg + 1)
        th = (k + 0.5) * np.pi / (deg + 1)
        fx = fun(cc + dd * np.cos(th))
        c = 2.0 / (deg + 1) * np.cos(np.outer(k, th)) @ fx
        c[0] *= 0.5
        ok = abs(c[-1]) + abs(c[-2]) <= tol * abs(c[0])
        if ok or deg >= max_deg:
            return c, ok
        deg *= 2


def inverse_cheb(lo: float, hi: float, tol: float, max_deg: int) -> Optional[np.ndarray]:
    """Chebyshev coefficients of ``1/t`` on ``[lo, hi]`` (``0 < lo < hi``), or ``None`` if too long.

    Closed form: with ``t = c + d s``, ``1/t = (1 + 2 sum_k (-r)^k T_k(s)) / sqrt(c^2 - d^2)``,
    ``r = (c - sqrt(c^2 - d^2)) / d``.  The series is cut where the tail is below
    ``tol / hi`` (``tol`` relative to the smallest value of ``1/t``).
    """
    c, d = 0.5 * (hi + lo), 0.5 * (hi - lo)
    s = np.sqrt(c * c - d * d)
    r = (c - s) / d
    # tail after degree K: 2 r^(K+1) / ((1 - r) s) <= tol / hi
    target = tol * (1.0 - r) * s / (2.0 * hi)
    K = int(np.ceil(np.log(target) / np.log(r))) if r > 0 else 0
    K = max(K, 1)
    if K > max_deg:
        return None
    coef = 2.0 * (-r) ** np.arange(K + 1) / s
    coef[0] = 1.0 / s
    return coef


# Chebyshev B^{-1}: relative accuracy and the largest degree worth using.
BINV_TOL = 1e-14
BINV_MAX_DEG = 2000
# Fixed cost of one distributed product (Python call, messages), counted in
# matrix nonzeros: a product over p processes costs about nnz/p + OVERHEAD.
OVERHEAD = 20000


def _dense_ends(As: sp.csr_matrix, Bs: Optional[sp.csr_matrix]
                ) -> Tuple[Tuple[float, float], np.ndarray]:
    w, X = sla.eigh(As.toarray(), None if Bs is None else Bs.toarray())
    return (float(w[0]), float(w[-1])), X[:, [0, -1]]


def cheb_interval(bbounds: Tuple[float, float]) -> Tuple[float, float]:
    lo, hi = bbounds
    return 0.99 * lo, hi


def binv_degree(bbounds: Optional[Tuple[float, float]]) -> Optional[int]:
    """Degree of the Chebyshev ``B^{-1}`` for these bounds, or ``None`` if not usable."""
    if bbounds is None:
        return None
    lo, hi = cheb_interval(bbounds)
    if not (lo > 0 and hi > lo):
        return None
    c = inverse_cheb(lo, hi, BINV_TOL, BINV_MAX_DEG)
    return None if c is None else int(c.size - 1)


def plan_group(group: Any, As: sp.csr_matrix, Bs: Optional[sp.csr_matrix], rational: bool,
               bbounds: Optional[Tuple[float, float]], *,
               force_split: bool = False) -> Tuple[bool, str, Any]:
    """Decide how one group works: ``(distribute_rows, bsolve_mode, lu)``.

    Standard problem: the rows are always split over the group's processes.
    Generalized problem: the rows are split only when ``B^{-1}`` can be
    applied in a distributed way for less than a sparse LU solve on one
    process.  Per filter step the split costs
    ``(nnz(A) + K nnz(B)) / p + (K + 1) * OVERHEAD`` (Chebyshev ``B^{-1}`` of
    degree ``K``), one process ``nnz(A) + nnz(LU)``.  Otherwise, and always
    for rational filters, the group's first process does the group's work
    alone: the LU solves are serial, and gathering every vector to the first
    process for them costs more than splitting the rest saves.  Same answer
    on every process of the group.  ``lu`` is the LU of ``B`` on the group's
    first process (``None`` elsewhere or when not needed).
    ``force_split`` splits the rows whenever the Chebyshev ``B^{-1}`` is
    possible, whatever the cost model says (for testing that path).
    """
    g = group.Get_size()
    root = group.Get_rank() == 0
    nnzA = As.nnz
    if Bs is None:
        # Standard problem: always split.  Besides the products, every
        # Lanczos step orthogonalizes against the whole basis (O(n j) work),
        # which the split shares too; that pays even for a few thousand rows.
        # A rational filter is applied on the first process (vectors
        # gathered), but the orthogonalization is still shared.
        return g > 1, "none", None
    lu, nnzlu, err = None, 0, None
    if root:
        try:
            lu = _factor_spd(Bs)
            nnzlu = int(lu.L.nnz + lu.U.nnz)
        except Exception as exc:  # shared with the group before proceeding
            err = error_text(exc)
    if g > 1:
        quiet_wait(group)
        err, nnzlu = group.bcast((err, nnzlu), root=0)
    if err is not None:
        raise ValueError(err)
    if rational or g == 1:
        return False, "direct", lu
    K = binv_degree(bbounds)
    if K is None:
        return False, "direct", lu
    cost_cheb = (nnzA + K * Bs.nnz) / g + (K + 1) * OVERHEAD
    cost_direct = nnzA + nnzlu
    if force_split or cost_cheb < cost_direct:
        return True, "cheb", None
    return False, "direct", lu


class DPencil:
    """Group-distributed pencil.

    ``As``/``Bs`` are the full (scaled) matrices, present on every process;
    each process keeps only its row block for the products.  The full
    matrices are used on the group's first process for ``"direct"`` solves
    and rational filters.
    """

    dtype = np.dtype(np.float64)
    # Relative error of a polynomial or callback for B^{-1}.
    solve_error = 0.

    def __init__(self, As: sp.csr_matrix, Bs: Optional[sp.csr_matrix], comm: Any,
                 backend: str) -> None:
        self.comm = comm
        self.n = As.shape[0]
        self.dist = RowDist(comm, self.n)
        self.residual_scale: Optional[np.ndarray] = None
        self.backend = backend
        self.A = DistCSR(As, self.dist, backend)
        self._kpm_blocks = True
        self.B = None if Bs is None else DistCSR(Bs, self.dist, backend)
        self._As, self._Bs = As, Bs
        self._serial: Optional[Pencil] = None       # serial pencil on the group root
        self.shift_solver: Any = None
        self._lu: Any = None
        self.bsolve_mode = "none"
        self._binv: Any = None                      # (coefficients, cc, dd)
        self.matvecs = 0
        self.solves = 0

    # -- setup ------------------------------------------------------------------
    @property
    def generalized(self) -> bool:
        return self.B is not None

    @property
    def nloc(self) -> int:
        return self.dist.nloc

    def serial(self) -> Pencil:
        """Serial pencil of the full matrices (group root only)."""
        if self._serial is None:
            self._serial = Pencil(self._As, self._Bs, self.backend)
            self._serial.shift_solver = self.shift_solver
        return self._serial

    def setup_bsolve(self, mode: str, bbounds: Optional[Tuple[float, float]] = None,
                     lu: Any = None) -> str:
        """Set how ``B^{-1}`` is applied (``mode`` from :func:`plan_group`); returns it.

        ``lu`` is the sparse LU of ``B`` on this communicator's first process,
        when the caller has it already.
        """
        if self.B is None:
            self.bsolve_mode = "none"
            return "none"
        if mode == "cheb":
            assert bbounds is not None
            lo, hi = cheb_interval(bbounds)
            self._binv = (inverse_cheb(lo, hi, BINV_TOL, BINV_MAX_DEG),
                          0.5 * (hi + lo), 0.5 * (hi - lo))
            self.bsolve_mode = "cheb"
            return "cheb"
        if self.comm.Get_rank() == 0:
            self._lu = lu if lu is not None else _factor_spd(self._Bs)
        self.bsolve_mode = "direct"
        return "direct"

    @property
    def binv_degree(self) -> int:
        return 0 if self._binv is None else int(self._binv[0].size - 1)

    # -- operators --------------------------------------------------------------
    def bmul(self, X: np.ndarray) -> np.ndarray:
        return X if self.B is None else self.B @ X

    def bsolve(self, X: np.ndarray) -> np.ndarray:
        if self.B is None:
            return X
        self.solves += 1
        if self.bsolve_mode == "cheb":
            c, cc, dd = self._binv
            return cheb_apply_dist(self.B, c, cc, dd, X)
        return self._root_apply(X, lambda F: self._lu.solve(F))

    def op(self, X: np.ndarray) -> np.ndarray:
        """``B^{-1} A X``."""
        self.matvecs += 1
        return self.bsolve(self.A @ X)

    def _root_apply(self, X: np.ndarray, fun) -> np.ndarray:
        """Gather ``X`` on the group root, apply ``fun`` there, scatter the result."""
        if self.comm.Get_size() == 1:
            return np.asarray(fun(np.asarray(X)), dtype=np.float64)
        F = self.dist.gather_root(X)
        Y = root_call(self.comm, lambda: fun(F))
        return self.dist.scatter_root(Y, X.shape[1:])

    def dot(self, X: np.ndarray, Y: np.ndarray) -> Any:
        return gdot(self.comm, X, Y)

    def sqrt_bnorm(self, xBx: float, x: np.ndarray, Bx: np.ndarray) -> float:
        """``sqrt(x^T B x)`` (``xBx`` already global); a clearly negative value
        raises as in the sequential :func:`schurilu.eigen._evsl._ops.bnorm_from`.
        ``xBx`` is the same on every process, so all of them take the same branch."""
        xBx = float(xBx)
        if xBx >= 0.0:
            return float(np.sqrt(xBx))
        nx, nb = np.sqrt(allsum(self.comm, np.array([x @ x, Bx @ Bx])))
        if xBx < -NEG_TOL * float(nx) * float(nb):
            raise NotPositiveDefiniteError(
                f"B (the matrix M) is not positive definite: x^T B x = {xBx:.3g} < 0")
        return 0.0

    def bnorm(self, x: np.ndarray) -> float:
        Bx = self.bmul(x)
        return self.sqrt_bnorm(self.dot(x, Bx), x, Bx)

    def colnorms(self, R: np.ndarray) -> np.ndarray:
        if self.residual_scale is not None:
            R = R * self.residual_scale[:, None]
        return gcolnorms(self.comm, R)

    def peak(self, x: np.ndarray) -> float:
        return float(allmax(self.comm, component_maximum(x)))

    def eigh(self, G: np.ndarray, H: Optional[np.ndarray] = None) -> Any:
        """Small dense eigenproblem, solved on the first process and broadcast."""
        return root_eigh(self.comm, G, H)

    def eigh_tridiagonal(self, d: np.ndarray, e: np.ndarray, eigvals_only: bool = False) -> Any:
        return root_eigh(self.comm, None, tridiag=(d, e), eigvals_only=eigvals_only)

    def apply_filter(self, f: Any, X: np.ndarray) -> np.ndarray:
        return filter_apply(f, self, X)

    def dense_ends(self) -> Tuple[Tuple[float, float], np.ndarray]:
        """Both extreme eigenpairs by a dense solve on the first process (small n only)."""
        out = root_call(self.comm, lambda: _dense_ends(self._As, self._Bs))
        out = self.comm.bcast(out, root=0) if self.comm.Get_size() > 1 else out
        assert out is not None
        return out[0], self.dist.local(out[1])

    def random(self, rng: np.random.Generator, k: Optional[int] = None) -> np.ndarray:
        """Local rows of a Gaussian vector/block drawn in full, so it does not depend on the layout."""
        full = rng.standard_normal(self.n if k is None else (self.n, k))
        return self.dist.local(full)


def filter_apply(f: Any, dp: DPencil, X: np.ndarray) -> np.ndarray:
    """``f(B^{-1} A) X`` for a polynomial or rational filter."""
    if isinstance(f, (RatFilter, LSRatFilter)):
        def run(F):
            sp_ = dp.serial()
            out = f.apply(sp_, F)
            return out
        dp.solves += len(f.poles) * f.pw
        return dp._root_apply(X, run)
    if not isinstance(f, ChebFilter):
        raise TypeError(f"unknown filter {type(f).__name__}")
    cc, dd, mu = f.cc, f.dd, f.mu
    w0 = X
    y = mu[0] * w0
    if mu.size == 1:
        return y
    w1 = (dp.op(w0) - cc * w0) / dd
    y = y + mu[1] * w1
    for j in range(2, mu.size):
        w2 = 2.0 / dd * (dp.op(w1) - cc * w1) - w0
        y += mu[j] * w2
        w0, w1 = w1, w2
    return y
