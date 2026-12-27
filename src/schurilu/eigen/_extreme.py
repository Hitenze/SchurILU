"""Public extreme eigenpairs for symmetric and Hermitian operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from ._params import as_symmetric_csr, check_int, check_nonneg, check_tol, residual_limits
from ._lobpcg import choose_method, lobpcg
from ._result import EigResult
from .linalg import trlan
from .linalg._trlanczos import _vector


class ExtremeResult(EigResult):
    """Extreme eigenpairs ordered from the requested end of the spectrum."""

    @property
    def converged(self) -> bool:
        return self.info["converged"]

    @property
    def nconv(self) -> int:
        return self.info["nconv"]

    @property
    def matvecs(self) -> int:
        return self.info["matvecs"]

    @property
    def restarts(self) -> int:
        return self.info["restarts"]


@dataclass(frozen=True)
class _Options:
    k: int
    which: str
    tol: Optional[float]
    m: int
    maxiter: int
    seed: int
    tr_factor: float
    check_multiplicity: bool
    allow_dense: bool


def _options(n, k, which, method, tol, m, maxiter, seed, tr_factor,
             check_multiplicity, allow_dense) -> _Options:
    if method != "trlan":
        raise ValueError("expected method='trlan'")
    if which not in ("LA", "SA"):
        raise ValueError("which must be 'SA' or 'LA'")
    k = check_int(k, "k", 1)
    if k > n:
        raise ValueError("k cannot exceed the number of rows")
    for value, name in ((check_multiplicity, "check_multiplicity"), (allow_dense, "allow_dense")):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean")
    maxiter = check_int(maxiter, "maxiter", 1)
    tol = check_tol(tol)
    seed = check_int(seed, "seed")
    tr_factor = check_nonneg(tr_factor, "tr_factor")
    if tr_factor > 1.:
        raise ValueError("tr_factor must be in [0, 1]")
    if m is None:
        # Even a small operator may forbid explicit materialization. A scalar
        # needs one product and is handled directly by the driver.
        m = n if k == n else min(n - 1, max(2 * k, min(20, n // 2)))
    else:
        m = min(n, check_int(m, "m", 1))
    if n > 1 and (m == n or k == n) and not allow_dense:
        raise ValueError("k == n or m >= n requires allow_dense=True")
    if k == n:
        m = n
    return _Options(k, which, tol, m, maxiter, seed, tr_factor,
                    bool(check_multiplicity), bool(allow_dense))


def _check_operator(A):
    if getattr(A, "is_symmetric", None) is not None and not A.is_symmetric:
        raise ValueError("an extreme eigenproblem requires a symmetric operator")
    dt = np.dtype(A.dtype)
    if dt.kind == "f" and dt.itemsize < 8:
        raise TypeError("rebuild the operator in float64 for symmetric eigenproblems")
    if dt.kind not in "bifu":
        raise TypeError("trlan requires a real operator")


def _serial_operator(A: Any):
    if getattr(A, "layout", None) is not None:
        raise TypeError("a row-distributed operator requires eigen.mpi.extreme")
    if sp.issparse(A) or isinstance(A, (np.ndarray, list, tuple)):
        explicit = as_symmetric_csr(A)
        return explicit.shape[0], explicit.__matmul__
    if not hasattr(A, "shape") or not hasattr(A, "dtype"):
        raise TypeError("supply a matrix or an operator with shape and dtype")
    if len(A.shape) != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("A must be square and nonempty")
    _check_operator(A)
    apply = getattr(A, "matvec", None)
    if not callable(apply):
        apply = getattr(A, "__matmul__", None)
    if not callable(apply):
        raise TypeError("A must provide matvec or @")
    return check_int(A.shape[0], "n", 1), apply


def _run(apply: Callable, n: int, opts: _Options, v0, space=None):
    k = opts.k
    budget = opts.maxiter * opts.m
    if n == 1:
        V = np.ones((1 if space is None else space.nloc, 1))
        Av = _vector(apply(V[:, 0].copy()), len(V), "matvec result")
        if space is None:
            w = Av
        else:
            w = np.array([space.comm.allreduce(float(Av[0]) if Av.size else 0.)])
        tol = float(residual_limits(w, 0.)[0]) if opts.tol is None else opts.tol
        return w, V, np.zeros(1), dict(method="scalar", which=opts.which, tol=tol,
                                       converged=True, nconv=1, restarts=0, matvecs=1,
                                       budget=budget, reason="converged", dense=False,
                                       multiplicity="full_basis")

    result = trlan(apply, n, k, which=opts.which, m=opts.m, maxiter=opts.maxiter,
                   tr_factor=opts.tr_factor, tol=opts.tol, v0=v0,
                   check_multiplicity=opts.check_multiplicity,
                   rng=np.random.default_rng(opts.seed), space=space)
    w, V = result.eigenvalues, result.eigenvectors
    products = result.matvecs
    residuals = result.residuals
    if residuals is not None:
        multiplicity = "independent_search"
    elif opts.m == n:
        multiplicity = "full_basis"
    elif opts.check_multiplicity and (k > 1 or v0 is not None) and not result.converged:
        multiplicity = "unverified"
    else:
        multiplicity = "residual_only"
    if residuals is None and products + len(w) <= budget:
        norm = la.norm if space is None else space.norm
        residuals = np.empty(len(w))
        for j, value in enumerate(w):
            Av = _vector(apply(V[:, j].copy()), len(V), "matvec result")
            residuals[j] = norm(Av - value * V[:, j])
            products += 1

    limit = opts.tol if opts.tol is not None else residual_limits(w, result.size)
    nconv = int(np.count_nonzero(residuals <= limit)) if residuals is not None else 0
    converged = result.converged and nconv == k
    if converged:
        reason = "converged"
    elif residuals is None:
        reason = "verification_budget"
    elif not result.converged:
        reason = "iteration_limit"
    else:
        reason = "residual_check"
    info = dict(method="trlan", which=opts.which, tol=result.tol, dense=opts.m == n,
                m=opts.m, seed=opts.seed, matvecs=products, budget=budget,
                restarts=result.restarts, converged=converged, nconv=nconv,
                ritz_converged=result.nconv, multiplicity=multiplicity, reason=reason)
    return w, V, residuals, info


def extreme(A: Any, k: int, *, which: str = "SA", method: str = "auto",
            M: Any = None, preconditioner: Any = None, constraints: Any = None,
            tol: Optional[float] = None, m: Optional[int] = None, maxiter: int = 100,
            v0: Any = None, seed: int = 0, tr_factor: float = 0.25,
            check_multiplicity: bool = True, allow_dense: bool = False) -> ExtremeResult:
    """Find the `k` smallest (`SA`) or largest (`LA`) Hermitian eigenpairs.

    Auto selects TRLan for a real standard problem with a single start.
    Generalized, complex, constrained, preconditioned or block-started
    problems use LOBPCG. M is an SPD mass matrix, preconditioner applies
    an approximate inverse and constraints span a subspace to exclude.
    Use float64 or complex128 products for a matrix-free operator.
    By default a pair converges when `‖A x - λ M x‖` is at most
    `1e-8 |λ| ‖M x‖`, or `1e-12 ‖A‖ ‖x‖` close to zero, with ‖A‖ estimated from
    the products of the search. Positive tol is an absolute residual
    tolerance in the original units. A zero tolerance selects float64 machine
    epsilon. `info["tol"]` holds the largest limit in use.
    TRLan uses up to `maxiter * m` products including direct residual checks.
    If no budget remains to check all candidates, `residuals` is None and
    `converged` is false. Always inspect the result before using the pairs.
    Asking for the full spectrum or a TRLan cycle spanning all n directions
    requires explicit permission via `allow_dense=True`. LOBPCG uses maxiter
    for the number of subspace updates. It never assembles a matrix-free A.
    """
    method = choose_method(A, method, M, preconditioner, constraints, v0)
    if method == "lobpcg":
        return ExtremeResult(*lobpcg(A, k, which=which, M=M, preconditioner=preconditioner,
                                     constraints=constraints, tol=tol, m=m, maxiter=maxiter,
                                     v0=v0, seed=seed, tr_factor=tr_factor,
                                     check_multiplicity=check_multiplicity, allow_dense=allow_dense))
    n, apply = _serial_operator(A)
    opts = _options(n, k, which, method, tol, m, maxiter, seed, tr_factor,
                    check_multiplicity, allow_dense)
    if v0 is not None and n == 1 and not np.any(_vector(v0, n, "v0")):
        raise ValueError("v0 must be nonzero")
    return ExtremeResult(*_run(apply, n, opts, v0))
