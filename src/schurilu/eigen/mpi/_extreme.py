"""Extreme eigenpairs of a row-distributed Hermitian operator."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from schurilu.distributed import as_row_operator
from schurilu.eigen._extreme import _check_operator, _options, _run
from schurilu.eigen._lobpcg import choose_method, lobpcg
from schurilu.eigen.linalg._trlanczos import _vector

from ._row_result import RowEigResult
from ._schurcheb_linalg import DistSpace


def extreme(A: Any, k: int, *, which: str = "SA", method: str = "auto",
            M: Any = None, preconditioner: Any = None, constraints: Any = None,
            tol: Optional[float] = None, m: Optional[int] = None, maxiter: int = 100,
            v0: Any = None, seed: int = 0, tr_factor: float = 0.25,
            check_multiplicity: bool = True, allow_dense: bool = False,
            comm: Any = None) -> RowEigResult:
    """Collectively solve for extreme pairs with Krylov vectors stored by rows.

    `A` must have a `RowLayout`. Pass local rows of `v0`, including an empty
    vector on ranks without rows, or pass None everywhere. All other options
    must agree across ranks. For LOBPCG, supply a row-distributed mass
    matrix M and local rows of constraints. The explicit dense TRLan path
    replicates the matrix.
    """
    op = as_row_operator(A, comm=comm)
    rows = op.layout
    method = rows.checked("extreme method", choose_method, A, method, M, preconditioner,
                          constraints, v0)
    rows.require_same(method, "extreme method")
    if method == "lobpcg":
        w, V, residuals, info = lobpcg(
            A, k, which=which, M=M, preconditioner=preconditioner, constraints=constraints,
            tol=tol, m=m, maxiter=maxiter, v0=v0, seed=seed, tr_factor=tr_factor,
            check_multiplicity=check_multiplicity, allow_dense=allow_dense, rows=rows)
        return RowEigResult(w, V, residuals, info, rows)
    rows.checked("extreme operator", _check_operator, A)
    opts = rows.checked("extreme options", _options, rows.n, k, which, method, tol, m,
                        maxiter, seed, tr_factor, check_multiplicity, allow_dense)
    rows.require_same((opts, v0 is None), "extreme options")
    if v0 is not None:
        v0 = rows.checked("starting vector", _vector, v0, rows.nloc, "v0")
        scale = rows.max(np.max(np.abs(v0), initial=0.))
        if not scale:
            raise ValueError("v0 must be nonzero")
        np.ldexp(v0, -np.frexp(scale)[1], out=v0)

    bitgen = np.random.PCG64(opts.seed).advance(rows.start)
    rng = np.random.Generator(bitgen)

    def rand():
        # Consume exactly one global vector per restart, independent of
        # where the caller split its rows and whether this rank owns any.
        x = rng.random(rows.nloc)
        bitgen.advance(rows.n - rows.nloc)
        return x

    space = DistSpace(rows.comm, rows.nloc, rand)
    w, V, residuals, info = _run(lambda x: op.matvec(x.copy()), rows.n, opts, v0, space)
    return RowEigResult(w, V, residuals, info, rows)
