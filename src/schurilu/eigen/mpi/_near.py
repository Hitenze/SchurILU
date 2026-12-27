# SPDX-License-Identifier: LGPL-2.1-only
"""Row-distributed shift-invert iteration with root or collective solves."""

from __future__ import annotations

from typing import Any, Optional, Union

from schurilu.eigen._near import _near, _near_options, _warn_near
from schurilu.eigen._result import EigResult
from schurilu.eigen._shift import ShiftSolver
from schurilu.eigen.mpi._evsl_comm import root_call
from schurilu.eigen.mpi._inputs import collective_hermitian, explicit_rows, input_layout, row_pencil
from schurilu.eigen.mpi._row_result import RowEigResult


class _RootShift:
    """Gather only the RHS of each shifted solve, then scatter the solution."""

    def __init__(self, A, M, root):
        self.A, self.M, self.root, self.layout = A, M, root, A.layout

    def mass(self, X):
        return X if self.M is None else self.M @ X

    def prepare(self, poles):
        if self.layout.rank == 0:
            self.root.prepare(poles)

    def solve(self, z, b):
        full = self.layout.gather(b)
        x = root_call(self.layout.comm, lambda: self.root.solve(z, full))
        return self.layout.scatter(x)

    def report(self):
        r = self.root.report() if self.layout.rank == 0 else None
        return dict(self.layout.comm.bcast(r, root=0), application="root")


def near(A: Any, k: int, sigma: float, *, M: Any = None, comm: Any = None,
         solve_shift: Any = None, shift_tol: float = 1e-8, tol: Optional[float] = None,
         m: Optional[int] = None, maxiter: int = 100, seed: int = 0, v0: Any = None,
         check_multiplicity: bool = True, eigvecs: bool = True,
         hermitian: bool = False) -> Union[EigResult, RowEigResult]:
    """Find k eigenpairs nearest sigma. See schurilu.eigen.near.

    For row operators, solve_shift(z, rhs) is collective and receives and
    returns local rows. v0 is also distributed. A RowEigResult retains only
    local vector rows. With explicit input, rank zero supplies the matrices
    and v0, solves shifted systems and distributes their results. The final
    eigenvectors in this mode are replicated.
    """
    world, layout = input_layout(A, comm)
    hermitian = collective_hermitian(world, hermitian)
    rows = layout is not None
    root: Any
    if layout is not None:
        A, M = row_pencil(A, M, layout, hermitian=hermitian)
        layout.require_same(v0 is not None, "v0 presence")
        root = None
    else:
        A, M, root = explicit_rows(A, M, world, hermitian=hermitian)
        layout = A.layout
        if world.bcast(v0 is not None, root=0):
            v0 = layout.scatter(v0)
        else:
            v0 = None

    options = layout.checked("near options", _near_options, layout.n, k, sigma, m, tol,
                             shift_tol, maxiter, seed, check_multiplicity, eigvecs)
    layout.require_same(options, "near options")
    solver: Any
    if rows:
        solver = layout.checked("row shifted solver", ShiftSolver, A, M, solve_shift,
                                shift_tol, layout)
    else:
        local = root_call(world, lambda: ShiftSolver(root[0], root[1], solve_shift, shift_tol))
        solver = _RootShift(A, M, local)

    values, vectors, residuals, info = _near(solver, options, v0)
    info["nprocs"] = layout.size
    info["row_distributed"] = rows
    if rows:
        info["shift_solver"]["application"] = "collective"
        _warn_near(info)
        return RowEigResult(values, vectors, residuals, info, layout)
    if vectors is not None:
        vectors = layout.allgather(vectors)
    _warn_near(info)
    return EigResult(values, vectors, residuals, info)
