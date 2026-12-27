# SPDX-License-Identifier: LGPL-2.1-only
"""Default tolerances give the same distributed answers in any units of A and M."""

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI  # noqa: E402

from schurilu.distributed import RowLayout, RowOperator  # noqa: E402
from schurilu.eigen import mpi  # noqa: E402
from tests.eigen.test_scaling import check, problem  # noqa: E402

COMM = MPI.COMM_WORLD


@pytest.mark.parametrize("scale", [(1e-250, 1.), (1e-9, 1.), (1e9, 1.), (1e250, 1.), (1., 1e6)])
@pytest.mark.parametrize("kind", ["standard", "generalized", "complex"])
def test_answers_do_not_depend_on_units(kind, scale):
    A, M, w = problem(kind)
    s, t = scale
    if M is None and t != 1.:
        pytest.skip("no mass matrix")
    f = s / t
    A = (s * A).tocsr()
    M = None if M is None else (t * M).tocsr()
    a, b = .5 * (w[9] + w[10]) * f, .5 * (w[19] + w[20]) * f
    layout = RowLayout.from_global_size(A.shape[0])
    op = RowOperator.from_local_matrix(layout, A[layout.rows])
    mass = None if M is None else RowOperator.from_local_matrix(layout, M[layout.rows])
    hermitian = kind == "complex"
    check(mpi.near(A, 5, 0., M=M, hermitian=hermitian), w[:5], f)
    check(mpi.extreme(op, 3, M=mass, maxiter=1000), w[:3], f)
    check(mpi.extreme(op, 3, M=mass, which="LA", maxiter=1000), w[-3:], f)
    for method in ("PLanN", "PSI", "RLanR"):
        check(mpi.evsl(A, M, a, b, method, 2, hermitian=hermitian), w[10:20], f)
    if M is None:
        check(mpi.evsl(op, None, a, b, "PSI", 1, hermitian=hermitian), w[10:20], f)
        check(mpi.eigs(op, 3, which="LR"), w[-3:], f)
    if not hermitian:
        check(mpi.schurcheb(A, M, 0., a, neig=12, ndom=4), w[:10], f)
