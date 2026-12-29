# SPDX-License-Identifier: LGPL-2.1-only
"""Interval ends and one-point spectra with full, local-row and grouped input."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

pytest.importorskip("mpi4py")
from mpi4py import MPI  # noqa: E402

from schurilu.distributed import RowLayout, RowOperator  # noqa: E402
from schurilu.eigen import mpi  # noqa: E402
from tests.eigen.test_interval_edges import METHODS, pencil, penalty_problem  # noqa: E402

COMM = MPI.COMM_WORLD


@pytest.mark.parametrize("method", METHODS)
def test_one_point_and_end_values(method):
    n = 14
    for k, d in enumerate((np.full(n, -3.), np.zeros(n), np.r_[np.ones(n - 2), 2., 5.])):
        A, M = pencil(d, k == 0, k == 2)
        a, b = d.min(), d.min() + 1.
        want = d[d <= b]
        for options in (dict(nslices=1), dict(nslices=3, ngroups=min(3, COMM.size)),
                        dict(nslices=3, hermitian=True)):
            r = mpi.evsl(A, M, a, b, method, **options)
            np.testing.assert_allclose(r.eigenvalues, want, atol=1e-10)


def test_local_rows():
    layout = RowLayout.from_global_size(14)
    for d in (np.full(14, 2.), np.r_[np.ones(12), 2., 5.]):
        A, _ = pencil(d, False, True)
        op = RowOperator.from_local_matrix(layout, A[layout.rows])
        for method in ("PLanN", "PLanR", "PSI"):
            r = mpi.evsl(op, None, d.min(), d.min() + 1., method, 2)
            np.testing.assert_allclose(r.eigenvalues, d[d <= 2.], atol=1e-10)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("mass", [False, True])
def test_large_entries_do_not_widen_the_interval(local, mass):
    A, (first, second) = penalty_problem()
    M = sp.eye(A.shape[0], format="csr") if mass else None
    solve = None
    if local:
        rows = RowLayout.from_global_size(A.shape[0])
        whole, B = A, sp.eye(A.shape[0], format="csc")

        def solve(z, b):
            return rows.local(spsolve((whole - z*B).tocsc(), rows.allgather(b)))

        A, M = (None if X is None else RowOperator.from_local_matrix(rows, X[rows.rows])
                for X in (A, M))
    r = mpi.evsl(A, M, -.01, .5*(first + second), method="RLanR", solve_shift=solve)
    np.testing.assert_allclose(r.eigenvalues, np.full(5, first), atol=.02, rtol=0.)
