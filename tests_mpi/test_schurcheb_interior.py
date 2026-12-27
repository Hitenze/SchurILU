# SPDX-License-Identifier: LGPL-2.1-only
"""Parallel SchurCheb on spectra that the interface vectors alone cannot reach."""

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI  # noqa: E402

from schurilu.distributed import RowLayout  # noqa: E402
from schurilu.eigen.mpi import schurcheb  # noqa: E402
from tests.eigen.test_schurcheb_interior import CASES, mass  # noqa: E402

COMM = MPI.COMM_WORLD
NCOLS = [d for d in range(1, COMM.size + 1) if COMM.size % d == 0]


@pytest.mark.parametrize("ncol", NCOLS)
@pytest.mark.parametrize("generalized", [False, True])
@pytest.mark.parametrize("name", CASES)
def test_every_eigenvalue_is_found(name, generalized, ncol):
    make, b, neig, options = CASES[name]
    A = make()
    M = mass(A) if generalized else None
    w = sla.eigh(A.toarray(), None if M is None else M.toarray(), eigvals_only=True)
    r = schurcheb(A, M, 0., b, neig=neig, ncol=ncol, **options)
    want = w[w <= b]
    assert len(r.eigenvalues) == len(want)
    np.testing.assert_allclose(r.eigenvalues, want, rtol=0, atol=1e-10 * abs(w).max())
    V = r.eigenvectors
    MV = V if M is None else M @ V
    np.testing.assert_allclose(V.T @ MV, np.eye(len(want)), atol=1e-10)
    assert np.linalg.norm(A @ V - MV * r.eigenvalues, axis=0).max() < 1e-5


@pytest.mark.parametrize("solver", ["lu", "ilu"])
def test_local_rows(solver):
    make, b, neig, _ = CASES["two paths"]
    A = make()
    M = mass(A)
    w = sla.eigh(A.toarray(), M.toarray(), eigvals_only=True)
    layout = RowLayout.from_global_size(A.shape[0])
    r = schurcheb(A[layout.rows], M[layout.rows], 0., b, neig=neig, layout=layout,
                  interior_solver=solver)
    np.testing.assert_allclose(r.eigenvalues, w[w <= b], atol=1e-10)
