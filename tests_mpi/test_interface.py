# SPDX-License-Identifier: LGPL-2.1-only
"""Exercise both interval drivers on all participating ranks."""

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen

pytest.importorskip("mpi4py")
from mpi4py import MPI


def test_distributed_interval_and_mass():
    comm = MPI.COMM_WORLD
    A = sp.diags([2., 6., 12., 20.], format="csr")
    M = sp.diags([2., 3., 4., 5.], format="csr")
    r = eigen.mpi.solve(A, (1.5, 3.5), M=M, comm=comm, nslices=2,
                        ngroups=min(comm.size, 2))
    np.testing.assert_allclose(r.eigenvalues, [2., 3.])
    v = r.eigenvectors
    np.testing.assert_allclose(v.T @ (M @ v), np.eye(2), atol=1e-10)
    np.testing.assert_allclose(r.residuals, 0., atol=1e-10)


def test_schur_interval_on_all_ranks():
    A = sp.csr_matrix([[2., -1.], [-1., 2.]])
    r = eigen.mpi.solve(A, (0., 1.), solver="schurcheb", neig=1,
                        partition=([0, 1], [0, 1]), nnode=4,
                        ncol=MPI.COMM_WORLD.size)
    np.testing.assert_allclose(r.eigenvalues, [1.])
