# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator
from schurilu.utils import fd3d

comm = MPI.COMM_WORLD


def pencil(cond):
    rng = np.random.default_rng(3)
    A = fd3d(6, 10).toarray()
    n = len(A)
    Q = la.qr(rng.standard_normal((n, n)) + 1j*rng.standard_normal((n, n)))[0]
    M = (Q*np.logspace(-np.log10(cond), 0, n)) @ Q.conj().T
    M = (M + M.conj().T)/2
    return A, M, la.eigh(A, M, eigvals_only=True)


@pytest.mark.parametrize("cond,method", [(1.e3, "RLanN"), (1.e8, "RLanR")])
def test_explicit_ill_conditioned_mass(cond, method):
    A, M, w = pencil(cond)
    root = (sp.csr_matrix(A), sp.csr_matrix(M)) if comm.rank == 0 else (None, None)
    r = eigen.mpi.evsl(*root, .5*w[0], .5*(w[14] + w[15]), method, hermitian=True, comm=comm)
    np.testing.assert_allclose(r.eigenvalues, w[:15], rtol=max(1.e-10, 1.e-15*cond))


@pytest.mark.parametrize("cond", [1.e3, 1.e5])
def test_row_operator_mass(cond):
    A, M, w = pencil(cond)
    rows = RowLayout.from_global_size(len(A), comm)
    inverse = RowOperator.from_local_matrix(rows, rows.local(la.inv(M)))
    ops = [RowOperator.from_local_matrix(rows, rows.local(X.astype(complex))) for X in (A, M)]
    r = eigen.mpi.evsl(*ops, .5*w[0], .5*(w[14] + w[15]), "PLanN", hermitian=True,
                       bsolve=lambda x: inverse @ x)
    np.testing.assert_allclose(r.eigenvalues, w[:15], rtol=1.e-10)
