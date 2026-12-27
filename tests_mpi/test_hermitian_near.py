# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator
from tests.eigen.test_hermitian_near import pencil

pytest.importorskip("mpi4py")
from mpi4py import MPI


def test_near_hermitian_explicit_and_rows():
    comm = MPI.COMM_WORLD
    A, M, w, Q = pencil(30)
    root = lambda x: x if not comm.rank else None
    full = eigen.mpi.near(root(A), 4, 6.4, M=root(M), m=10, hermitian=True, v0=root(Q[:, 1]))
    layout = RowLayout.from_global_size(len(w))
    distributed = lambda X: RowOperator.from_local_matrix(layout, X[layout.rows])
    inverse = np.linalg.inv(A - 6.4 * M)[layout.rows]

    def solve(z, rhs):
        assert z == 6.4 and rhs.shape == (layout.nloc,) and np.iscomplexobj(rhs)
        return inverse @ layout.allgather(rhs)

    rows = eigen.mpi.near(distributed(A), 4, 6.4, M=distributed(M), hermitian=True,
                          solve_shift=solve, v0=layout.local(Q[:, 1]), m=10)
    np.testing.assert_allclose(full.eigenvalues, w[5:9], atol=1e-10)
    np.testing.assert_allclose(rows.eigenvalues, w[5:9], atol=1e-10)
    assert rows.local_eigenvectors.dtype == np.complex128
    assert max(rows.residuals) <= 1e-8
    V = rows.gather_vectors()
    if not comm.rank:
        np.testing.assert_allclose(V.conj().T @ M @ V, np.eye(4), atol=1e-10)


def test_near_hermitian_collective_guards():
    layout = RowLayout.from_global_size(13)
    a = np.arange(layout.start, layout.stop)
    A = RowOperator(layout, lambda x: (a + 1j)*x, dtype=complex)
    with pytest.raises(TypeError, match="hermitian=True"):
        eigen.mpi.near(A, 2, 3.4)
    with pytest.raises(ValueError, match="Hermitian"):
        eigen.mpi.near(A, 2, 3.4, hermitian=True)
    if layout.size > 1:
        with pytest.raises(ValueError, match="agree"):
            eigen.mpi.near(A, 2, 3.4, hermitian=bool(layout.rank))
