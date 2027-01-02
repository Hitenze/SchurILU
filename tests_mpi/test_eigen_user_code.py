"""Operators of the user in the distributed eigensolvers."""

import faulthandler
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

pytest.importorskip("mpi4py")

from schurilu import distributed as dist, eigen
from schurilu.utils import fd3d

N = 40
ROWS = dist.RowLayout.from_global_size(N)
T = sparse.csr_matrix(fd3d(8, 5))
LOW = np.linalg.eigvalsh(T.toarray())


def spread(A):
    return dist.matrix(sparse.csr_matrix(A)[ROWS.rows], layout=ROWS)


@pytest.fixture(autouse=True)
def no_hang():
    faulthandler.dump_traceback_later(60, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("solve", [lambda A: eigen.extreme(A, 1), lambda A: A @ np.ones(ROWS.nloc),
                                   lambda A: dist.pcg(A, np.ones(ROWS.nloc))])
def test_replaced_product_fails_on_one_process(solve):
    class Matrix(dist.DistributedMatrix):
        def product(self, x):
            if self.layout.rank == 0 and x.ndim == 1:
                raise ValueError("local product failed")
            return super().product(x)

    A = Matrix(T[ROWS.rows], ROWS)
    A.matmat(np.ones((ROWS.nloc, 3)))    # the exchange has its buffers
    with pytest.raises(ValueError, match="local product failed"):
        solve(A)


class Operator:
    """Products with a matrix, without an adjoint that works."""

    layout, shape, dtype = ROWS, (N, N), np.dtype(float)

    def __init__(self, A=T):
        self.A = spread(A)

    def matvec(self, x):
        return self.A.matvec(x)


class NoAdjoint(Operator):
    @property
    def rmatvec(self):
        raise NotImplementedError("no adjoint")


class Whole(Operator):
    dtype = int


@pytest.mark.parametrize("cls", [NoAdjoint, Whole])
def test_operators_of_one_process_work(cls):
    A = cls()
    x, info = dist.pcg(A, np.ones(ROWS.nloc), tol=1e-10)
    assert info == 0
    r = eigen.extreme(A, 2)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, LOW[:2], atol=1e-10)


def test_adjoint_of_the_user():
    B = T + sparse.diags([.3], [1], shape=(N, N))

    class WithH(Operator):
        @property
        def H(self):
            return self.A.H

    r = eigen.eigs(WithH(B), 2, left=True)
    assert r.converged and np.max(r.left_residuals) < 1e-6


def test_one_entry_is_not_symmetric():
    B = sparse.lil_matrix(T)
    i, j = (int(k[1]) for k in sparse.triu(T, 1).nonzero())
    B[i, j] *= 1.003
    for A in (spread(B), dist.RowOperator.from_local_matrix(ROWS, sparse.csr_matrix(B)[ROWS.rows])):
        with pytest.raises(ValueError, match="A is not symmetric"):
            eigen.extreme(A, 2)


def test_matrix_that_overwrites_its_input():
    class Matrix(dist.DistributedMatrix):
        def matmat(self, X):
            Y = super().matmat(X)
            X[:] = 0.
            return Y

        def matvec(self, x):
            y = super().matvec(x)
            x[:] = 0.
            return y

    r = eigen.extreme(Matrix(T[ROWS.rows], ROWS), 1)
    assert r.converged and r.eigenvalues[0] == pytest.approx(LOW[0])


def test_indefinite_mass():
    M = sparse.diags([.55, 1., .55], [-1, 0, 1], shape=(N, N))    # the diagonal is positive
    with pytest.raises(ValueError, match="M must be positive definite"):
        eigen.extreme(spread(T), 2, M=spread(M))


def test_complex_factors_for_a_real_matrix():
    block = sparse.csc_matrix(T[ROWS.rows][:, ROWS.rows], dtype=complex)
    r = eigen.extreme(spread(T), 1, preconditioner=splu(block))
    assert r.converged and r.eigenvalues[0] == pytest.approx(LOW[0])
