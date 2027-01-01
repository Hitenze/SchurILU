"""A class that replaces matvec does not use the matmat of the class it derives from."""
import numpy as np
import pytest
from scipy.sparse.linalg import aslinearoperator

from schurilu import eigen
from schurilu.utils import fd3d

A = fd3d(8, 7).toarray()
N = len(A)


class Product:
    shape, dtype = (N, N), np.dtype(float)

    def matvec(self, x):
        return A @ x

    def matmat(self, X):
        return A @ X


class Twice(Product):
    def matvec(self, x):
        return 2 * (A @ x)


def replaced():
    op = Product()
    op.matvec = lambda x: 2 * (A @ x)    # type: ignore[method-assign]
    return op


W = np.linalg.eigvalsh(2 * A)
INTERVAL = dict(a=W[0] - .01, b=.5*(W[3] + W[4]))
CALLS = {
    "lobpcg": lambda op: eigen.extreme(op, 3, method="lobpcg").eigenvalues,
    "trlan": lambda op: eigen.extreme(op, 3, method="trlan").eigenvalues,
    "evsl": lambda op: eigen.evsl(op, **INTERVAL).eigenvalues[:3],
    "evsl hermitian": lambda op: eigen.evsl(op, hermitian=True, **INTERVAL).eigenvalues[:3],
    "near hermitian": lambda op: eigen.near(
        op, 3, W[0] - .01, hermitian=True,
        solve_shift=lambda z, b: np.linalg.solve(2*A - z*np.eye(N), b)).eigenvalues,
}


@pytest.mark.parametrize("make", [Twice, replaced])
@pytest.mark.parametrize("name", list(CALLS))
def test_replaced_matvec(name, make):
    np.testing.assert_allclose(CALLS[name](make()), W[:3], rtol=1e-6)


@pytest.mark.parametrize("name", list(CALLS))
def test_matmat_of_the_same_class_is_used(name):
    blocks = []

    class Counted(Twice):
        def matvec(self, x):
            return 2 * (A @ x)

        def matmat(self, X):
            blocks.append(X.shape[1])
            return 2 * (A @ X)

    np.testing.assert_allclose(CALLS[name](Counted()), W[:3], rtol=1e-6)
    assert blocks or name == "trlan"


def test_matvec_of_a_linear_operator_replaced_in_the_object():
    op = aslinearoperator(np.diag([1., 2., 3.]))
    d = np.array([2., 4., 6.])
    op.matvec = lambda x: d * x.ravel()    # type: ignore[method-assign]
    r = eigen.near(op, 2, 0., solve_shift=lambda z, b: b / (d - z))
    np.testing.assert_allclose(r.eigenvalues, [2., 4.])


def test_matvec_is_none():
    class Double:
        shape, dtype, matvec = (3, 3), np.dtype(float), None

        def __matmul__(self, x):
            return 2 * x

    r = eigen.near(Double(), 1, 0., hermitian=True, solve_shift=lambda z, b: b / 2)
    np.testing.assert_allclose(r.eigenvalues, [2.])
