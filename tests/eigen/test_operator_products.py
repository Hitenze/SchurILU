"""Products of user operators in the eigenvalue solvers."""
import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator

import schurilu as si
from schurilu.eigen._evsl._operators import _columnwise, as_operator


class Diagonal:
    """Overwrite inputs and return the same workspace on successive calls."""
    dtype = np.dtype(float)
    accepts_blocks = True

    def __init__(self, n=20):
        self.d = np.arange(1., n+1)
        self.shape = (n, n)
        self.buf = np.empty(n)
        self.blocks = 0

    def matvec(self, x):
        x *= self.d
        self.buf[:] = x
        return self.buf

    def matmat(self, x):
        self.blocks += 1
        x *= self.d[:, None]
        return x


def test_interval_and_extreme_solvers_share_an_operator():
    op = Diagonal()
    r = si.eigen.trlan(op.matvec, len(op.d), 3, m=12, tol=1e-9)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, [1., 2., 3.], atol=1e-9)
    # The dense fallback repeatedly reuses the same basis vector.
    r = si.eigen.trlan(op.matvec, len(op.d), 3, m=20)
    np.testing.assert_allclose(r.eigenvalues, [1., 2., 3.], atol=1e-9)
    result = si.eigen.solve(op, (1.5, 4.5), method="PLanR", bounds=(0., 21.))
    np.testing.assert_allclose(result.eigenvalues, [2., 3., 4.], atol=1e-9)


@pytest.mark.parametrize("kind", ["linear", "callable", "matmul"])
def test_vector_only_callback_does_not_alias_columns(kind):
    d = Diagonal()
    x = np.eye(20, 3)
    x.setflags(write=False)

    class Matrix:
        shape = (20, 20)

        def __matmul__(self, v):
            return d.matvec(v)

    op = {"linear": LinearOperator(d.shape, d.matvec, rmatvec=d.matvec, dtype=float),
          "callable": d.matvec, "matmul": Matrix()}[kind]
    real = as_operator(op, 20, "A")
    np.testing.assert_array_equal(real @ x, d.d[:, None] * x)
    np.testing.assert_array_equal(real @ x[:, 0], d.d * x[:, 0])
    if kind == "linear":
        np.testing.assert_array_equal(real.rmatvec(x[:, 0]), d.d * x[:, 0])


def test_mass_callback_and_empty_blocks():
    d = Diagonal()
    x = np.eye(20, 3)
    x.setflags(write=False)
    f = _columnwise(d.matvec)
    np.testing.assert_array_equal(f(x), d.d[:, None] * x)
    np.testing.assert_array_equal(f(x[:, 0]), d.d * x[:, 0])
    op = as_operator(d, 20, "A")
    assert (op @ x[:, :0]).shape == (20, 0)
    assert d.blocks == 0


@pytest.mark.parametrize("value,exc", [
    (np.ones((4, 5)), ValueError),
    (np.ones((20, 2)), ValueError),
    (np.full(20, "1"), TypeError),
    (np.ones(20) * 1j, TypeError),
    (np.full(20, np.inf), ValueError),
])
def test_invalid_products(value, exc):
    op = as_operator(lambda x: value, 20, "A")
    with pytest.raises(exc):
        op @ np.ones(20)
    with pytest.raises(exc):
        si.eigen.trlan(lambda x: value, 20, 1)


def test_distributed_operator_rejected_by_local_solver():
    d = Diagonal()
    d.layout = object()
    with pytest.raises(TypeError, match="distributed"):
        si.eigen.solve(d, (1., 3.))
