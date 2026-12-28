"""Products of user operators: aliased buffers, blocks and invalid results."""
import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator

import schurilu as si
from schurilu._operators import checked, on_columns, solve_columns, takes_blocks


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


@pytest.mark.parametrize("backend", ["python"] + (["cpp"] if si.backend.compiled_available() else []))
def test_operator_that_overwrites_its_input(backend):
    op = Diagonal()
    b = np.arange(40.).reshape(20, 2) + 1.
    b.setflags(write=False)
    x, info = si.pcg(op, b, tol=1e-9, method="pseudo", backend=backend)
    np.testing.assert_array_equal(info, [0, 0])
    np.testing.assert_allclose(op.d[:, None] * x, b, rtol=1e-8)
    assert (op.blocks > 0) == (backend == "cpp")    # Python solves column by column.
    ritz = si.planczos(op.matvec, b[:, 0], m=20, backend=backend)
    np.testing.assert_allclose(ritz, op.d, atol=1e-9)
    blocks = op.blocks
    assert takes_blocks(op, inverse=False)
    np.testing.assert_allclose(on_columns(op, 20, float, False)(b), op.d[:, None] * b)
    assert op.blocks > blocks


@pytest.mark.parametrize("matmat", [None, "raises"])
@pytest.mark.parametrize("solver", [si.pcg, si.fgmres])
def test_blocks_go_to_matvec_without_a_matmat(solver, matmat):
    d = np.arange(1., 21.)

    class Product:
        shape, dtype, accepts_blocks = (20, 20), np.dtype(float), True

        def matvec(self, x):
            return (d*x.T).T

    def raises(X):
        raise NotImplementedError

    op = Product()
    op.matmat = raises if matmat else None
    B = np.random.default_rng(0).normal(size=(20, 3))
    for A, M in ((op, None), (np.diag(1./d), op)):
        X, info = solver(A, B, M=M, tol=1e-10)
        np.testing.assert_array_equal(info, 0)
        np.testing.assert_allclose(op.matvec(X) if M is None else X/d[:, None], B, atol=1e-8)


@pytest.mark.parametrize("kind", ["linear", "callable", "matmul"])
def test_reused_buffer_does_not_alias_results(kind):
    d = Diagonal()
    x = np.eye(20, 3)

    class Matrix:
        shape = (20, 20)

        def __matmul__(self, v):
            return d.matvec(v)

    op = {"linear": LinearOperator(d.shape, d.matvec, dtype=float),
          "callable": d.matvec, "matmul": Matrix()}[kind]
    first = checked(op, 20, float, False)(x[:, 0])
    d.buf[:] = np.nan
    np.testing.assert_array_equal(first, d.d * x[:, 0])
    np.testing.assert_array_equal(solve_columns(d.matvec, x.copy(), float), d.d[:, None] * x)
    assert solve_columns(d.matvec, x[:, :0], float).shape == (20, 0)


@pytest.mark.parametrize("value,exc", [
    (np.ones((4, 5)), ValueError),
    (np.ones((20, 2)), ValueError),
    (np.full(20, "1"), TypeError),
    (np.ones(20) * 1j, TypeError),
    (np.full(20, np.inf), ValueError),
])
def test_invalid_products(value, exc):
    with pytest.raises(exc):
        si.pcg(lambda x: value, np.arange(1., 21.))


@pytest.mark.parametrize("solver", [si.pcg, si.fgmres])
def test_matmat_needs_an_opt_in(solver):
    d = np.arange(1., 21.)

    class Product:
        shape, dtype = (20, 20), np.dtype(float)

        def matvec(self, x):
            return d*x

        def matmat(self, X):
            raise NotImplementedError("sparse products only")

    B = np.random.default_rng(0).normal(size=(20, 3))
    X, info = solver(Product(), B, tol=1e-10)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(d[:, None]*X, B, atol=1e-8)
