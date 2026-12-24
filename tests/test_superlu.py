import numpy as np
import pytest
import scipy.sparse as sp

import schurilu
from schurilu import backend
from tests.conftest import assert_same


def lap2d(m):
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    I = sp.eye(m)
    return (sp.kron(I, T) + sp.kron(T, I)).tocsr()


def convdiff(m, beta=30.0):
    h = 1.0 / (m + 1)
    T = sp.diags([-1 - beta * h / 2, 2.0, -1 + beta * h / 2], [-1, 0, 1], shape=(m, m))
    I = sp.eye(m)
    return (sp.kron(I, T) + sp.kron(T, I)).tocsr()


ORDERINGS = ["natural", "rcm", "amd", "nd"]


@pytest.mark.parametrize("ordering", ORDERINGS)
@pytest.mark.parametrize("A", [lap2d(20), convdiff(20)], ids=["lap", "convdiff"])
def test_exact_factorization_solves(A, ordering):
    M = schurilu.superlu(A, droptol=None, ordering=ordering)
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    np.testing.assert_allclose(A @ M.solve(b), b, atol=1e-10, rtol=0)
    assert_same(M @ b, M.solve(b))


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_incomplete_preconditions_fgmres(ordering):
    A = convdiff(40)
    b = A @ np.ones(A.shape[0])
    M = schurilu.superlu(A, droptol=1e-4, ordering=ordering)
    x, info = schurilu.fgmres(A, b, M=M, tol=1e-10, maxiter=100)
    assert info == 0
    np.testing.assert_allclose(x, 1., atol=1e-7, rtol=0)
    assert np.linalg.norm(b - A @ x) <= 1e-10 * np.linalg.norm(b)
    assert M.nnz > 0


def test_complex_and_float32():
    A = lap2d(10)
    Az = (A + 0.5j * sp.eye(A.shape[0])).tocsr()
    M = schurilu.superlu(Az, droptol=None)
    b = np.arange(A.shape[0]) + 1j
    np.testing.assert_allclose(Az @ M.solve(b), b, rtol=1e-13, atol=1e-12)
    M32 = schurilu.superlu(A.astype(np.float32), droptol=None)
    assert M32.solve(np.ones(A.shape[0])).dtype == np.float32
    Mr = schurilu.superlu(A, droptol=None)
    np.testing.assert_allclose(A @ Mr.solve(b), b, rtol=1e-13, atol=1e-12)


def test_given_perm_and_errors():
    A = lap2d(8)
    p = np.random.default_rng(1).permutation(A.shape[0])
    M = schurilu.superlu(A, droptol=None, perm=p)
    assert np.array_equal(M.perm, p)
    b = np.ones(A.shape[0])
    np.testing.assert_allclose(A @ M.solve(b), b, rtol=1e-13, atol=1e-12)
    with pytest.raises(ValueError):
        schurilu.superlu(A, perm=[0, 1])
    with pytest.raises(ValueError):
        schurilu.superlu(sp.csr_matrix((3, 4)))
    with pytest.raises(ValueError):
        M.solve(np.ones(3))


def test_uses_python_nd_without_extension(monkeypatch):
    monkeypatch.setattr(backend, "_core", None)
    A = lap2d(8)
    with backend.use_backend("auto"):
        M = schurilu.superlu(A, droptol=None, ordering="nd")
        assert np.array_equal(M.perm, schurilu.nested_dissection(A))
