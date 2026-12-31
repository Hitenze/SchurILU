import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as sla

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


def uneven_rows(dtype, k=4):
    """A well conditioned matrix with half of its rows in units 10**k times larger."""
    rng = np.random.default_rng(3)
    A = np.where(rng.random((24, 24)) < .25, rng.uniform(-.5, 1, (24, 24)), 0).astype(dtype)
    if np.iscomplexobj(A):
        A *= np.exp(1j * rng.uniform(0, 6, A.shape))
    np.fill_diagonal(A, np.abs(A).sum(axis=1) + .1)
    d = np.where(rng.random(24) < .5, 10.**-k, 1)
    return sp.csr_matrix((d[:, None] * A).astype(dtype)), rng.standard_normal(24)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("k", [2, 4, 8, 16])
def test_rows_in_different_units(dtype, k):
    A, x = uneven_rows(dtype, k)
    b = A @ np.column_stack([x, 1j * x] if np.iscomplexobj(A) else [x, 2 * x])
    M = schurilu.superlu(A, droptol=0)
    assert M.dtype == dtype
    tol = 100 * np.finfo(dtype).eps
    np.testing.assert_allclose(M.solve(b)[:, 0], x, rtol=0, atol=tol)
    np.testing.assert_allclose(M.solve(b[:, 1]), M.solve(b)[:, 1], rtol=0, atol=tol)


def test_units_of_the_rows_do_not_matter():
    A = convdiff(12)
    b = np.random.default_rng(0).standard_normal(144)
    x = []
    for seed in (1, 2):
        d = 2.**np.random.default_rng(seed).integers(-40, 40, 144)
        x.append(schurilu.superlu(sp.diags(d) @ A, droptol=0).solve(d * b))
    np.testing.assert_array_equal(x[0], x[1])


def test_when_rows_are_scaled():
    similar = sp.csr_matrix(sp.diags(np.random.default_rng(0).uniform(.2, 1, 144)) @ convdiff(12))
    uneven = sp.csr_matrix(sp.diags([1, .05] * 72) @ similar)
    for A, droptol, scale in [(similar, 0, True), (uneven, 0, False), (uneven, 1e-2, True)]:
        M = schurilu.superlu(A, droptol=droptol, ordering="natural", scale=scale)
        assert M.row_scale is None
        B = A.tocsc()
        lu = (sla.spilu(B, drop_tol=droptol, fill_factor=20, permc_spec="NATURAL") if droptol
              else sla.splu(B, permc_spec="NATURAL"))
        assert_same(M.lu.L.toarray(), lu.L.toarray())
        assert_same(M.lu.U.toarray(), lu.U.toarray())
    M = schurilu.superlu(uneven, droptol=0)
    size = abs(uneven).max(axis=1).toarray().ravel()[M.perm] * M.row_scale
    assert .5 <= size.min() and size.max() < 1


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_armsc_last_level_with_uneven_rows(dtype):
    A, x = uneven_rows(dtype)
    M = schurilu.arms(A, variant="armsc", nlev=0, droptol_last=0)
    assert M.last_solver == "splu"
    np.testing.assert_allclose(M.solve(A @ x), x, rtol=0, atol=1e-5)
