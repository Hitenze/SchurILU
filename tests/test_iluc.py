"""Tests for the Crout ILU (ILUC)."""

import numpy as np
import pytest
from scipy import sparse

from schurilu import backend, iluc
from schurilu.utils import fd3d

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


def _crout(A, tol, drop="matlab"):
    """Dense Crout ILU with Octave's or ITSOL 2's drop rules."""
    A = np.array(A); n = A.shape[0]
    rn = np.linalg.norm(A, axis=1); cn = np.linalg.norm(A, axis=0)
    L = np.eye(n, dtype=A.dtype); U = np.zeros_like(A)
    for k in range(n):
        z = A[k, k:] - L[k, :k] @ U[:k, k:]
        w = A[k + 1:, k] - L[k + 1:, :k] @ U[:k, k]
        if drop == "itsol":
            t = 0.9 * (abs(z[0]) * tol)
            z[1:][np.abs(z[1:]) <= t] = 0
            w[np.abs(w) <= t] = 0
        else:
            z[1:][np.abs(z[1:]) < tol * rn[k]] = 0
            w[np.abs(w) < tol * cn[k]] = 0
        U[k, k:] = z
        L[k + 1:, k] = w / z[0]
    return L, U


def _full(r):
    n = r.n
    return r.L.toarray() + np.eye(n), r.U.toarray() + np.diag(1 / r.D)


def _rand(n, seed, complex_=False):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=0.1, random_state=rng).toarray()
    if complex_:
        A = A + 1j * sparse.random(n, n, density=0.1, random_state=rng).toarray()
    A += np.diag(3 + rng.random(n))
    return A * 10 ** rng.uniform(-1, 1, (n, 1)) * 10 ** rng.uniform(-1, 1, (1, n))


@pytest.fixture(params=BACKENDS)
def be(request):
    with backend.use_backend(request.param):
        yield request.param


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("tol", [1e-3, 1e-2, 1e-1])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("drop", ["matlab", "itsol"])
def test_matches_dense_reference(be, seed, tol, complex_, drop):
    A = _rand(30, seed, complex_)
    L, U = _full(iluc(sparse.csr_matrix(A), droptol=tol, drop=drop))
    Lr, Ur = _crout(A, tol, drop)
    np.testing.assert_array_equal(L != 0, Lr != 0)
    np.testing.assert_array_equal(U != 0, Ur != 0)
    np.testing.assert_allclose(L, Lr, atol=1e-12)
    np.testing.assert_allclose(U, Ur, atol=1e-12 * np.abs(Ur).max())


@pytest.mark.parametrize("drop", ["matlab", "itsol"])
def test_no_dropping_gives_lu(be, drop):
    A = fd3d(6, 5, 2)
    L, U = _full(iluc(A, droptol=0.0, drop=drop))
    np.testing.assert_allclose(L @ U, A.toarray(), atol=1e-12)


def test_itsol_rule_is_relative_to_pivot(be):
    A = sparse.csr_matrix(np.array([[10.0, 0.95, 0.85], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    r = iluc(A, droptol=0.1, drop="itsol")
    assert list(r.U.indices) == [1]  # 0.85 <= 0.9 * 0.1 * 10 < 0.95


@pytest.mark.parametrize("lfil", [0, 1, 3])
def test_lfil_limits_rows_of_u_and_columns_of_l(be, lfil):
    A = fd3d(8, 8, 1)
    r = iluc(A, droptol=0.0, lfil=lfil)
    assert np.diff(r.U.indptr).max(initial=0) <= lfil
    assert np.diff(r.L.tocsc().indptr).max(initial=0) <= lfil


def test_lfil_zero_is_diagonal(be):
    A = fd3d(5, 5, 1)
    r = iluc(A, droptol=0.0, lfil=0)
    assert r.L.nnz == 0 and r.U.nnz == 0
    np.testing.assert_allclose(1 / r.D, A.diagonal())


def test_float32(be):
    A = fd3d(6, 6, 1).astype(np.float32)
    r = iluc(A, droptol=1e-2)
    assert r.L.dtype == np.float32 and r.D.dtype == np.float32
    x = r.solve(np.ones(A.shape[0], dtype=np.float32))
    assert x.dtype == np.float32 and np.isfinite(x).all()


def test_zero_pivot_is_replaced(be):
    A = sparse.csr_matrix(np.array([[0.0, 1.0], [1.0, 1.0]]))
    r = iluc(A, droptol=0.0)
    assert np.isfinite(r.D).all()


def test_preconditioner_reduces_iterations(be):
    from schurilu import fgmres
    A = fd3d(20, 20, 1)
    b = np.ones(A.shape[0])
    counts = []
    for M in (None, iluc(A, droptol=1e-2)):
        res = []
        _, info = fgmres(A, b, M=M, tol=1e-8, maxiter=400, restart=400, callback=res.append)
        assert info == 0
        counts.append(len(res))
    assert counts[1] < counts[0] / 2


def test_errors():
    with pytest.raises(ValueError):
        iluc(sparse.csr_matrix(np.ones((2, 3))))
    with pytest.raises(ValueError):
        iluc(sparse.eye(3), droptol=-1)
    with pytest.raises(ValueError):
        iluc(sparse.eye(3), lfil=-1)
    with pytest.raises(ValueError):
        iluc(sparse.eye(3), drop="saad")
