"""cuDSS, dense LU and GeMSLR on a real GPU."""
import gc
import warnings

import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
from schurilu.gpu import cudss, dense_lu
from schurilu.utils import fd3d

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


@pytest.fixture(scope="module", autouse=True)
def need_cudss():
    if torch.cuda.is_available():
        pytest.importorskip("nvmath")


def matrix(n, dtype=np.float64):
    rng = np.random.default_rng(n)
    A = sparse.random(n, n, density=6 / n, random_state=rng, format="csr")
    if np.dtype(dtype).kind == "c":
        A = A + 1j * sparse.random(n, n, density=3 / n, random_state=rng)
    return sparse.csr_matrix(A + sparse.diags(rng.uniform(3, 5, n)), dtype=dtype)


def rhs(n, k, dtype):
    b = np.random.default_rng(1).standard_normal((n, 2 * k))
    b = b[:, :k] + 1j * b[:, k:] if np.dtype(dtype).kind == "c" else b[:, :k]
    return torch.from_numpy(b.astype(dtype)).cuda()


def residual(A, x, b):
    b = b.cpu().numpy()
    return np.linalg.norm(A @ x.cpu().numpy() - b) / np.linalg.norm(b)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("solver", [cudss, dense_lu])
def test_exact_solve(solver, dtype):
    A = matrix(500, dtype)
    M = solver(A, device="cuda")
    for k in (3, 1, 8, 3):
        b = rhs(500, k, dtype)
        x = M.solve(b)
        assert x.device == b.device and x.dtype == b.dtype
        assert residual(A, x, b) < 1e3 * np.finfo(dtype).eps
        assert residual(A, M.solve(b[:, 0]), b[:, 0]) < 1e3 * np.finfo(dtype).eps
    b = rhs(500, 2, np.complex64)
    assert residual(A, M.solve(b), b) < 1e-3
    with pytest.raises(TypeError, match="must be a tensor on cuda"):
        M.solve(np.ones(500))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nB", [1, 300, 499])
def test_schur_complement(dtype, nB):
    """The order of the rows of S and of the reduced right-hand side is that of A."""
    n = 500
    A = matrix(n, dtype)
    D = A.toarray().astype(np.result_type(dtype, np.float64))
    B, F, E, C = D[:nB, :nB], D[:nB, nB:], D[nB:, :nB], D[nB:, nB:]
    M = cudss(A, nB=nB)
    assert M.n_pivot_replaced == 0
    tol = 1e4 * np.finfo(dtype).eps
    S = C - E @ np.linalg.solve(B, F)
    assert M.S is not None
    np.testing.assert_allclose(M.S.to_dense().cpu().numpy(), S, atol=tol)
    b = rhs(n, 2, dtype)
    host = b.cpu().numpy()
    w, g = M.eliminate(b)
    np.testing.assert_allclose(
        g.cpu().numpy(), host[nB:] - E @ np.linalg.solve(B, host[:nB]), atol=tol)
    y = torch.ones_like(g)
    x = M.back_substitute(w, y).cpu().numpy()
    np.testing.assert_allclose(
        x[:nB], np.linalg.solve(B, host[:nB] - F.sum(axis=1, keepdims=True)), atol=tol)
    np.testing.assert_array_equal(x[nB:], 1)
    np.testing.assert_allclose(
        M.solve(b).cpu().numpy(), np.vstack((np.linalg.solve(B, host[:nB]), host[nB:])), atol=tol)
    exact = M.with_schur_solver(dense_lu(M.S))
    assert residual(A, exact.solve(b), b) < tol


@pytest.mark.parametrize("scale", [1e-20, 1e20])
def test_scaling_in_schur_mode(scale):
    A = sparse.csr_matrix(sparse.diags(np.logspace(-12, 12, 200)) @ matrix(200) * scale)
    M = cudss(A, nB=150)
    assert M.n_pivot_replaced == 0
    b = torch.from_numpy(A @ np.ones(200)).cuda()
    x = M.with_schur_solver(dense_lu(M.S)).solve(b)
    np.testing.assert_allclose(x.cpu().numpy(), 1, atol=1e-8)


def test_singular_matrix():
    A = sparse.lil_matrix(matrix(50))
    A[3] = 0
    with pytest.raises(RuntimeError, match="singular"):
        dense_lu(A.tocsr(), device="cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            cudss(A.tocsr())
        except RuntimeError as exc:
            assert "cuDSS" in str(exc)
        else:
            assert any("replaced" in str(w.message) for w in caught)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("last_method", [cudss, dense_lu, None])
def test_gemslr_is_exact_with_full_rank(dtype, last_method):
    A = fd3d(8, 8, 8, dtype=dtype)
    M = si.GeMSLR(A, nlev=3, k=2, rank_k=512, device="cuda", last_method=last_method)
    b = rhs(512, 3, dtype)
    assert residual(A, M.solve(b), b) < 1e4 * np.finfo(dtype).eps


def test_memory_is_released():
    A = fd3d(20, 20, 20)
    cudss(A)
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.mem_get_info()[0]
    for _ in range(10):
        M = cudss(A, nB=7000)
        M.solve(torch.ones(8000, dtype=torch.float64, device="cuda"))
        del M
    gc.collect()
    torch.cuda.empty_cache()
    assert before - torch.cuda.mem_get_info()[0] < 50e6
