# SPDX-License-Identifier: LGPL-2.1-only
"""Matrix-free EVSL input and solves with M without a factorization."""

import numpy as np
import pytest
from scipy.sparse.linalg import aslinearoperator, factorized

import schurilu.eigen as ae
from schurilu.eigen.evsl_tools import OperatorPencil, PolyFunction

from ._problems import fem_2d, laplacian, reference


def _inside(w, a, b):
    return w[(w >= a) & (w <= b)]


def _interval(w, i, j):
    return 0.5 * (w[i - 1] + w[i]), 0.5 * (w[j] + w[j + 1])


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI"])
def test_standard_matrix_free_matches_matrix(method):
    A = laplacian(18, 17)
    w = reference(A)
    a, b = 0.5 * (w[30] + w[31]), 0.5 * (w[70] + w[71])
    ex = _inside(w, a, b)
    r0 = ae.evsl(A, None, a, b, method, 2)
    r1 = ae.evsl(aslinearoperator(A), None, a, b, method, 2)
    r2 = ae.evsl(lambda x: A @ x, None, a, b, method, 2, n=A.shape[0])
    for r in (r1, r2):
        assert r.eigenvalues.size == ex.size
        np.testing.assert_allclose(r.eigenvalues, ex, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(r.eigenvalues, r0.eigenvalues, rtol=1e-12, atol=1e-13)
        assert r.info["backend"] == "python"
        V = r.eigenvectors
        np.testing.assert_allclose(V.T @ V, np.eye(ex.size), atol=1e-8)


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI", "RLanN", "RLanR"])
@pytest.mark.parametrize("how", ["poly", "user"])
def test_generalized_without_factorization(method, how):
    K, M = fem_2d(16, 15)
    w = reference(K, M)
    a, b = _interval(w, 25, 60)
    ex = _inside(w, a, b)
    bsolve = "poly" if how == "poly" else factorized(M.tocsc())
    r = ae.evsl(K, M, a, b, method, 2, bsolve=bsolve)
    assert r.info["bsolve"] == how
    assert r.eigenvalues.size == ex.size
    np.testing.assert_allclose(r.eigenvalues, ex, rtol=1e-9)
    V = r.eigenvectors
    np.testing.assert_allclose(V.T @ (M @ V), np.eye(ex.size), atol=1e-8)
    assert np.all(r.residuals < 1e-6 * max(1.0, np.abs(w).max()))
    if how == "poly":
        assert 1 <= r.info["bsolve_deg"] <= 200 and r.info["bsolve_err"] <= 1e-6


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI"])
def test_generalized_all_operators(method):
    K, M = fem_2d(14, 13)
    w = reference(K, M)
    a, b = _interval(w, 10, 40)
    ex = _inside(w, a, b)
    r = ae.evsl(aslinearoperator(K), aslinearoperator(M), a, b, method, 2, bsolve="poly")
    assert r.eigenvalues.size == ex.size
    np.testing.assert_allclose(r.eigenvalues, ex, rtol=1e-9)
    # Lanczos DOS with a user W, W W^T = M^{-1} (W = L^{-T}, M = L L^T)
    L = np.linalg.cholesky(M.toarray())
    Wt = np.linalg.inv(L).T
    r2 = ae.evsl(K, M, a, b, "PLanN", 2, bsolve=factorized(M.tocsc()), bsqrt=lambda x: Wt @ x,
                 dos="lanczos")
    np.testing.assert_allclose(r2.eigenvalues, ex, rtol=1e-9)
    assert abs(r2.info["ecount"] - ex.size) < 0.5 * ex.size


def test_poly_function_accuracy():
    _, M = fem_2d(12, 11)
    Md = M.toarray()
    lam, U = np.linalg.eigh(Md)
    x = np.random.default_rng(1).standard_normal(M.shape[0])
    p = PolyFunction(M, "inv", tol=1e-8)
    np.testing.assert_allclose(p(x), np.linalg.solve(Md, x), rtol=0, atol=1e-6 * np.abs(np.linalg.solve(Md, x)).max())
    assert p.err <= 1e-8
    q = PolyFunction(aslinearoperator(M), "isqrt", tol=1e-10, max_deg=500)
    ref = U @ ((U.T @ x) / np.sqrt(lam))
    assert np.linalg.norm(q(x) - ref) <= 1e-8 * np.linalg.norm(ref)
    X = np.random.default_rng(2).standard_normal((M.shape[0], 3))
    np.testing.assert_allclose(p(X)[:, 1], p(X[:, 1]), rtol=1e-12, atol=1e-14)


def test_operator_pencil_and_errors():
    K, M = fem_2d(8, 7)
    P = OperatorPencil(lambda x: K @ x, aslinearoperator(M), n=K.shape[0], bsolve="poly")
    x = np.ones(K.shape[0])
    ref = np.linalg.solve(M.toarray(), K @ x)
    assert np.linalg.norm(P.op(x) - ref) <= 1e-4 * np.linalg.norm(ref)
    with pytest.raises(ValueError, match="needs B as a matrix"):
        OperatorPencil(K, aslinearoperator(M), bsolve="lu")
    with pytest.raises(ValueError, match="give the problem size"):
        ae.evsl(lambda x: K @ x, None, 0.0, 1.0)
    with pytest.raises(ValueError, match="rational filter"):
        ae.evsl(aslinearoperator(K), M, 1.0, 2.0, "RLanN", bsolve="poly")
    with pytest.raises(ValueError, match="bsolve"):
        ae.evsl(K, M, 1.0, 2.0, bsolve="cholesky")
    with pytest.raises(ValueError, match="positive definite"):
        PolyFunction(-M, "inv")
