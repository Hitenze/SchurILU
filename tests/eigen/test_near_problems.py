"""near next to dense eigenvalues, for shifts on, close to, between and away from them."""
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

from schurilu import eigen


def line(n, h=None):
    h = np.ones(n + 1) if h is None else h
    return sp.diags([-1/h[1:-1], 1/h[:-1] + 1/h[1:], -1/h[1:-1]], [-1, 0, 1])


def rotated(w, rng):
    Q = la.qr(rng.standard_normal((len(w), len(w))))[0]
    A = (Q*w) @ Q.T
    return (A + A.T)/2


def problem(kind):
    rng = np.random.default_rng(0)
    if kind == "multiple":
        return rotated(np.repeat([1., 2., 5., 7.], [3, 9, 1, 12]), rng), None
    if kind == "blocks":
        one = sp.kron(line(5), sp.identity(5)) + sp.kron(sp.identity(5), line(5))
        return sp.block_diag([one]*4), None
    if kind == "graded":
        h = np.geomspace(1, 1e3, 61)
        return line(60, h), sp.diags([h[1:-1]/6, (h[:-1] + h[1:])/3, h[1:-1]/6], [-1, 0, 1])
    if kind == "stiff":
        return sp.block_diag([line(20), 1e6*line(20)]), None
    X = rng.random((50, 2))
    D = np.sum((X[:, None] - X)**2, axis=-1)
    K = np.exp(-D/.1) + 1e-6*np.eye(50)
    return (K, None) if kind == "kernel" else (np.exp(-np.sqrt(D)/.3), K)


@pytest.mark.parametrize("kind", ["multiple", "blocks", "graded", "stiff", "kernel", "kernel M"])
@pytest.mark.parametrize("place", ["on", "close", "between", "outside", "far"])
def test_closest_eigenvalues(kind, place):
    A, M = problem(kind)
    full = [B.toarray() if sp.issparse(B) else B for B in (A, M)]
    w = la.eigh(*full, eigvals_only=True)
    i, span = len(w) // 3, w[-1] - w[0]
    sigma = {"on": w[i], "close": w[i]*(1 - 1e-8), "between": .7*w[i] + .3*w[i+1],
             "outside": w[-1] + .01*span, "far": w[0] - 30*span}[place]
    distance = np.sort(np.abs(w - sigma))
    for k in (1, 4):
        r = eigen.near(A, k, sigma, M=M)
        assert r.info["converged"] and r.info["matvecs"] < 1200
        np.testing.assert_allclose(np.sort(np.abs(r.eigenvalues - sigma)), distance[:k],
                                   rtol=1e-6, atol=1e-9*np.abs(w).max())
