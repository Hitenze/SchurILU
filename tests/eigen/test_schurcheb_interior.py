# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb on spectra that the interface vectors alone cannot reach."""

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

import schurilu.eigen as ae
from schurilu.eigen._schurcheb import _interior
from schurilu.eigen._schurcheb._interior import (
    clear_of_poles, interior_modes, negative_eigenvalues)


def path(n, shift=0.):
    return sp.diags([-np.ones(n - 1), np.full(n, 2. + shift), -np.ones(n - 1)], [-1, 0, 1],
                    format="csr")


def star(n):
    rows = np.zeros(n - 1, dtype=int)
    X = sp.csr_matrix((-np.ones(n - 1), (rows, np.arange(1, n))), shape=(n, n))
    return (X + X.T + sp.diags(np.r_[float(n), np.full(n - 1, 2.)])).tocsr()


def eliminated_ends():
    A = path(200).tolil()
    A[0, 1] = A[1, 0] = A[198, 199] = A[199, 198] = 0.
    A[0, 0] = A[199, 199] = .01
    return A.tocsr()


def mass(A, seed=0):
    """A positive definite mass matrix with the pattern of A."""
    G = abs(A - sp.diags(A.diagonal()))
    G = G * (.4 / max(1., G.sum(axis=1).max()))
    return (G + sp.diags(np.random.default_rng(seed).uniform(.8, 2., A.shape[0]))).tocsr()


CASES = {
    "two paths": (lambda: sp.block_diag([path(200), path(20)], format="csr"), .1, 40, {}),
    "nine paths": (lambda: sp.block_diag([path(25, .001 * i) for i in range(9)], format="csr"),
                   .1, 40, {}),
    "isolated rows": (lambda: sp.block_diag([path(200), .01 * sp.identity(5)], format="csr"),
                      .02, 20, {}),
    "eliminated rows": (eliminated_ends, .02, 20, {}),
    "star": (lambda: star(60), 3., 60, {}),
    "diagonal": (lambda: sp.diags(np.arange(1., 41.)).tocsr(), 7.5, 12, {}),
    "nodes on poles": (lambda: sp.diags(np.repeat(np.arange(9.), 5)).tocsr(), 7., 45, {}),
    "large blocks": (lambda: path(1500), .005, 50, dict(ndom=2)),
    "poles inside": (lambda: path(200), .5, 70, dict(ndom=3)),
}


@pytest.mark.parametrize("generalized", [False, True])
@pytest.mark.parametrize("name", CASES)
def test_every_eigenvalue_is_found(name, generalized):
    make, b, nev, options = CASES[name]
    A = make()
    M = mass(A) if generalized else None
    w = sla.eigh(A.toarray(), None if M is None else M.toarray(), eigvals_only=True)
    r = ae.schurcheb(A, M, 0., b, nev=nev, **options)
    want = w[w <= b]
    assert len(want) <= nev and len(r.eigenvalues) == len(want)
    np.testing.assert_allclose(r.eigenvalues, want, rtol=0, atol=1e-10 * abs(w).max())
    V = r.eigenvectors
    MV = V if M is None else M @ V
    np.testing.assert_allclose(V.T @ MV, np.eye(len(want)), atol=1e-10)
    assert np.linalg.norm(A @ V - MV * r.eigenvalues, axis=0).max() < 1e-5


def test_random_disconnected_pencils():
    for seed in range(12):
        rng = np.random.default_rng(seed)
        parts = []
        for k in rng.choice([1, 2, 5, 17, 60], 6):
            parent = [int(rng.integers(0, i)) for i in range(1, k)]
            X = sp.csr_matrix((-rng.uniform(.2, 2., k - 1), (parent, np.arange(1, k))),
                              shape=(k, k))
            X = X + X.T
            parts.append(X + sp.diags(-np.asarray(X.sum(axis=1)).ravel()
                                      + rng.choice([0., .001, .3], k)))
        A = sp.block_diag(parts + [path(30)], format="csr")
        p = rng.permutation(A.shape[0])
        A = A[p][:, p]
        M = mass(A, seed) if seed % 2 else None
        w = sla.eigh(A.toarray(), None if M is None else M.toarray(), eigvals_only=True)
        k = 12 + int(np.argmax(np.diff(w[12:]) > 1e-4)) + 1
        b = .5 * (w[k - 1] + w[k])
        r = ae.schurcheb(A, M, w[0] - .1, b, nev=k + 3, ndom=4)
        assert len(r.eigenvalues) == k, seed
        np.testing.assert_allclose(r.eigenvalues, w[:k], rtol=0, atol=1e-8 * abs(w).max())


def test_interior_modes_match_dense():
    # One block above and one below the size that uses a dense eigensolver.
    B = sp.block_diag([path(700), path(50), .001 * sp.identity(3)], format="csr")
    for M in (sp.identity(753, format="csr"), mass(B)):
        w = sla.eigh(B.toarray(), M.toarray(), eigvals_only=True)
        for limit in (200, 7):
            got, X, complete = interior_modes(B, M, .01, .01, limit)
            assert complete
            want = w[w <= .01][:limit]
            np.testing.assert_allclose(got, want, atol=1e-10)
            assert abs(B @ X - (M @ X) @ sp.diags(got)).max() < 1e-7


def test_inertia():
    A = path(80)
    w = np.linalg.eigvalsh(A.toarray())
    for k in (0, 1, 17, 79):
        cut = .5 * (w[k] + w[k + 1]) if k < 79 else 5.
        assert negative_eigenvalues(A - cut * sp.identity(80)) == k + 1
    assert negative_eigenvalues(A) == 0
    assert negative_eigenvalues(sp.csr_matrix((3, 3))) is None


def test_nodes_keep_clear_of_poles():
    nodes = np.array([0., .5, 1.])
    assert clear_of_poles(nodes, np.zeros(0), 1.) is nodes
    poles = np.r_[.5, .5 + 1e-15, 1.0004, np.linspace(-.01, .01, 400)]
    moved = clear_of_poles(nodes, poles, 1.)
    assert np.all(abs(moved - nodes) <= .01)
    # The first node has poles all around it and only gets the widest gap.
    assert np.min(abs(moved[:, None] - poles), axis=1)[1:].min() >= 1e-3 / 3
    assert abs(moved[0] - poles).min() > 0.


def test_interior_far_from_a():
    """Shift-invert has to start close to the spectrum to resolve its low end."""
    n = 1500
    A = sp.block_diag([path(n), sp.csr_matrix([[10.]])], format="csr")
    r = ae.schurcheb(A, a=-10., b=1e-5, nev=1, ndom=1)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [2 - 2 * np.cos(np.pi / (n + 1))], atol=1e-12)


def test_failure_in_a_subdomain_is_reported(monkeypatch):
    def fails(*args, **options):
        r = near(*args, **options)
        r.info["converged"] = False
        return r

    near = _interior.near
    monkeypatch.setattr(_interior, "near", fails)
    with pytest.warns(RuntimeWarning, match="of the subdomains converged"):
        r = ae.schurcheb(path(1500), b=.005, nev=50, ndom=2)
    assert not r.info["converged"]


def test_all_eigenvalues_of_a_large_subdomain():
    r = ae.schurcheb(path(602), b=4., nev=602, ndom=1)
    assert len(r.eigenvalues) == 602 and r.info["converged"]


def test_only_low_parts_are_diagonalized(monkeypatch):
    sizes = []
    dense = _interior._dense_pairs
    monkeypatch.setattr(_interior, "_dense_pairs",
                        lambda B, *args: sizes.append(B.shape[0]) or dense(B, *args))
    high = path(300) + sp.identity(300)
    A = sp.block_diag([high, path(20), high, .01 * sp.identity(1), high], format="csr")
    values, _, complete = _interior.interior_modes(A, sp.identity(921, format="csr"), .1, .1, 9)
    assert sizes == [20] and complete
    w = np.r_[.01, 2 - 2 * np.cos(np.pi * np.arange(1, 21) / 21)]
    np.testing.assert_allclose(values, np.sort(w[w <= .1]), atol=1e-14)
    assert _interior.negative_eigenvalues(sp.identity(3, dtype=np.float32, format="csr")) == 0
