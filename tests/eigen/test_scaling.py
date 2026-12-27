# SPDX-License-Identifier: LGPL-2.1-only
"""Default tolerances give the same answers in any units of A and M."""

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from schurilu import eigen
from schurilu.eigen._params import residual_limits

from ._problems import laplacian

SCALES = [(1e-300, 1.), (1e-150, 1.), (1e-9, 1.), (1e9, 1.), (1e150, 1.), (1e280, 1.),
          (1., 1e-200), (1., 1e-6), (1., 1e6), (1., 1e200)]


def problem(kind):
    A = laplacian(13, 9)
    n = A.shape[0]
    M = None
    if kind == "generalized":
        G = sp.random(n, n, .02, random_state=1)
        G = .1 * (G + G.T)
        M = (G + sp.diags(np.asarray(G.sum(axis=1)).ravel()
                          + np.random.default_rng(0).uniform(.5, 2., n))).tocsr()
    elif kind == "complex":
        A = (A + .3j * sp.triu(A, 1) - .3j * sp.tril(A, -1)).tocsr()
    w = sla.eigh(A.toarray(), None if M is None else M.toarray(), eigvals_only=True)
    return A, M, w


def check(r, want, factor):
    assert r.info.get("converged", True)
    np.testing.assert_allclose(np.sort(r.eigenvalues.real) / factor, want, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("kind", ["standard", "generalized", "complex"])
def test_answers_do_not_depend_on_units(kind, scale):
    A, M, w = problem(kind)
    s, t = scale
    if M is None and t != 1.:
        pytest.skip("no mass matrix")
    f = s / t
    A = (s * A).tocsr()
    M = None if M is None else (t * M).tocsr()
    a, b = .5 * (w[9] + w[10]) * f, .5 * (w[19] + w[20]) * f
    hermitian = kind == "complex"
    check(eigen.near(A, 5, 0., M=M, hermitian=hermitian), w[:5], f)
    check(eigen.extreme(A, 3, M=M, maxiter=1000), w[:3], f)
    check(eigen.extreme(A, 3, M=M, which="LA", maxiter=1000), w[-3:], f)
    for method in ("PLanN", "PLanR", "PSI", "RLanN", "RLanR"):
        r = eigen.evsl(A, M, a, b, method, hermitian=hermitian)
        assert r.info["slice_results"][0].converged
        check(r, w[10:20], f)
    if not hermitian:
        check(eigen.schurcheb(A, M, 0., a, neig=12, ndom=4), w[:10], f)
    if M is None:
        check(eigen.extreme(A, 3, method="lobpcg", maxiter=1000), w[:3], f)
        for options, want in ((dict(which="LR"), w[-3:]), (dict(sigma=0.), w[:3])):
            r = eigen.eigs(A, 3, left=True, **options)
            assert np.all(r.left_residuals <= r.info["tol"])
            check(r, want, f)


def test_trlan_default_and_absolute_tolerance():
    A, _, w = problem("standard")
    for s in (1e-9, 1., 1e9):
        B = s * A
        r = eigen.trlan(B.__matmul__, B.shape[0], 3)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, s * w[:3], rtol=1e-10)
        np.testing.assert_allclose(r.tol, 1e-8 * r.eigenvalues[2], rtol=1e-6)
        assert eigen.trlan(B.__matmul__, B.shape[0], 3, tol=1e-3 * s).tol == 1e-3 * s


def test_limits():
    np.testing.assert_allclose(residual_limits(np.array([-2., 1e-9]), 5.), [2e-8, 5e-12])
    np.testing.assert_allclose(residual_limits(2., 5., 3.), 6e-8)


def test_small_eigenvalue_of_a_large_operator():
    # The limit follows the eigenvalue, not the norm of the matrix.
    d = np.r_[1., 2., 3., np.geomspace(10., 1e6, 60)]
    A = sp.diags(d).tocsr()
    for r in (eigen.extreme(A, 2), eigen.near(A, 2, .5), eigen.eigs(A, 2, sigma=.5),
              eigen.extreme(A, 2, method="lobpcg", preconditioner=sp.diags(1. / d), maxiter=500)):
        assert r.info["converged"] and r.info["tol"] <= 1.1e-6
        np.testing.assert_allclose(np.sort(r.eigenvalues.real), [1., 2.], rtol=1e-9)


def test_zero_eigenvalue():
    n = 80
    A = sp.diags([-np.ones(n - 1), np.r_[1., np.full(n - 2, 2.), 1.], -np.ones(n - 1)],
                 [-1, 0, 1], format="csr")
    w = 2. - 2. * np.cos(np.pi * np.arange(3) / n)
    for s in (1e-9, 1., 1e9):
        for r in (eigen.extreme(s * A, 3), eigen.near(s * A, 3, -1e-3 * s),
                  eigen.eigs(s * A, 3, sigma=-1e-3 * s)):
            assert r.info["converged"]
            np.testing.assert_allclose(np.sort(r.eigenvalues.real) / s, w, atol=1e-12)
    r = eigen.extreme(sp.csr_matrix((30, 30)), 2)
    assert r.converged and not np.any(r.eigenvalues)
