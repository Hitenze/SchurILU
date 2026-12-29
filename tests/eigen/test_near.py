# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen
from ._problems import random_pencil


@pytest.mark.parametrize("mass", [False, True])
def test_near_known_generalized_interior(mass):
    A, M = random_pencil(12, 9, seed=21)
    M = M if mass else None
    w = la.eigvalsh(A.toarray(), None if M is None else M.toarray())
    shift, k = .7 * w[45] + .3 * w[46], 5
    expected = np.sort(w[np.argsort(abs(w - shift))[:k]])
    r = eigen.near(A, k, shift, M=M)
    assert r.info["converged"] and r.info["nconv"] == k
    np.testing.assert_allclose(r.eigenvalues, expected, rtol=0, atol=1e-10)
    V = r.eigenvectors
    MV = V if M is None else M @ V
    np.testing.assert_allclose(V.T @ MV, np.eye(k), atol=1e-12)
    np.testing.assert_allclose(r.residuals, la.norm(A @ V - MV * expected, axis=0), atol=1e-12)
    rec, = r.info["shift_solver"]["shifts"]
    assert rec["factorizations"] == 1 and rec["solves"] == r.info["matvecs"]
    assert rec["max_relative_residual"] < 1e-9


def test_near_operator_repeated_space_absent_from_start():
    w = np.r_[np.ones(3), np.arange(3., 113.)]
    n = w.size
    d = np.linspace(.5, 1.5, n)
    start = np.ones(n)
    start[:3] = 0

    def product(X):
        assert X.ndim == 1
        return w * d * X

    def shift(z, x):
        x /= ((w - z) * d)
        return x

    M = LinearOperator((n, n), lambda x: d * x.ravel(), dtype=float)
    r = eigen.near(product, 4, 1.25, n=n, M=M, solve_shift=shift, v0=start, m=15)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [1., 1., 1., 3.], atol=1e-10)
    assert la.norm(r.eigenvectors[3:, :3]) < 1e-9


def test_near_symmetric_ties_and_tiny_pencil():
    r = eigen.near(np.diag(np.arange(101.)), 4, 50.5, m=17, eigvecs=False)
    assert r.info["converged"] and r.eigenvectors is None
    np.testing.assert_allclose(r.eigenvalues, [49., 50., 51., 52.])
    r = eigen.near(np.diag([0., 2.]), 1, 1.2)
    np.testing.assert_allclose(r.eigenvalues, [2.])


@pytest.mark.parametrize("scale", [1.e-200, 1.e-4, 1.e12, 1.e192])
@pytest.mark.parametrize("hermitian", [False, True])
def test_near_restarts_follow_the_spectral_units(scale, hermitian):
    d = np.arange(25.)
    r = eigen.near(np.diag(scale*d), 3, scale*11.2, tol=scale*1.e-8,
                   m=9, maxiter=40, hermitian=hermitian)
    assert r.info["converged"] and r.info["restarts"] > 0
    assert r.info["matvecs"] == r.info["shift_solver"]["shifts"][0]["solves"] <= 360
    w, V = r
    np.testing.assert_allclose(w/scale, [10., 11., 12.], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(V.conj().T @ V, np.eye(3), atol=1.e-12)
    reference = la.norm(d[:, None]*V - V*(w/scale), axis=0)
    assert max(reference) <= 1.e-8
    np.testing.assert_allclose(r.residuals/scale, reference, atol=1.e-14)


@pytest.mark.parametrize("hermitian", [False, True])
def test_near_projection_avoids_doubling_large_eigenvalues(hermitian):
    d = np.array([1.05e308, 1.12e308, 1.14e308, 1.18e308, 1.22e308])
    r = eigen.near(np.diag(d), 2, 1.1e308, hermitian=hermitian, tol=1.e300)
    assert r.info["converged"] and max(r.residuals) <= 1.e300
    np.testing.assert_allclose(r.eigenvalues/1.e308, [1.12, 1.14], rtol=1.e-12)


def test_close_shift_verifies_the_inverse_in_its_own_units():
    d = np.arange(32.)
    solves = []

    def solve(z, b):
        solves.append(z)
        return b/(d-z)

    r = eigen.near(lambda x: d*x, 3, 11.+1.e-5, n=len(d), solve_shift=solve, m=12)
    assert r.info["converged"] and r.info["matvecs"] == len(solves)
    np.testing.assert_allclose(r.eigenvalues, [10., 11., 12.], atol=1.e-10)
    assert max(r.residuals) <= r.info["tol"]


def test_scaled_inverse_does_not_override_original_residuals():
    A = np.diag(np.arange(12.)) + np.diag(np.ones(11), 1) + np.diag(np.ones(11), -1)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = eigen.near(A, 2, 4.2, tol=1.e-30)
    assert not r.info["converged"] and r.info["status"] == "residual_rejected"
    assert len(r) < 2 and np.all(r.residuals <= 1.e-30)


def test_inverse_residual_magnification_does_not_drop_repeated_values():
    d = np.random.default_rng(5).uniform(.1, 10., 226)
    w = np.round(np.arange(226) / 4) * 4
    r = eigen.near(sp.diags(w * d), 5, 172.321, M=sp.diags(d), m=17, tol=1e-9)
    assert r.info["converged"] and max(r.residuals) < 1e-9
    assert r.info["matvecs"] == r.info["shift_solver"]["shifts"][0]["solves"]
    np.testing.assert_allclose(r.eigenvalues, [172.] * 3 + [176.] * 2)


def test_near_failures_and_short_budget():
    A = sp.diags(np.arange(100.))
    with pytest.raises(ValueError, match="factor"):
        eigen.near(A, 3, 4.)
    with pytest.raises(ValueError, match="solve_shift"):
        eigen.near(lambda x: x, 2, .5, n=12)
    with pytest.raises(ValueError, match="residual"):
        eigen.near(A, 2, 3.5, solve_shift=lambda z, b: b)
    with pytest.raises(ValueError, match="real"):
        eigen.near(A, 2, 3.5, solve_shift=lambda z, b: b + 1j)
    with pytest.raises(ValueError, match="v0"):
        eigen.near(A, 2, .1, v0=np.zeros(100))
    with pytest.raises(ValueError, match="k"):
        eigen.near(A, 100, .1)
    with pytest.raises(ValueError, match="n"):
        eigen.near(A, 4, .1, m=100)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = eigen.near(A, 4, 72.55, m=5, maxiter=1)
    assert not r.info["converged"]
    assert r.info["matvecs"] == 5 and np.all(r.residuals <= r.info["tol"])


@pytest.mark.parametrize("scale", [0., 2.])
@pytest.mark.parametrize("cond", [1e2, 1e4, 1e6, 1e10])
@pytest.mark.filterwarnings("ignore:shift-invert Lanczos did not converge")
def test_stiffness_proportional_to_an_ill_conditioned_mass(scale, cond):
    for seed in range(3):
        rng = np.random.default_rng(seed)
        Q = np.linalg.qr(rng.standard_normal((40, 40)))[0]
        M = (Q * cond**-rng.random(40)) @ Q.T
        M = (M + M.T) / 2
        r = eigen.near(scale * M, 3, .3, M=M)
        np.testing.assert_allclose(r.eigenvalues, np.full(3, scale), atol=1e-14 * cond)
        V = r.eigenvectors
        np.testing.assert_allclose(V.T @ M @ V, np.eye(3), atol=1e-6)
        assert cond > 1e4 or r.info["converged"]


@pytest.mark.parametrize("offset", [1e4, 1e8])
def test_near_resolves_eigenvalues_far_from_zero(offset):
    n = 200
    A = sp.diags([-np.ones(n-1), np.full(n, 2. + offset), -np.ones(n-1)], [-1, 0, 1]).tocsr()
    d = 2. - 2.*np.cos(np.arange(1, n+1)*np.pi/(n+1))
    r = eigen.near(A, 4, sigma=offset + 1.003)
    assert r.info["converged"] and r.info["tol"] <= max(1e-9, 1e-12*offset*1.01)
    np.testing.assert_allclose(np.sort(r.eigenvalues - offset),
                               np.sort(d[np.argsort(np.abs(d - 1.003))[:4]]),
                               rtol=0., atol=1e-13*offset)
