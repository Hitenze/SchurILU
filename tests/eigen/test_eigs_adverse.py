"""eigs on badly scaled, clustered and defective problems, poor starts and small budgets.

A search may stop unconverged on these, but a converged one must match a
dense eigensolver.
"""

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen


def merit(w, which, real):
    """Smaller is better."""
    part = {"M": np.abs(w), "R": np.real(w), "I": np.abs(np.imag(w)) if real else np.imag(w)}
    return part[which[1]] if which[0] == "S" else -part[which[1]]


def check(A, r, which, atol):
    """Compare a converged selection with all the eigenvalues."""
    if not r.converged:
        return 0
    size = la.norm(A, 2)
    assert np.all(la.norm(A @ r.eigenvectors - r.eigenvectors*r.eigenvalues, axis=0)
                  <= r.info["tol"] + 1e-13*size)
    real = not np.iscomplexobj(A)
    got = np.sort(merit(r.eigenvalues, which, real))
    want = np.sort(merit(la.eigvals(A), which, real))[:len(got)]
    np.testing.assert_allclose(got, want, rtol=0., atol=atol*size + 10*r.info["tol"])
    return 1


def unitary(rng, n, real):
    X = rng.normal(size=(n, n))
    return la.qr(X if real else X + 1j*rng.normal(size=(n, n)))[0]


@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("which", ["LM", "SM", "LR", "SR", "LI"])
def test_repeated_and_clustered_eigenvalues(which, real):
    done = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(10, 60))
        d = rng.choice([-1., 0., 1., 2.], n) + rng.choice([0., 1e-12, 1e-7])*rng.normal(size=n)
        if not real:
            d = d + 1j*rng.choice([-1., 0., 1.], n)
        Q = unitary(rng, n, real)
        A = (Q*d) @ Q.conj().T
        done += check(A, eigen.eigs(A, 1 + seed % 4, which=which, seed=seed), which, 1e-12)
    assert done >= 9


def test_repeated_conjugate_pairs():
    done = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        pairs = [np.array([[a, b], [-b, a]]) for a, b in
                 [(0., 3.), (0., 3.), (0., 3.), (1., 2.), (1., 2.)]
                 + [(x, 1e-6) for x in rng.uniform(-1., 1., 12)]]
        Q = unitary(rng, 34, True)
        A = Q @ la.block_diag(*pairs) @ Q.T
        done += check(A, eigen.eigs(A, 1 + seed % 5, which=["LM", "LI", "SR"][seed % 3],
                                    left=seed % 2 == 0, seed=seed), ["LM", "LI", "SR"][seed % 3],
                      1e-12)
    assert done >= 9


@pytest.mark.parametrize("noise", [0., 1e-14, 1e-9])
def test_start_in_an_unwanted_invariant_subspace(noise):
    done = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(20, 60))
        d = np.sort(rng.normal(size=n))
        Q = unitary(rng, n, True)
        A = (Q*d) @ Q.T
        v0 = Q[:, 5:8] @ rng.normal(size=3) + noise*rng.normal(size=n)
        done += check(A, eigen.eigs(A, 2, which="LR", v0=v0, seed=seed), "LR", 1e-12)
    assert done >= 11


def test_a_few_huge_entries_do_not_hide_small_eigenvalues():
    # Rows fixed by a penalty of 1e12 leave decoupled segments of 19 points.
    n = 100
    d = np.full(n, 2.)
    d[::20] += 1e12
    A = sp.diags([d, -np.ones(n-1), -np.ones(n-1)], [0, 1, -1]).tocsr()
    for seed in range(3):
        r = eigen.eigs(A, 3, which="SR", seed=seed)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, 2. - 2.*np.cos(np.pi/20), atol=.02, rtol=0.)


def test_huge_entries_do_not_equate_different_selections():
    from schurilu.eigen._krylov_schur import _same

    limit = np.array([1e-2])    # 1e-14 of a norm of 1e12
    assert _same(np.array([1.]), np.array([1. + 1e-7]), limit, 1e12)
    assert not _same(np.array([1.]), np.array([3.]), limit, 1e12)


def test_badly_scaled_similarity():
    done = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(10, 50))
        D = 10.**(4.*rng.random(n))
        A = rng.normal(size=(n, n)) * D[:, None] / D
        done += check(A, eigen.eigs(A, 2, seed=seed), "LM", 1e-6)
    assert done >= 8


def test_defective_matrices_end_with_a_reason():
    for seed in range(12):
        rng = np.random.default_rng(seed)
        blocks = [rng.choice([1., 2., 3.])*np.eye(b) + np.eye(b, k=1)
                  for b in rng.integers(1, 5, 10)]
        J = la.block_diag(*blocks)
        Q = unitary(rng, len(J), True)
        A = Q @ J @ Q.T
        r = eigen.eigs(A, 3, which=["LM", "SM", "LR"][seed % 3], left=seed % 2 == 0, seed=seed)
        # Blocks of order four move by about eps**(1/4).
        check(A, r, ["LM", "SM", "LR"][seed % 3], 2e-3)
        assert r.converged == (r.info["reason"] == "converged")


@pytest.mark.parametrize("seed", [4846, 5081, 5562, 6506])
def test_schur_blocks_too_close_to_exchange(seed):
    from schurilu.eigen._krylov_schur import _ordered

    # LAPACK declines some exchanges inside perturbed Jordan blocks.
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 9))
    J = np.zeros((n, n))
    i = 0
    while i < n:
        b = min(int(rng.integers(1, 4)), n-i)
        J[i:i+b, i:i+b] = (rng.choice([1., 2.])*np.eye(b)
                           + rng.choice([1., 10., 100.])*np.eye(b, k=1))
        i += b
    Q = unitary(rng, n, True)
    H = Q @ J @ Q.T
    T, Z, count, _ = _ordered(H, n, n, "SM")
    assert count == n
    np.testing.assert_allclose(Z.T @ Z, np.eye(n), atol=1e-13)
    np.testing.assert_allclose(H @ Z, Z @ T, atol=1e-13*la.norm(H))


@pytest.mark.parametrize("seed", [10716, 10717, 20218, 20219])
def test_next_eigenvalue_is_resolved_before_the_search_ends(seed):
    # A second search that stopped earlier missed an eigenvalue of 10717 and 20219.
    rng = np.random.default_rng(seed)
    n, k = int(rng.integers(60, 160)), int(rng.integers(1, 7))
    P = np.where(rng.random((n, n)) < .1, rng.random((n, n)), 0.) + .1*np.eye(n)
    A = P / P.sum(axis=1)[:, None]
    which = ["LM", "LI", "SR", "LR"][seed % 4]
    r = eigen.eigs(A, k, which=which, seed=seed)
    assert r.converged
    check(A, r, which, 1e-6)


def ring(rng, n):
    """A normal matrix with all moduli within one percent of each other."""
    size, angle = 1. + .01*rng.uniform(-1., 1., n//2), rng.uniform(0., np.pi, n//2)
    pairs = [a*np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
             for a, t in zip(size, angle)]
    Q = unitary(rng, n, True)
    return Q @ la.block_diag(*pairs) @ Q.T


@pytest.mark.parametrize("n, k", [(40, 1), (40, 3), (120, 2)])
def test_almost_equal_moduli(n, k):
    for seed in range(10):
        A = ring(np.random.default_rng(seed), n)
        r = eigen.eigs(A, k, seed=seed)
        assert r.converged and r.info["m"] > 24
        check(A, r, "LM", 1e-8)
        # A fixed subspace may not suffice. It must not return other values.
        check(A, eigen.eigs(A, k, m=24, maxiter=60, seed=seed), "LM", 1e-8)


def test_largest_imaginary_parts_of_an_almost_real_spectrum():
    for seed in range(6):
        rng = np.random.default_rng(seed)
        n = 130
        A = np.where(rng.random((n, n)) < .05, rng.random((n, n)), 0.)
        A += np.diag(np.linspace(0., 50., n))
        r = eigen.eigs(A, 4, which="LI", seed=seed)
        assert r.converged
        check(A, r, "LI", 1e-8)
        check(A, eigen.eigs(A, 4, which="LI", m=24, maxiter=40, seed=seed), "LI", 1e-8)


def test_default_subspace_grows_within_the_budget():
    A = np.random.default_rng(5).normal(size=(300, 300))
    r = eigen.eigs(A, 4, which="LR", left=True)
    assert r.converged and 24 < r.info["m"] <= 96
    check(A, r, "LR", 1e-7)
    r = eigen.eigs(A, 4, which="LR", maxiter=15)
    assert r.info["right_steps"] <= r.info["arnoldi_budget_per_side"] == 15*24
    assert eigen.eigs(A, 4, which="LR", m=30, maxiter=40).info["m"] == 30


@pytest.mark.parametrize("offset", [1e4, 1e8])
@pytest.mark.parametrize("options", [dict(which="LR"), dict(sigma=.3)])
def test_eigenvalues_close_together_far_from_zero(offset, options):
    d = np.linspace(-1., 1., 100)
    Q = unitary(np.random.default_rng(0), 100, True)
    want = d[np.argsort(np.abs(d - options.get("sigma", 1.)))[:3]]
    if "sigma" in options:
        options = dict(sigma=offset + options["sigma"])
    for A in (sp.diags(offset + d).tocsr(), (Q*(offset + d)) @ Q.T):
        r = eigen.eigs(A, 3, **options)
        assert r.converged and np.all(r.eigenvalues.imag == 0.)
        np.testing.assert_allclose(r.eigenvalues.real - offset, want, rtol=0.,
                                   atol=1e-7 + 1e-12*offset)


def test_left_search_continues_until_it_meets_the_right_values():
    for seed in range(20, 32):
        A = np.random.default_rng(seed).normal(size=(60, 60))
        r = eigen.eigs(A, 3, left=True, seed=seed)
        assert r.converged
        assert np.all(la.norm(A.T @ r.left_eigenvectors - r.left_eigenvectors
                              * r.eigenvalues.conj(), axis=0) <= r.info["tol"])
    r = eigen.eigs(np.roll(np.eye(40), 1, axis=0), 3, left=True)
    assert r.converged


def test_small_budgets_are_not_converged_too_early():
    done = 0
    for seed in range(120):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(8, 50))
        k = int(rng.integers(1, 5))
        A = rng.normal(size=(n, n)) + (1j*rng.normal(size=(n, n)) if seed % 3 == 0 else 0.)
        m, maxiter = int(rng.integers(k+2, n+1)), int(rng.integers(1, 8))
        which = ["LM", "SR", "LI"][seed % 3]
        r = eigen.eigs(A, k, which=which, m=m, maxiter=maxiter, seed=seed)
        assert r.info["right_steps"] <= m*maxiter
        done += check(A, r, which, 1e-6)
    assert 10 <= done < 120


@pytest.mark.parametrize("distance", [1e-4, 1e-9, 1e-13])
@pytest.mark.parametrize("sparse", [True, False])
def test_shift_next_to_an_eigenvalue(distance, sparse):
    for seed in range(4):
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(50, 50)) + (1j*rng.normal(size=(50, 50)) if seed % 2 else 0.)
        w = la.eigvals(A)[7]
        sigma = w*(1. + distance)
        r = eigen.eigs(sp.csr_matrix(A) if sparse else A, 1, sigma=sigma, left=True)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues[0], w, rtol=1e-11)
        factors = la.lu_factor(A - sigma*np.eye(50))
        r = eigen.eigs(A, 1, sigma=sigma, solve_shift=lambda z, b: la.lu_solve(factors, b))
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues[0], w, rtol=1e-11)


def test_adjoint_is_compared_with_the_matrix():
    A = np.random.default_rng(0).normal(size=(40, 40))
    for B in (A.T, A * (1. + 1e-6*np.random.default_rng(1).normal(size=A.shape))):
        wrong = LinearOperator(A.shape, matvec=lambda x: A @ x, rmatvec=lambda x, B=B: B.T @ x,
                               dtype=float)
        with pytest.raises(ValueError, match="adjoint"):
            eigen.eigs(wrong, 2, left=True)
    assert eigen.eigs(wrong, 2, left=True, tol=1e-3).converged
    missing = LinearOperator(A.shape, matvec=lambda x: A @ x, dtype=float)
    with pytest.raises(TypeError, match="rmatvec"):
        eigen.eigs(missing, 2, left=True)
    assert eigen.eigs(missing, 2).converged


@pytest.mark.parametrize("scale", [1e-300, 1e-200, 1e200, 1e300])
def test_units_do_not_change_the_search(scale):
    A = np.random.default_rng(3).normal(size=(40, 40))
    a, b = (eigen.eigs(X, 2, left=True, seed=1) for X in (A, scale*A))
    assert a.converged and b.converged and a.info["matvecs"] == b.info["matvecs"]
    np.testing.assert_allclose(b.eigenvalues/scale, a.eigenvalues, rtol=1e-6)


def test_no_floating_point_errors_on_zero_and_identity():
    for A, value in ((np.zeros((30, 30)), 0.), (np.eye(30), 1.), (1e-300*np.eye(30), 1e-300)):
        with np.errstate(all="raise"):
            r = eigen.eigs(A, 3, left=True)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, value, rtol=1e-12)
