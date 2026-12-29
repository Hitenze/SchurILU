"""eigs on badly scaled, clustered and defective problems, poor starts and small budgets.

A search may stop unconverged on these, but a converged one must match a
dense eigensolver.
"""

import tracemalloc

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen
from schurilu.eigen import _krylov_schur
from schurilu.eigen._block_space import BlockSpace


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


def test_ordinary_dense_matrix_needs_a_larger_subspace():
    # 96 vectors do not separate the leading eigenvalues from the next ones.
    A = np.random.default_rng(0).normal(size=(1000, 1000))
    r = eigen.eigs(A, 4)
    assert r.converged and 96 < r.info["m"] < 1000 and r.info["matvecs"] < 2500
    check(A, r, "LM", 1e-7)


def test_growth_stops_at_the_memory_and_the_budget(monkeypatch):
    # The eigenvalues lie on a circle, so no selection is ever confirmed.
    A = sp.csr_matrix(np.roll(np.eye(400), 1, axis=0))
    r = eigen.eigs(A, 2, maxiter=40)
    assert not r.converged and 24 < r.info["m"] < 400
    assert 24*40 - r.info["m"] < r.info["right_steps"] <= 24*40
    for maxiter in range(11, 40, 4):
        assert eigen.eigs(A, 2, maxiter=maxiter).info["right_steps"] <= 24*maxiter
    cycles = r.restarts + 1
    assert r.info["matvecs"] <= r.info["right_steps"] + 3*3*cycles
    # One value outside a circle. The second search grows quickly here, also
    # with little of the budget left.
    d = np.exp(2j*np.pi*np.arange(400)/400)
    d[0] = 1.1
    for maxiter in range(20, 32):
        r = eigen.eigs(sp.diags(d).tocsr(), 1, maxiter=maxiter)
        assert r.info["right_steps"] <= 24*maxiter
    monkeypatch.setattr(_krylov_schur, "_BASIS_ENTRIES", 150*400)
    assert eigen.eigs(A, 2).info["m"] == 150
    monkeypatch.setattr(_krylov_schur, "_BASIS_ENTRIES", 0)
    assert eigen.eigs(A, 2).info["m"] == 96


@pytest.mark.parametrize("options, vectors", [(dict(m=60, top=3.), 230),
                                              (dict(maxiter=25, top=1.), 264)])
def test_peak_memory(options, vectors):
    n = 10000
    d = np.linspace(0., 1., n)
    d[-1] = options.pop("top")
    side = .5*np.ones(n - 1)
    A = sp.diags([d, side, -side], [0, 1, -1]).tocsr()
    tracemalloc.start()
    try:
        r = eigen.eigs(A, 1, which="LR", **options)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert r.converged == (d[-1] > 1.) and r.info["m"] == (60 if r.converged else 96)
    assert peak <= vectors * 8*n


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
        # The limit follows the width of the spectrum, not the offset.
        assert r.info["tol"] <= 1.1e-8 + 1.1e-12*offset


def test_left_search_continues_until_it_meets_the_right_values():
    for seed in range(20, 32):
        A = np.random.default_rng(seed).normal(size=(60, 60))
        r = eigen.eigs(A, 3, left=True, seed=seed)
        assert r.converged
        assert np.all(la.norm(A.T @ r.left_eigenvectors - r.left_eigenvectors
                              * r.eigenvalues.conj(), axis=0) <= r.info["tol"])
    r = eigen.eigs(np.roll(np.eye(40), 1, axis=0), 3, left=True)
    assert r.converged


def test_left_search_stops_when_the_right_values_are_out_of_reach():
    # The second eigenvalue is too ill-conditioned for both residuals.
    A = np.diag(np.linspace(1., 2., 40)) + .3*np.eye(40, k=1)
    r = eigen.eigs(A, 2, left=True, m=30)
    assert r.info["reason"] == "left_residual"
    assert np.all(r.residuals <= r.info["tol"]) and np.any(r.left_residuals > r.info["tol"])
    assert r.info["verified_residuals"] == np.sum(r.left_residuals <= r.info["tol"]) < 2
    assert r.info["left_steps"] < 1000


def test_schur_vectors_have_to_meet_the_limit_too():
    reasons = []
    for seed in range(150):
        rng = np.random.default_rng(seed)
        X = np.eye(11) + 10.**rng.uniform(-1., 1.) * np.triu(rng.normal(size=(11, 11)), 1)
        d = np.sort(rng.uniform(size=11))[::-1]
        d[1] = d[0] - 10.**rng.uniform(-9., -3.)
        r = eigen.eigs(la.solve(X, d[:, None]*X), 3, tol=1e-13, seed=seed)
        reasons.append(r.info["reason"])
        if r.converged:
            assert np.all(r.info["schur_residuals"] <= 1e-13)
        if reasons[-1] == "subspace_residual":
            assert np.all(r.residuals <= 1e-13) and np.any(r.info["schur_residuals"] > 1e-13)
    assert {"converged", "subspace_residual"} <= set(reasons)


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


def test_rounding_allowance_does_not_accept_a_wrong_solve():
    A = np.random.default_rng(0).normal(size=(50, 50))
    sigma = np.max(la.eigvals(A).real[la.eigvals(A).imag == 0.]) + 1e-5
    factors = la.lu_factor(A - sigma*np.eye(50))
    noise = np.random.default_rng(1).normal(size=50)

    def solve(error):
        def fun(z, b):
            y = la.lu_solve(factors, b)
            return y + error*la.norm(b)*noise
        return fun

    assert eigen.eigs(A, 1, sigma=sigma, solve_shift=solve(0.)).converged
    with pytest.raises(ValueError, match="failed residual check"):
        eigen.eigs(A, 1, sigma=sigma, solve_shift=solve(1e-8))


def test_unfinished_search_names_inaccurate_solves():
    A = np.random.default_rng(0).normal(size=(260, 260))
    r = eigen.eigs(A, 3, sigma=la.eigvals(A)[7]*(1. + 1e-14), maxiter=30, left=True)
    assert r.info["reason"] == "shift_residual"
    assert r.info["shift_max_relative_residual"] > r.info["shift_tol"]


def test_inaccurate_solves_do_not_hide_another_reason():
    # Jordan blocks of order 3. The whole space does not use the solves.
    A = np.kron(np.diag(np.arange(1., 41.)), np.eye(3)) + np.kron(np.eye(40), np.eye(3, k=1))
    r = eigen.eigs(A, 3, sigma=5.001, m=120)
    assert r.info["shift_max_relative_residual"] > r.info["shift_tol"]
    assert r.info["reason"] == "ill_conditioned_eigenvectors"


def test_repeated_zero_eigenvalue_has_independent_vectors():
    d = np.r_[np.ones(7), np.zeros(293)]
    for seed in range(20):
        r = eigen.eigs(sp.diags(d).tocsr(), 3, which="SM", left=True, seed=seed)
        assert r.converged and np.all(np.abs(r.eigenvalues) < 1e-13)
        assert r.info["eigenvector_rank"] == 3


def test_dense_factors_without_accuracy():
    A = np.roll(np.eye(280), 1, axis=0)
    sigma = .6586 + .4713j
    with pytest.raises(ValueError, match="LU factors .* sparse matrix"):
        eigen.eigs(A, 2, sigma=sigma)
    r = eigen.eigs(sp.csr_matrix(A), 2, sigma=sigma)
    assert r.converged
    w = np.exp(2j*np.pi*np.arange(280)/280)
    want = np.sort(np.abs(w - sigma))[:2]
    np.testing.assert_allclose(np.sort(np.abs(r.eigenvalues - sigma)), want, rtol=1e-7)


def test_basis_stays_orthogonal_for_an_almost_singular_shift():
    # Every new vector is almost in the span of the earlier ones.
    d = np.random.default_rng(12).uniform(-1., 1., 101)
    r = eigen.eigs(np.diag(d) + .6*np.eye(101, k=1), 2, sigma=.1, m=24)
    assert r.info["schur_orthogonality_error"] < 1e-11
    space = BlockSpace(np.eye(101))
    rng = np.random.default_rng(0)
    Q = unitary(rng, 101, True)[:, :8]
    Q[:, 1] += 1e-7*Q[:, 0]
    for size in (1e-6, 1e-9, 1e-12):
        y = _krylov_schur._orth(space, Q, Q[:, :1] + size*rng.normal(size=(101, 1)))
        assert np.max(np.abs(Q.T @ y)) < 2e-8 and abs(la.norm(y) - 1.) < 1e-14
    assert _krylov_schur._orth(space, Q, Q @ rng.normal(size=(8, 1))) is None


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
