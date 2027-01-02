"""Extreme operators, product budgets and multiplicity checks."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, splu

from schurilu import eigen
from schurilu.eigen.linalg._trlanczos import SequentialSpace

EPS = np.finfo(float).eps


@pytest.mark.parametrize("which", ["SA", "LA"])
@pytest.mark.parametrize("form", ["dense", "sparse", "operator"])
def test_extreme_pairs(which, form):
    values = np.array([1., 1., 1., 2., 2.00001, *range(3, 29)])
    q = np.linalg.qr(np.random.default_rng(18).normal(size=(len(values), len(values))))[0]
    A = (q * values) @ q.T
    M = {"dense": A, "sparse": sp.csc_matrix(A),
         "operator": LinearOperator(A.shape, matvec=A.__matmul__, dtype=float)}[form]
    res = eigen.extreme(M, 3, which=which, m=14, seed=3, tol=1e-9)
    w, V = res
    assert isinstance(res, eigen.EigResult) and isinstance(res, eigen.ExtremeResult)
    assert res.converged and res.nconv == 3 and res.restarts >= 1
    assert res.matvecs <= res.info["budget"]
    np.testing.assert_allclose(w, values[:3] if which == "SA" else values[:-4:-1], atol=1e-10)
    np.testing.assert_allclose(V.T @ V, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(res.residuals, np.linalg.norm(A @ V - V*w, axis=0), atol=1e-12)
    if which == "SA":
        np.testing.assert_allclose(V @ V.T, q[:, :3] @ q[:, :3].T, atol=2e-9)


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
def test_positive_absolute_tolerance_below_machine_epsilon(method):
    scale = 1.e-20
    d = np.arange(25.)
    tol = scale*1.e-8
    r = eigen.extreme(np.diag(scale*d), 3, method=method, tol=tol)
    assert r.converged and r.info["tol"] == tol
    w, V = r
    np.testing.assert_allclose(w/scale, d[:3], atol=1.e-10, rtol=0.)
    assert max(np.linalg.norm(d[:, None]*V - V*(w/scale), axis=0)) <= 1.e-8
    assert max(r.residuals) <= tol
    zero = eigen.extreme(np.zeros((6, 6)), 1, method=method, tol=0.)
    assert zero.converged and zero.info["tol"] == np.finfo(float).eps


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
@pytest.mark.parametrize("which", ["SA", "LA"])
@pytest.mark.parametrize("offset", [1e4, -1e6, 1e8])
def test_eigenvalues_close_together_far_from_zero(method, which, offset):
    # A limit of 1e-8 |lambda| would exceed the gaps, or even the whole spectrum.
    d = np.linspace(-1., 1., 100)
    q = np.linalg.qr(np.random.default_rng(0).normal(size=(100, 100)))[0]
    B = (q * d) @ q.T
    for A in (sp.diags(offset + d).tocsr(), offset*np.eye(100) + .5*(B + B.T)):
        r = eigen.extreme(A, 3, which=which, method=method, maxiter=400)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues - offset, d[:3] if which == "SA" else d[:-4:-1],
                                   rtol=0., atol=1e-6 + 1e-13*abs(offset))


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
@pytest.mark.parametrize("which", ["SA", "LA"])
@pytest.mark.parametrize("offset", [1e10, 1e11, 1e12, -1e13])
def test_converged_only_up_to_rounding_far_from_zero(method, which, offset):
    # The spectrum is narrower than 1e-10 |lambda|.
    d = offset + np.linspace(0., 1., 1001)
    exact = d.min() if which == "SA" else d.max()
    for seed in range(3):
        for maxiter in (2, 400):
            r = eigen.extreme(sp.diags(d).tocsr(), 1, which=which, method=method, seed=seed,
                              maxiter=maxiter)
            assert r.converged or maxiter == 2
            if r.converged:
                # A residual cannot tell the end from its neighbor at a distance of 1e-3.
                error = abs(r.eigenvalues[0] - exact)
                assert error <= 1.1e-3 + 10 * np.finfo(float).eps * abs(offset)


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("tol", [None, 0.])
def test_trlan_basis_stays_orthogonal_next_to_rounding(tol, k):
    # The new directions are about ten rounding errors of a product long.
    n = 400
    d = 1e14 + np.r_[np.random.default_rng(0).random(n - 2), -.5, 1.5]
    r = eigen.extreme(sp.diags(d).tocsr(), k, which="LA", method="trlan", tol=tol, maxiter=60)
    np.testing.assert_allclose(r.eigenvectors.T @ r.eigenvectors, np.eye(k), atol=1e-13)
    # Without convergence the rounding errors of 60 cycles add up.
    np.testing.assert_allclose(r.eigenvalues, np.sort(d)[:-k-1:-1], rtol=0.,
                               atol=.5 if r.converged else 2.)


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
@pytest.mark.parametrize("k", [1, 4])
def test_width_hidden_by_rounding(method, k):
    q = np.linalg.qr(np.random.default_rng(1).normal(size=(500, 500)))[0]
    A = (q * 1e12) @ q.T
    for seed in range(3):
        r = eigen.extreme(.5*(A + A.T), k, method=method, seed=seed)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, 1e12, rtol=1e-14)


def random_spd(n, cond, rng):
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    M = (q * np.geomspace(1 / cond, 1., n)) @ q.T
    return (M + M.T) / 2


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
@pytest.mark.parametrize("matrix", ["laplacian", "biharmonic"])
def test_products_with_large_rounding_errors(method, matrix):
    # L^-1 K L^-T is the identity up to about 500 eps.
    m = 400 if matrix == "laplacian" else 20
    K = sp.diags([-np.ones(m-1), 2*np.ones(m), -np.ones(m-1)], [-1, 0, 1]).tocsr()
    if matrix == "biharmonic":
        K = sp.kronsum(K, K).tocsr()
        K = K @ K
    L = np.linalg.cholesky(K.toarray())
    A = LinearOperator(K.shape, dtype=float, matvec=lambda x: la.solve_triangular(
        L, K @ la.solve_triangular(L, x, lower=True, trans="T"), lower=True))
    for k, which, seed in ((1, "SA", 0), (3, "SA", 1), (1, "LA", 2), (3, "LA", 3)):
        r = eigen.extreme(A, k, which=which, method=method, seed=seed)
        assert r.converged and r.matvecs < 400
        assert np.all(r.residuals <= r.info["tol"]) and r.info["tol"] < 2e-12
        np.testing.assert_allclose(r.eigenvalues, 1., atol=1e-12)


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
def test_rounding_errors_wider_than_the_spectrum(method):
    A = LinearOperator((400, 400), matvec=lambda x: np.round(x * 2.**46) / 2.**46, dtype=float)
    for k in (1, 2, 3):
        for seed in range(3):
            r = eigen.extreme(A, k, method=method, seed=seed)
            assert r.converged and r.matvecs < 200
            np.testing.assert_allclose(r.eigenvalues, 1., atol=1e-12)


@pytest.mark.parametrize("offset", [0., 1e6, 1e10])
@pytest.mark.parametrize("cond", [1e2, 1e6])
def test_ill_conditioned_dense_mass(cond, offset):
    n = 100
    for seed in range(3):
        rng = np.random.default_rng([28, seed])
        M, u = random_spd(n, cond, rng), np.linalg.qr(rng.standard_normal((n, n)))[0]
        L = np.linalg.cholesky(M)
        # Without an offset the smallest eigenvalue is 0.
        K = L @ (u * np.r_[0., .1, .5 + .5*rng.random(n-2)]) @ u.T @ L.T
        solve = la.cho_factor(M)
        r = eigen.extreme((K + K.T)/2 + offset*M, 1, M=M, seed=seed, maxiter=200,
                          preconditioner=lambda v: la.cho_solve(solve, v))
        assert r.converged and r.matvecs < 100
        error = 1e-15 * np.sqrt(cond) * max(1., offset)
        assert abs(r.eigenvalues[0] - offset) <= 10*error + 1e-11


@pytest.mark.parametrize("n, k", [(100, 100), (400, 400), (200, 100)])
def test_gram_matrix_of_an_orthonormal_basis(n, k):
    q = np.linalg.qr(np.random.default_rng(5).standard_normal((n, n)))[0]
    r = eigen.extreme((q.T @ q + (q.T @ q).T)/2, k, allow_dense=True)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, 1., atol=2e-14)


def random_far_from_zero(seed, offset, n=300):
    rng = np.random.default_rng([283, seed])
    w = rng.random(n)
    if seed % 2:
        w[::2] = w[1::2]
    q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    A = (q * w) @ q.T
    return (A + A.T)/2 + offset*np.eye(n), np.sort(w)


def test_full_dense_spectrum_far_from_zero():
    A, w = random_far_from_zero(0, 1e12)
    r = eigen.extreme(A, 300, allow_dense=True)
    assert r.converged
    # The shifted solve loses only the rounding of A itself.
    np.testing.assert_allclose(r.eigenvalues - 1e12, w, rtol=0., atol=5e-4)


@pytest.mark.parametrize("which", ["SA", "LA"])
@pytest.mark.parametrize("offset, scale", [(1e11, 1.), (-1e12, 1.), (1e12, 2.**980), (-1e11, 2.**-960)])
def test_trlan_is_accurate_far_from_zero(which, offset, scale):
    errors = []
    for seed in range(8):
        A, w = random_far_from_zero(seed, offset)
        r = eigen.extreme(scale*A, 10, which=which, method="trlan", seed=seed, maxiter=300)
        assert r.converged and r.matvecs < 1000
        w = w[:10] if which == "SA" else w[::-1][:10]
        errors.append(abs(r.eigenvalues/scale - offset - w).max() / (EPS*abs(offset)))
    # The errors stay those of the products: the offset is not in the small eigenproblem.
    assert np.median(errors) < 4, errors


@pytest.mark.parametrize("method, offset, k, typical", [
    ("trlan", 1e11, 10, 4), ("trlan", 1e12, 10, 4), ("trlan", 1e12, 1, 4),
    ("lobpcg", 1e11, 10, 15), ("lobpcg", 1e12, 10, 15), ("lobpcg", 1e12, 1, 8)])
def test_slow_convergence_is_not_taken_for_rounding(method, offset, k, typical):
    errors = []
    for seed in range(24 if k == 1 else 8):
        A, w = random_far_from_zero(seed, offset)
        r = eigen.extreme(A, k, method=method, seed=seed, maxiter=300)
        assert r.converged and r.matvecs < 3000
        errors.append(abs(r.eigenvalues - offset - w[:k]).max() / (EPS*offset))
    # Single runs scatter up to the limit of the residuals, about 100 eps.
    assert max(errors) < 150 and np.median(errors) < typical, errors


@pytest.mark.parametrize("offset, light", [(1e9, 1e-10), (1e11, 1e-6), (1e12, 1e-10)])
def test_light_masses_far_from_zero(offset, light):
    # The 2-norm of the residual hides the errors in the light entries.
    n = 300
    for seed in range(4):
        rng = np.random.default_rng(seed)
        w, m, some = rng.random(n), rng.uniform(.5, 1., n), rng.permutation(n)[:60]
        m[some] *= light
        w[some[:3]] = [-.03, -.02, -.01]
        r = eigen.extreme(sp.diags(m * (offset + w)), 3, M=sp.diags(m), seed=seed, maxiter=400)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues - offset, [-.03, -.02, -.01], atol=4e-3)


@pytest.mark.parametrize("offset", [0., 1e7])
def test_pencil_with_a_common_offset(offset):
    rng = np.random.default_rng(2)
    n = 60
    root = 10.**rng.uniform(-2., 2., n)
    T = 2.*np.eye(n) - .5*np.eye(n, k=1) - .5*np.eye(n, k=-1)
    d = np.linspace(1., 2., n)
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    C = np.linalg.cholesky(T) @ q
    M, B = (root[:, None] * X * root for X in (T, (C*d) @ C.T))
    A = offset*M + .5*(B + B.T)
    r = eigen.extreme(A, 3, M=M, maxiter=400)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues - offset, d[:3], rtol=0., atol=1e-6)


@pytest.mark.parametrize("which", ["LA", "SA"])
@pytest.mark.parametrize("options", [{}, {"m": 2, "allow_dense": True}, {"tol": 1.e300}])
def test_spectral_width_can_exceed_float64(which, options):
    A = np.diag([-1.e308, 1.e308])
    with np.errstate(over="raise", invalid="raise"):
        r = eigen.extreme(A, 1, which=which, **options)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues / 1.e308, [1. if which == "LA" else -1.])
    assert np.isfinite(r.info["tol"])


def test_multiples_of_the_identity_converge():
    for method in ("trlan", "lobpcg"):
        r = eigen.extreme(1e6*np.eye(50), 4, method=method)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, 1e6, rtol=1e-13)


@pytest.mark.parametrize("scale", [1.e-200, 1.e200])
def test_trlan_avoids_squaring_extreme_lengths(scale):
    d = np.arange(25.)
    result = eigen.extreme(np.diag(scale*d), 3, m=9, tol=scale*1.e-8)
    assert result.converged and result.info["multiplicity"] == "independent_search"
    assert result.matvecs <= result.info["budget"]
    w, V = result
    np.testing.assert_allclose(w/scale, d[:3], atol=1.e-10, rtol=0.)
    reference = np.linalg.norm(d[:, None]*V - V*(w/scale), axis=0)
    np.testing.assert_allclose(result.residuals/scale, reference, atol=1.e-14)
    assert max(reference) <= 1.e-8


def test_dense_symmetrization_preserves_large_finite_entries():
    A = np.diag([1.05e308, 1.12e308])
    r = eigen.extreme(A, 1, allow_dense=True, m=2, tol=1.e300)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, [A[0, 0]])


@pytest.mark.parametrize("check", [True, False])
def test_single_step_cycles_can_retain_the_requested_pairs(check):
    d = np.arange(6.)
    products = []

    def action(x):
        products.append(x.copy())
        return d*x

    A = LinearOperator((6, 6), matvec=action, dtype=float)
    r = eigen.extreme(A, 3, m=1, tol=1e-8, maxiter=100, check_multiplicity=check)
    assert r.converged and r.nconv == 3
    assert len(products) == r.matvecs <= r.info["budget"] == 103
    np.testing.assert_allclose(r.eigenvalues, d[:3], atol=1.e-10)
    np.testing.assert_allclose(d[:, None]*r.eigenvectors, r.eigenvectors*d[:3], atol=1.e-8)


def test_zero_residual_at_smallest_positive_tolerance():
    tol = np.nextafter(0., 1.)
    r = eigen.extreme(np.zeros((20, 20)), 3, tol=tol, m=4, maxiter=10)
    assert r.converged and r.info["tol"] == tol
    np.testing.assert_array_equal(r.residuals, np.zeros(3))


def test_budget_includes_final_verification():
    a = np.arange(50., dtype=float)
    calls = []
    buf = np.zeros_like(a)

    def mv(x):
        calls.append(1)
        buf[:] = x * a
        return buf

    op = SimpleNamespace(matvec=mv, shape=(50, 50), dtype=float)
    short = eigen.extreme(op, 3, m=6, maxiter=1, tol=1e-12)
    assert len(calls) == short.matvecs == 9 == short.info["budget"]
    assert short.info["reason"] == "iteration_limit"
    assert not short.converged and short.nconv == 0
    np.testing.assert_allclose(
        short.residuals, np.linalg.norm(a[:, None]*short.eigenvectors
                                        - short.eigenvectors*short.eigenvalues, axis=0))
    calls.clear()
    start = np.r_[np.zeros(5), np.ones(45)] * 1.e300
    full = eigen.extreme(op, 3, v0=start, m=15, maxiter=80, tol=1e-9)
    assert len(calls) == full.matvecs <= 15 * 80 + 3
    assert full.converged and full.info["multiplicity"] == "independent_search"
    np.testing.assert_allclose(full.eigenvalues, [0, 1, 2], atol=1e-9)
    assert all(full.residuals <= 1e-9)


@pytest.mark.parametrize("m", [1, 2, 20])
def test_budget_includes_the_rounding_errors(m):
    rng = np.random.default_rng(0)
    A = 1e6 * np.eye(20) + np.diag(rng.uniform(size=20))
    for maxiter in range(1, 13):
        calls = []

        def inaccurate(x):
            calls.append(1)
            return A @ x * (1 + 1e-12 * rng.normal(size=20))

        op = LinearOperator((20, 20), matvec=inaccurate, dtype=float)
        r = eigen.extreme(op, 2, m=m, maxiter=maxiter, allow_dense=m == 20)
        assert len(calls) == r.matvecs <= r.info["budget"]


def test_dense_opt_in_and_scalar():
    calls = []
    A = SimpleNamespace(shape=(3, 3), dtype=float, matvec=lambda x: calls.append(None) or -x)
    for kw in (dict(k=3), dict(k=1, m=3)):
        with pytest.raises(ValueError, match="allow_dense"):
            eigen.extreme(A, **kw)
    assert not calls
    r = eigen.extreme(A, 3, allow_dense=True)
    assert r.converged and r.info["dense"] and len(calls) == r.matvecs
    np.testing.assert_allclose(r.eigenvalues, -1)
    np.testing.assert_allclose(eigen.extreme([[7.]], 1).eigenvalues, [7.])
    with pytest.raises(ValueError, match="nonzero"):
        eigen.extreme([[7.]], 1, v0=[0.])
    r = eigen.extreme(np.diag([1., 2., 3.]), 2)
    assert r.converged and not r.info["dense"]


@pytest.mark.parametrize("options", [
    dict(k=0), dict(k=True), dict(k=7), dict(k=2, which="LM"),
    dict(k=1, method="unknown"), dict(k=1, tol=np.nan), dict(k=2, m=0),
    dict(k=2, tr_factor=1.1), dict(k=2, seed=-2), dict(k=1, maxiter=-3),
    dict(k=1, allow_dense=1), dict(k=1, check_multiplicity="true"),
])
def test_option_checks(options):
    with pytest.raises((TypeError, ValueError)):
        eigen.extreme(sp.eye(6), **options)


def test_operator_checks():
    with pytest.raises(TypeError, match="shape"):
        eigen.extreme(lambda x: x, 3)
    with pytest.raises(ValueError, match="symmetric"):
        eigen.extreme(np.array([[1., 2.], [3., 4.]]), 1)
    fake = SimpleNamespace(shape=(4, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="square"):
        eigen.extreme(fake, 2)
    fake.shape = (4, 4)
    with pytest.raises(TypeError, match="matvec"):
        eigen.extreme(fake, 2)
    fake.matvec = lambda x: x
    fake.is_symmetric = False
    with pytest.raises(ValueError, match="symmetric"):
        eigen.extreme(fake, 2)
    fake.is_symmetric = True
    fake.is_hermitian = False
    with pytest.raises(ValueError, match="symmetric"):
        eigen.extreme(fake, 2)
    fake.is_hermitian = True
    fake.dtype = np.float32
    with pytest.raises(TypeError, match="float64"):
        eigen.extreme(fake, 2)
    fake.dtype = np.complex128
    with pytest.raises(TypeError, match="real"):
        eigen.extreme(fake, 2, method="trlan")
    fake.dtype = float
    fake.matvec = lambda x: 1j * x
    with pytest.raises(TypeError, match="real"):
        eigen.extreme(fake, 2)


def test_repeated_zero_converges_after_independent_restarts():
    # Retained vectors couple to the new Krylov basis at the level of their
    # residuals. Losing part of these couplings stopped the search for good.
    n, zeros = 40, 21
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((n, n)))[0]
    A = (Q * np.r_[np.zeros(zeros), np.arange(1., n-zeros+1)]) @ Q.T
    A = (A + A.T)/2
    for seed in range(20):
        r = eigen.extreme(A, 6, seed=seed)
        assert r.converged, (seed, r.info)
        np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-10)
        np.testing.assert_allclose(r.eigenvectors.T @ r.eigenvectors, np.eye(6), atol=1e-12)


def test_dense_solution_reports_an_unreachable_tolerance():
    A = np.random.default_rng(4).standard_normal((30, 30))
    A = A + A.T
    r = eigen.trlan(A.__matmul__, 30, 3, m=30, tol=np.nextafter(0., 1.))
    assert not r.converged and r.nconv < 3 == r.ritz_converged
    assert eigen.trlan(A.__matmul__, 30, 3, m=30).converged


@pytest.mark.parametrize("m", [1, 2])
def test_trlan_checks_the_residuals_of_a_full_basis(m):
    A = 1e8 * np.array([[1., 2.], [2., 3.]])
    calls = []

    def multiply(x):
        calls.append(1)
        return A @ x

    r = eigen.trlan(multiply, 2, 1, m=m, tol=1e-12, nreturn=2)
    assert r.matvecs == len(calls) == 3 and len(r.residuals) == 1
    assert r.converged == (r.residuals[0] <= 1e-12) and r.nconv == int(r.converged)
    calls.clear()
    r = eigen.trlan(multiply, 2, 2, m=1, maxiter=1)
    assert len(calls) == r.matvecs == 2 and not r.converged


@pytest.mark.parametrize("own_space", [False, True])
def test_trlan_keeps_its_basis_from_the_function(own_space):
    d = np.arange(1., 401.)

    def multiply(x):
        z = np.ascontiguousarray(x)
        y = d * z
        z[:] = 0.
        return y

    space = SequentialSpace(400, np.random.default_rng(0)) if own_space else None
    r = eigen.trlan(multiply, 400, 3, which="LA", space=space)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, [400., 399., 398.], rtol=1e-12)


def test_trlan_leaves_the_result_of_the_function_alone():
    """The function may keep its input or return it, also read-only."""
    saved = []

    def identity(x):
        saved.append(x)
        x.flags.writeable = len(saved) % 2 == 0
        return x

    space = SequentialSpace(8, np.random.default_rng(0))
    r = eigen.trlan(identity, 8, 1, m=2, space=space)
    assert r.converged and r.eigenvalues[0] == pytest.approx(1., rel=1e-14)
    np.testing.assert_allclose([np.linalg.norm(x) for x in saved], 1., rtol=1e-14)


def test_trlan_keeps_its_basis_from_the_space():
    class Space(SequentialSpace):
        def orth(self, Q, x):
            work = np.asfortranarray(Q)
            result = super().orth(work, x)
            work.fill(0)
            return result

    with pytest.raises(ValueError, match="read-only"):
        eigen.trlan(np.arange(1., 9.).__mul__, 8, 1, m=7,
                    space=Space(8, np.random.default_rng(0)))


def test_trlan_returns_the_vectors_it_has_checked():
    for seed in range(100):
        B = np.random.default_rng(seed).normal(size=(4, 4))
        A = (B + B.T) * 2**20
        r = eigen.trlan(A.__matmul__, 4, 1, m=3, nreturn=3, tol=2e-9, check_multiplicity=False)
        x = r.eigenvectors[:, 0].copy()
        assert np.linalg.norm(A @ x - r.eigenvalues[0] * x) == r.residuals[0]


def test_trlan_counts_its_products():
    d = 1e13 + np.array([254, 127, 6, 99, 354, 103]) / 512
    for seed in range(40):
        calls = []
        A = LinearOperator((6, 6), matvec=lambda x: calls.append(1) or d * x, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = eigen.extreme(A, 1, m=3, maxiter=3, seed=seed)
        assert len(calls) == r.matvecs <= r.info["budget"]


def test_restart_skips_a_random_vector_inside_the_basis():
    for seed in range(20):
        n = 4 + seed % 8
        start = np.random.default_rng(seed).random(n)
        with np.errstate(invalid="raise", divide="raise"):
            r = eigen.extreme(np.eye(n), 2, v0=start, seed=seed)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, 1.)
        np.testing.assert_allclose(r.eigenvectors.T @ r.eigenvectors, np.eye(2), atol=1e-12)


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
def test_harmless_underflow_and_a_shape_given_as_a_list(method):
    d = np.r_[1e-200, np.arange(2., 31.)]
    start = np.full(30, 1e-200)
    start[0] = 1.
    A = SimpleNamespace(shape=[30, 30], dtype=float, matvec=lambda x: d*x)
    with np.errstate(all="raise"):
        r = eigen.extreme(A, 2, method=method, v0=start)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, d[:2], atol=1e-10)


def test_large_entries_do_not_hide_small_eigenvalues():
    # Boundary rows fixed by a penalty of 1e12.
    n = 200
    d = np.full(n, 2.)
    d[::20] += 1e12
    A = sp.diags([d, -np.ones(n-1), -np.ones(n-1)], [0, 1, -1]).tocsr()
    exact = 2. - 2.*np.cos(np.pi/20)     # ten decoupled segments of 19 points
    for preconditioner in (None, splu(A.tocsc())):
        for seed in range(5):
            r = eigen.extreme(A, 3, seed=seed, preconditioner=preconditioner)
            assert r.converged
            # The limit is 0.01 here, and the next eigenvalue is 0.07 away.
            np.testing.assert_allclose(r.eigenvalues, exact, atol=.02, rtol=0.)
