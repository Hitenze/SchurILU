# SPDX-License-Identifier: LGPL-2.1-only
"""Spectral bounds, density estimates and eigenvalue counts."""

import warnings

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.integrate import trapezoid
from scipy.sparse.linalg import LinearOperator, aslinearoperator, splu

from schurilu import eigen
from schurilu.eigen._evsl._dos import _kpm_width, kpm_moments
from schurilu.eigen._evsl._filter import damping_factors
from schurilu.eigen._evsl._mass import factor_probe
from schurilu.eigen._evsl._operators import OperatorPencil, PolyFunction
from schurilu.eigen._evsl._ops import _factor_spd


def grid(nx, ny=1, end=2.):
    """Kronecker sum of path Laplacians. ``end=1`` gives a singular matrix."""
    def path(n):
        d = np.full(n, 2.)
        d[[0, -1]] = end
        return sp.diags([-np.ones(n - 1), d, -np.ones(n - 1)], [-1, 0, 1])
    return (sp.kronsum(path(nx), path(ny)) if ny > 1 else path(nx)).tocsr()


def fem(nx, ny):
    """Bilinear elements on a rectangle, ``(K, M)``."""
    def pair(n):
        off = np.ones(n - 1)
        return (sp.diags([-off, np.full(n, 2.), -off], [-1, 0, 1]),
                sp.diags([off/6, np.full(n, 2/3), off/6], [-1, 0, 1]))
    (Kx, Mx), (Ky, My) = pair(nx), pair(ny)
    return (sp.kron(My, Kx) + sp.kron(Ky, Mx)).tocsr(), sp.kron(My, Mx).tocsr()


def pencil(n=60, cond=10., complex_=True, seed=3):
    """Dense pencil with a mass matrix of the given condition number."""
    rng = np.random.default_rng(seed)

    def matrix(d):
        Z = rng.standard_normal((n, n)) + (1j*rng.standard_normal((n, n)) if complex_ else 0)
        Q = la.qr(Z)[0]
        X = (Q*d) @ Q.conj().T
        return (X + X.conj().T)/2

    A, M = matrix(rng.normal(size=n)), matrix(np.logspace(-np.log10(cond), 0, n))
    return A, M, la.eigh(A, M, eigvals_only=True)


# -- bounds ------------------------------------------------------------------------------
def test_bounds_enclose_the_spectrum():
    A = grid(23, 21)
    w = np.linalg.eigvalsh(A.toarray())
    lo, hi = eigen.spectrum_bounds(A)
    assert w[0] - 1e-6 <= lo <= w[0]*(1 + 1e-12) and w[-1]*(1 - 1e-12) <= hi <= w[-1] + 1e-6
    K, M = fem(20, 19)
    w = la.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    for bsolve in ("lu", "poly"):
        np.testing.assert_allclose(eigen.spectrum_bounds(K, M, bsolve=bsolve), w[[0, -1]],
                                   rtol=1e-6)


def test_zero_end_takes_few_products():
    A = grid(40, 40, end=1.)
    calls = []

    def product(x):
        calls.append(1)
        return A @ x

    lo, hi = eigen.spectrum_bounds(product, n=1600)
    assert -1e-10 < lo < 1e-12 and hi == pytest.approx(8*np.cos(np.pi/80)**2)
    assert len(calls) < 1000


@pytest.mark.parametrize("n", [1, 20, 70])
@pytest.mark.parametrize("scale", [1e-200, 1., 1e200])
def test_one_point_spectrum(n, scale):
    A = 2*scale*sp.eye(n)
    np.testing.assert_allclose(eigen.spectrum_bounds(A), 2*scale)
    for method in ("lanczos", "kpm"):
        assert eigen.eigenvalue_count(A, None, scale, 3*scale, method=method) == n
        assert eigen.eigenvalue_count(A, None, 3*scale, 4*scale, method=method) == 0


@pytest.mark.parametrize("scale", [1e-300, 1e-160, 1e160, 1e300])
def test_extreme_mass_units(scale):
    A, M = np.diag(np.linspace(-1., 1., 80)), np.diag(np.linspace(1., 2., 80))
    np.testing.assert_allclose(eigen.spectrum_bounds(A*scale, M*scale), [-1., .5], rtol=1e-6)
    if scale in (1e-300, 1e300):
        with pytest.raises(ValueError, match="same factor"):
            eigen.spectrum_bounds(A, M*scale)
    else:
        np.testing.assert_allclose(np.array(eigen.spectrum_bounds(A, M*scale))*scale, [-1., .5],
                                   rtol=1e-6)


@pytest.mark.parametrize("offset", [1e3, 1e6, -1e8])
def test_bounds_with_a_common_offset(offset):
    for seed in range(20):
        w = offset + np.random.default_rng(seed).random(400)
        lo, hi = eigen.spectrum_bounds(sp.diags(w).tocsr(), seed=seed)
        slack = 1e-7 + 4e-16*abs(offset)
        assert w.min() - 100*slack <= lo <= w.min() + slack
        assert w.max() - slack <= hi <= w.max() + 100*slack


@pytest.mark.parametrize("hermitian", [False, True])
def test_narrow_spectrum_far_from_zero(hermitian):
    A = sp.diags(1e12 + np.linspace(0., 1., 1001)).tocsr()
    lo, hi = eigen.spectrum_bounds(A, hermitian=hermitian)
    assert lo <= 1e12 + 1e-3 and hi >= 1e12 + 1 - 1e-3 and hi - lo < 1.01
    bounds = (1e12 - .01, 1e12 + 1.01)
    for method in ("kpm", "lanczos"):
        dos = eigen.spectral_density(A, method=method, bounds=bounds, hermitian=hermitian)
        assert abs(dos.count(1e12 - .01, 1e12 + .1) - 101) < 30
        assert dos.count(*bounds) == pytest.approx(1001, rel=1e-2)


@pytest.mark.parametrize("n", [30, 120])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("cond", [1e3, 1e8, 1e12])
def test_matrix_proportional_to_an_ill_conditioned_mass(n, complex_, cond):
    M = pencil(n, cond, complex_)[1]
    slack = 1e-14*cond
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo, hi = eigen.spectrum_bounds(3*M, M, hermitian=complex_)
        assert 3 - 10*slack <= lo <= 3 + slack and 3 - slack <= hi <= 3 + 10*slack
        for method in ("kpm", "lanczos"):
            assert eigen.eigenvalue_count(3*M, M, 2., 4., method=method,
                                          hermitian=complex_) == pytest.approx(n)


@pytest.mark.parametrize("hermitian", [False, True])
def test_inexact_mass_solves(hermitian):
    n = 100
    M = sp.diags([1/6, 4/6, 1/6], [-1, 0, 1], shape=(n, n)).tocsr()
    K = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n)).tocsr()
    A = K + 100*M
    w = la.eigh(A.toarray(), M.toarray(), eigvals_only=True)
    exact = splu(M.tocsc().astype(complex if hermitian else float))

    def solve(steps):
        def conjugate_gradients(x):
            y, r, p = 0*x, x, x
            for _ in range(steps):
                q = M @ p
                a = np.vdot(r, r) / np.vdot(p, q)
                y, last, r = y + a*p, r, r - a*q
                p = r + np.vdot(r, r) / np.vdot(last, last) * p
            return y
        return dict(hermitian=hermitian, bsolve=conjugate_gradients)

    for steps, error in ((4, 1e-2), (8, 1e-4)):
        lo, hi = eigen.spectrum_bounds(A, M, **solve(steps))
        assert w[0] - 1000*error < lo <= w[0] and w[-1] <= hi < w[-1] + 1000*error
    for bounds in (None, (99., 113.)):
        # Errors of about 1 hide the spectrum of width 12.
        d = eigen.spectral_density(A, M, method="lanczos", nvec=5, bounds=bounds, **solve(3))
        assert d.count(0., 200.) == n and d.count(0., 50.) == 0
        with pytest.raises(ValueError, match="hide"):
            d.count(101., 104.)
        with pytest.raises(ValueError, match="hide"):
            eigen.slice_spectrum(d, 101., 112., 4)
        count = eigen.eigenvalue_count(A, M, 101., 104., bounds=bounds, **solve(8))
        assert abs(count - np.count_nonzero((w >= 101) & (w <= 104))) < 6
    with pytest.warns(RuntimeWarning, match="errors of the solves with M"):
        eigen.eigenvalue_count(A, M, 101., 104., method="lanczos", nvec=2, hermitian=hermitian,
                               bsolve=lambda x: 1.003*exact.solve(x))
    with pytest.raises(ValueError, match="bsolve does not apply"):
        eigen.spectrum_bounds(A, M, bsolve=lambda x: 3*x, hermitian=hermitian)


@pytest.mark.parametrize("hermitian", [False, True])
def test_error_of_a_mass_solve_in_light_directions(hermitian):
    # The eigenvalues of (M + eps I)^-1 M are off by eps / mu, most for small mu.
    raised = 0
    for cond, eps in ((1e4, 1e-5), (1e4, 2e-5), (1e4, 1e-4), (1e6, 1e-8), (1e6, 3e-7), (1e6, 1e-4)):
        A, M, w = pencil(120, cond, hermitian, seed=int(cond) % 7)
        factor = la.cho_factor(M + eps*np.eye(120))
        opts = dict(bsolve=lambda x: la.cho_solve(factor, x), hermitian=hermitian)
        try:
            lo, hi = eigen.spectrum_bounds(A, M, **opts)
        except ValueError as error:
            assert "does not apply M" in str(error) and eps*cond > .9
            raised += 1
        else:
            assert lo <= w[0] and w[-1] <= hi and eps*cond < 1.1
    assert raised


def test_error_of_a_mass_solve_moves_the_bounds_far_enough():
    rng = np.random.default_rng(4)
    w, m = rng.uniform(1., 2., 200), rng.uniform(.5, 1., 200)
    for factor in (.7, 1.4):
        lo, hi = eigen.spectrum_bounds(sp.diags(m*w), sp.diags(m), bsolve=lambda x: x/(factor*m))
        assert lo <= w.min()*(1 + 1e-12) and w.max()*(1 - 1e-12) <= hi < 7.


def test_lumped_mass_is_not_the_inverse():
    K, M = fem(30, 1)
    lumped = np.asarray(M.sum(axis=1)).ravel()
    for f in (eigen.spectrum_bounds, eigen.spectral_density):
        with pytest.raises(ValueError, match="does not apply M"):
            f(K, M, bsolve=lambda x: x/lumped)
    w = la.eigh(K.toarray(), np.diag(lumped), eigvals_only=True)
    np.testing.assert_allclose(eigen.spectrum_bounds(K, sp.diags(lumped)), w[[0, -1]], rtol=1e-6)


@pytest.mark.parametrize("tol", [1e-8, 1e-4])
@pytest.mark.parametrize("light", [1e-8, 1e-12])
def test_bounds_see_a_single_light_mass(light, tol):
    n = 600
    for seed in range(20):
        rng = np.random.default_rng([31, seed])
        some = rng.permutation(n)[:1 if seed % 2 else 10]
        m, w = rng.uniform(.5, 1., n), rng.random(n)
        m[some], w[some] = light, 1. + 10.**rng.uniform(-4, -2, len(some))
        assert eigen.spectrum_bounds(sp.diags(m*w), sp.diags(m), seed=seed, tol=tol)[1] >= w.max()


@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("offset", [0., 1e6])
def test_bounds_include_the_error_of_a_mass_polynomial(offset, hermitian):
    m, w = np.linspace(1., 10., 200), offset + np.linspace(0., 10., 200)
    lo, hi = eigen.spectrum_bounds(sp.diags(m*w), sp.diags(m), bsolve="poly", hermitian=hermitian)
    assert w[0] - 2e-6*offset - 1e-3 < lo <= w[0] and w[-1] <= hi < w[-1] + 2e-6*offset + 1e-3


def test_given_bounds_of_one_point():
    I = sp.identity(80, format="csr")
    for M in (None, I):
        assert eigen.eigenvalue_count(3*I, M, 2., 4., bounds=(3., 3.)) == 80
        assert eigen.eigenvalue_count(3*I, M, 3.5, 4., bounds=(3., 3.)) == 0
        assert eigen.eigenvalue_count(3*I, M, 2., 4., sigma=1e-20) == 80
        with pytest.raises(ValueError, match="do not enclose"):
            eigen.eigenvalue_count(3*I, M, 2., 4., bounds=(2., 2.))
    with pytest.raises(ValueError, match="do not enclose"):
        eigen.eigenvalue_count(sp.diags(np.linspace(2., 4., 80)), None, 2., 4., bounds=(3., 3.))


@pytest.mark.parametrize("scale", [1e-320, 1e-307, 1e200, 1e308])
def test_bounds_in_extreme_units(scale):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo, hi = eigen.spectrum_bounds(sp.diags(scale*np.linspace(-1., 1., 200)).tocsr())
    np.testing.assert_allclose([lo/scale, hi/scale], [-1., 1.], rtol=1e-2)
    assert lo <= -scale and hi >= scale*(1 - 1e-12)


def test_unconverged_bounds_warn():
    A = sp.diags(np.linspace(0, 2, 400))
    with pytest.warns(RuntimeWarning, match="not converged"):
        eigen.spectrum_bounds(A, lanm=2)
    with pytest.warns(RuntimeWarning, match="not converged"):
        eigen.spectrum_bounds(A + 1e6*sp.identity(400), lanm=2, maxit=1)


# -- density and counts ------------------------------------------------------------------
@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_counts_close_to_exact(method):
    A = grid(40, 40)
    w = np.linalg.eigvalsh(A.toarray())
    d = eigen.spectral_density(A, method=method)
    assert d.x.size == d.y.size == 200
    assert trapezoid(d.y, d.x) == pytest.approx(1., abs=.02)
    for a, b in [(1., 3.), (4., 6.), (.5, 2.)]:
        exact = np.count_nonzero((w >= a) & (w <= b))
        assert abs(d.count(a, b) - exact) <= .06*exact + 3
    assert eigen.eigenvalue_count(A, None, 1., 3., method=method) == d.count(1., 3.)


def test_count_with_a_few_large_eigenvalues():
    w = np.r_[np.linspace(0., 1., 1000), 20., 30., 40.]
    assert eigen.eigenvalue_count(sp.diags(w), None, .2005, .5005) == pytest.approx(300, abs=20)


def test_density_of_known_eigenvalues():
    A = grid(40, 40)
    w = np.linalg.eigvalsh(A.toarray())
    d = eigen.spectral_density(A)
    exact = eigen.exact_density(w, (d.lmin, d.lmax))
    np.testing.assert_array_equal(exact.x, d.x)
    assert np.max(np.abs(d.y - exact.y)) < .05*exact.y.max()
    assert exact.info["sigma"] == d.info["sigma"]
    assert eigen.exact_density([1., 2.], (1., 2.)).count(0., 3.) == pytest.approx(2.)


@pytest.mark.parametrize("offset", [0., 1e9])
@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_eigenvalues_at_the_ends_keep_their_weight(method, offset):
    w = offset + np.repeat([0., 1.], [200, 400])
    d = eigen.spectral_density(sp.diags(w).tocsr(), method=method)
    for curve in (d, eigen.exact_density(w, (offset, offset + 1.))):
        lo, hi = curve.lmin, curve.lmax
        assert curve.count(lo, hi) == pytest.approx(600)
        assert curve.count(lo - 9., hi + 9.) == pytest.approx(600)
        np.testing.assert_allclose(curve.cumulative(np.array([lo - 9., hi, hi + 9.])),
                                   [0., 600., 600.], atol=1e-9)
        assert abs(curve.count(lo, offset + .5) - 200) < 20
        x = np.linspace(lo, hi, 20001)
        assert trapezoid(curve.density(x), x) == pytest.approx(1., abs=.01)
    for a, b in ((offset - 1., offset + .01), (offset + .3, offset + 2.)):
        assert np.mean(d._probes(a, b)) == pytest.approx(d.count(a, b), abs=1e-6)


@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_repeated_eigenvalues_exactly_at_the_ends(method):
    # The default bounds lie a little outside.
    for seed in range(3):
        rng = np.random.default_rng([274, seed])
        w = rng.permutation(np.r_[np.zeros(300), rng.random(500), np.ones(200)])
        for sign in (1., -1.):
            d = eigen.spectral_density(sp.diags(sign*w), method=method, seed=seed, sigma=None
                                       if method == "kpm" else 1e-3)
            lo, hi = d.info["bounds"]
            assert lo <= min(sign*w) and max(sign*w) <= hi
            for cut in (.2, .9):
                for exact, a, b in ((np.sum(w <= cut), 0., cut), (np.sum(w >= cut), cut, 1.)):
                    count = d.count(*sorted((sign*a, sign*b)))
                    assert abs(count - exact) < 5*d.count_stderr(*sorted((sign*a, sign*b))) + 5
    s = eigen.slice_spectrum(eigen.spectral_density(sp.diags(w), method="kpm"), 0., 1., 5)
    assert s[1] < 1e-3 and np.all(np.abs(np.histogram(w, s)[0][1:4] - 200) < [140, 40, 40])


def test_zero_eigenvalues_of_a_graph_laplacian():
    n = 1200
    for seed in range(3):
        rng = np.random.default_rng([27, seed])
        i, j = rng.integers(0, n, (2, 600))
        W = sp.coo_matrix((np.ones(600), (i, j)), shape=(n, n)).tocsr()
        W = ((W + W.T) > 0).astype(float).tolil()
        W.setdiag(0.)
        A = (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()
        exact = np.sum(la.eigvalsh(A.toarray()) < .25)
        assert exact > 500 and abs(eigen.eigenvalue_count(A, None, 0., .25, seed=seed) - exact) < 20


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_wrong_square_root_of_the_inverse_mass(method, complex_):
    A, M, w = pencil(100, 100., complex_)
    L = np.linalg.cholesky(M)

    def density(W):
        return eigen.spectral_density(A, M, method=method, bsqrt=W, hermitian=complex_)

    good = density(lambda g: la.solve_triangular(L, g, lower=True, trans="C"))
    assert abs(good.count(w[0] - 1., w[49]) - 50) < 5*good.count_stderr(w[0] - 1., w[49]) + 3
    for W in (lambda g: la.solve_triangular(L, g, lower=True), lambda g: g, lambda g: L @ g):
        with pytest.raises(ValueError, match="bsqrt"):
            density(W)


@pytest.mark.parametrize("deg", [5, 40])
def test_damping_factors(deg):
    # Jackson's factors are the autocorrelation of a sine window.
    window = np.sin(np.pi*np.arange(1, deg + 1)/(deg + 1))
    g = np.r_[np.correlate(window, window, "full")[deg-1:], 0.]
    np.testing.assert_allclose(damping_factors(deg, 1), g/g[0], atol=1e-14)
    np.testing.assert_allclose(damping_factors(deg, 2), np.sinc(np.arange(deg + 1)/(deg + 1)))
    np.testing.assert_array_equal(damping_factors(deg, 0), 1.)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("bsolve", ["lu", "poly", "callback"])
@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_generalized_counts(method, bsolve, complex_):
    A, M, w = pencil(complex_=complex_)
    solve = la.cho_factor(M)
    operands = (A, M) if bsolve == "lu" else (aslinearoperator(A), aslinearoperator(M))
    d = eigen.spectral_density(
        *operands, method=method, hermitian=complex_, nvec=30, msteps=60, deg=150, sigma=.05,
        bsolve=bsolve if bsolve != "callback" else lambda x: la.cho_solve(solve, x))
    np.testing.assert_allclose([d.lmin, d.lmax], w[[0, -1]], rtol=1e-4)
    cut = .5*(w[29] + w[30])
    assert abs(d.count(d.lmin - 1., cut) - 30) < 5*d.count_stderr(d.lmin - 1., cut) + 2


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("operator", [False, True])
def test_ill_conditioned_mass(complex_, operator):
    A, M, w = pencil(cond=1e8, complex_=complex_)
    options = dict(hermitian=complex_, msteps=60, nvec=100, sigma=1.)
    if operator:
        C = np.linalg.cholesky(M)
        options.update(bsolve=lambda x: la.cho_solve((C, True), x),
                       bsqrt=lambda x: la.solve_triangular(C, x, lower=True, trans="C"))
        A, M = aslinearoperator(A), aslinearoperator(M)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = eigen.spectral_density(A, M, **options)
    exact = eigen.exact_density(w, (w[0], w[-1]), sigma=1.)
    for a, b in ((w[0], w[30]), (-1., 1.)):
        assert abs(d.count(a, b) - exact.count(a, b)) < 5*d.count_stderr(a, b)


@pytest.mark.parametrize("complex_", [False, True])
def test_kpm_error_does_not_grow_with_the_mass_condition(complex_):
    X, M, _ = pencil(n=200, cond=1e8, complex_=complex_)
    C, Q = np.linalg.cholesky(M), la.eigh(X)[1]
    A = ((C @ Q)*np.linspace(0., 1., 200)) @ (C @ Q).conj().T
    d = eigen.spectral_density((A + A.conj().T)/2, M, method="kpm", hermitian=complex_)
    assert d.count_stderr(.2, .6) < 2
    assert abs(d.count(.2, .6) - 80) < 6


@pytest.mark.parametrize("complex_", [False, True])
def test_probe_factor(complex_):
    for cond in (1e2, 1e8, 1e12):
        M = sp.csr_matrix(pencil(cond=cond, complex_=complex_)[1])
        W = factor_probe(M, _factor_spd(M))
        X = np.column_stack([W(e) for e in np.eye(60, dtype=M.dtype)])
        np.testing.assert_allclose(X.conj().T @ (M @ X), np.eye(60), atol=1e-15*cond + 1e-12)


# -- probes ------------------------------------------------------------------------------
@pytest.mark.parametrize("deg", [0, 1, 27])
def test_kpm_moments_against_eigendecomposition(deg):
    n, nvec = 11, 33
    d = np.linspace(1., 2., n)
    M = sp.diags(d, format="csr")
    A = sp.diags([-.25, 1., -.25], [-1, 0, 1], shape=(n, n), format="csr")
    P = OperatorPencil(A, M, bsqrt=lambda x: x/np.sqrt(d))
    moments = kpm_moments(P, 0., 2., deg, nvec, np.random.default_rng(454))
    # C = M^-1/2 A M^-1/2 = Q Lambda Q.T
    w, Q = la.eigh(A.toarray()/np.sqrt(np.outer(d, d)))
    G = np.random.default_rng(454).standard_normal((nvec, n))
    T = np.cos(np.outer(np.arccos(w - 1.), np.arange(deg + 1)))
    np.testing.assert_allclose(moments, (G @ Q)**2 @ T, atol=2e-12)
    assert P.matvecs == P.solves == nvec*deg


@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_sampling_error(method):
    # On [-1, 1], integrating the undamped degree-one KPM expansion from
    # -1 to 0 gives a weight 1/2 - (2/pi) x on each eigenvalue x.
    diag = np.linspace(-.8, .8, 6)
    samples = np.random.default_rng(123).standard_normal((7, 6))**2
    if method == "kpm":
        counts = 6*(samples @ (.5 - 2/np.pi*diag))/samples.sum(axis=1)
    else:
        counts = 6*samples[:, :3].sum(axis=1)/samples.sum(axis=1)
    d = eigen.spectral_density(np.diag(diag), bounds=(-1, 1), method=method, deg=1,
                               damping=0, sigma=1e-4, nvec=7, seed=123)
    assert d.count(-1, 0) == pytest.approx(counts.mean())
    assert d.count_stderr(-1, 0) == pytest.approx(counts.std(ddof=1)/np.sqrt(7))
    assert d.count_stderr(2, 3) == 0
    assert np.isnan(eigen.spectral_density(np.diag(diag), method=method, nvec=1).count_stderr(-1, 0))


def test_block_products():
    n, deg = 21, 9
    diagonal = np.linspace(-.8, .8, n)
    calls = []
    block = np.empty((n, 16))

    def matvec(x):
        assert x.shape == (n,)
        calls.append(1)
        return diagonal*x

    def matmat(x):
        calls.append(x.shape[1])
        np.multiply(x, diagonal[:, None], out=block[:, :x.shape[1]])
        x.fill(np.nan)
        return block[:, :x.shape[1]]

    op = LinearOperator((n, n), matvec=matvec, matmat=matmat, dtype=float)
    options = dict(method="kpm", seed=12, nvec=17, deg=deg, bounds=(-1., 1.))
    fast = eigen.spectral_density(op, **options)
    assert calls[-2*deg:] == [16]*deg + [1]*deg
    calls.clear()
    slow = eigen.spectral_density(matvec, n=n, **options)
    assert set(calls) == {1}
    np.testing.assert_allclose(fast.y, slow.y, atol=1e-13)
    assert fast.info["matvecs"] == slow.info["matvecs"] == 17*deg
    assert _kpm_width(2**17, 7) == _kpm_width(31, 2**17 - 1) == 4
    assert _kpm_width(2**20, 2) == 1


def test_density_finds_its_bounds_with_few_products():
    calls = []
    for d in (np.linspace(0, 1, 1000)**2, np.logspace(-12, 0, 2000)):
        op = LinearOperator((len(d), len(d)), matvec=lambda x: calls.append(1) or d*x, dtype=float)
        eigen.spectral_density(op, method="kpm", nvec=1, deg=10)
    assert len(calls) < 2500


@pytest.mark.parametrize("method", ["kpm", "lanczos"])
def test_default_bounds_with_an_uneven_mass(method):
    r = np.random.default_rng(1)
    w, m = np.sort(r.random(300)), 10.**r.uniform(-7, 0, 300)
    for seed in range(4):
        d = eigen.spectral_density(sp.diags(w*m), sp.diags(m), method=method, seed=seed, nvec=10)
        assert abs(d.lmin - w[0]) < 1e-3 and abs(d.lmax - w[-1]) < 1e-3
        assert abs(d.count(.3, .6) - np.count_nonzero((w >= .3) & (w <= .6))) < 25


# -- slices ------------------------------------------------------------------------------
def test_interval_grid_and_slices():
    A = grid(40, 40)
    w = np.linalg.eigvalsh(A.toarray())
    d = eigen.spectral_density(aslinearoperator(A), interval=(1., 3.), npts=51)
    x, y = d
    assert x is d.x and y is d.y and x[0] == 1. and x[-1] == 3. and x.size == 51
    s = eigen.slice_spectrum(d, 1., 3., 4)
    assert s[0] == 1. and s[-1] == 3. and np.all(np.diff(s) > 0)
    counts = np.histogram(w, s)[0]
    assert max(counts) - min(counts) <= .25*np.mean(counts)


@pytest.mark.parametrize("nslices", [2, 8, 60])
def test_slices_of_a_clustered_spectrum(nslices):
    d = eigen.spectral_density(sp.diags(np.linspace(0, 1, 1000)**4), method="kpm", deg=1000)
    s = eigen.slice_spectrum(d, 0., 1., nslices)
    assert s[0] == 0. and s[-1] == 1. and np.all(np.diff(s) > 0)
    counts = [d.count(a, b) for a, b in zip(s, s[1:])]
    np.testing.assert_allclose(counts, np.mean(counts), rtol=.05)


@pytest.mark.parametrize("method", ["lanczos", "exact"])
def test_counts_outside_the_given_bounds(method):
    w = np.linspace(0, 1, 1000)
    if method == "exact":
        d = eigen.exact_density(w, (.2, .8), sigma=.005)
    else:
        d = eigen.spectral_density(sp.diags(w), bounds=(.2, .8), method=method, sigma=.005)
    assert abs(d.count(.85, .95) - 100) < 10
    assert d.count(.85, .95) == pytest.approx(d.cumulative(.95) - d.cumulative(.85))


# -- input checks ------------------------------------------------------------------------
def test_polynomials_that_miss_the_tolerance():
    A, M, _ = pencil(cond=1e6, complex_=False)
    A, M = aslinearoperator(A), aslinearoperator(M)
    for hermitian in (False, True):
        with pytest.raises(ValueError, match="mass polynomial error"):
            eigen.spectrum_bounds(A, M, bsolve="poly", hermitian=hermitian)
    solve = la.cho_factor(pencil(cond=1e8)[1])
    A, M = (aslinearoperator(X) for X in pencil(cond=1e8)[:2])
    with pytest.warns(RuntimeWarning, match="density of states is approximate"):
        eigen.spectral_density(A, M, hermitian=True, nvec=2, bsolve=lambda x: la.cho_solve(solve, x))


def test_polynomial_for_an_ill_conditioned_mass():
    rng = np.random.default_rng(32)
    m, x = rng.permutation(np.geomspace(1e-6, 1., 200)), rng.standard_normal(200)
    solve = PolyFunction(sp.diags(m), -1., tol=1e-6, max_deg=20000, rng=rng)
    assert solve.err <= 1e-6 and np.max(np.abs(m*solve(x)/x - 1.)) < 1e-5
    M = sp.diags(rng.permutation(np.geomspace(1e-9, 1., 200)))
    for hermitian in (False, True):
        with pytest.raises(ValueError, match="smallest eigenvalue of M lies in"):
            eigen.spectrum_bounds(M, M, bsolve="poly", hermitian=hermitian)


def test_kpm_bounds_must_enclose_the_spectrum():
    A, M = sp.diags(np.linspace(0, 2, 300)), sp.diags(np.linspace(1, 2, 300))
    for mass in (None, M):
        with pytest.raises(ValueError, match="do not enclose"):
            eigen.spectral_density(A if mass is None else A @ M, mass, method="kpm", bounds=(0, 1.8))
    # A single eigenvalue slightly outside, with a mass matrix of condition 1e8.
    M = sp.diags(np.logspace(-8, 0, 300))
    A = M @ sp.diags(np.r_[np.linspace(0, 1, 299), 1.001])
    with pytest.raises(ValueError, match="do not enclose"):
        eigen.spectral_density(A, M, method="kpm", bounds=(0, 1))
    eigen.spectral_density(A, M, method="kpm", bounds=(0, 1.001))


@pytest.mark.parametrize("hermitian", [False, True])
def test_callback_for_an_indefinite_mass(hermitian):
    m = np.ones(200)
    m[7] = -.1
    for M in (sp.diags(m).tocsr(), aslinearoperator(sp.diags(m).tocsr())):
        with pytest.raises(ValueError, match="positive definite"):
            eigen.eigenvalue_count(sp.identity(200), M, 0., 2., bounds=(-20., 20.),
                                   bsolve=lambda x: (x.T/m).T, hermitian=hermitian)


@pytest.mark.parametrize("hermitian", [False, True])
def test_callback_for_a_mass_with_few_small_entries(hermitian):
    # Rounding errors of the largest mass exceed the smallest one.
    for seed in range(8):
        rng = np.random.default_rng(seed)
        m = np.full(200, 1e15)
        m[rng.choice(200, 5, replace=False)] = 1.
        w = rng.random(200)
        ends = eigen.spectrum_bounds(sp.diags(w*m), sp.diags(m), bsolve=lambda x: (x.T/m).T,
                                     hermitian=hermitian)
        assert ends[0] <= w.min() and ends[1] >= w.max()


@pytest.mark.parametrize("hermitian", [False, True])
def test_callback_for_masses_of_both_signs_and_very_different_sizes(hermitian):
    for size, unit in ((1e6, 1.), (1e9, 1.), (1e12, 1.), (1e9, 1e-250), (1e9, 1e250)):
        for seed in range(4):
            rng = np.random.default_rng(seed)
            m, i = np.full(80, size), rng.permutation(80)[:6]
            m[i] = .01    # these hide the negative one in most random vectors
            m[i[0]] = -1.
            m *= unit
            A, M = sp.diags(rng.random(80)*m), sp.diags(m)
            options = dict(bsolve=lambda x: (x.T/m).T, hermitian=hermitian)
            with pytest.raises(ValueError, match="positive definite"):
                eigen.spectrum_bounds(A, M, **options)
            with pytest.raises(ValueError, match="positive definite"):
                eigen.eigenvalue_count(A, M, .3, .5, **options)


@pytest.mark.parametrize("hermitian", [False, True])
def test_callback_with_the_errors_of_an_ill_conditioned_factorization(hermitian):
    # Solves with M = L L^T of condition 1e10 have errors far above the unit roundoff.
    for seed in range(4):
        rng = np.random.default_rng(seed)
        Q, w = np.linalg.qr(rng.standard_normal((120, 120)))[0], rng.random(120)
        L = Q * np.sqrt(np.geomspace(1e-10, 1., 120))
        M, A = L @ L.T, (L * w) @ L.T
        M, A = .5*(M + M.T), .5*(A + A.T)
        factor = la.cho_factor(M)
        lo, hi = eigen.spectrum_bounds(A, M, bsolve=lambda x: la.cho_solve(factor, x),
                                       hermitian=hermitian)
        assert lo <= w.min() + 1e-5 and hi >= w.max() - 1e-5 and hi - lo < 1.1


@pytest.mark.parametrize("hermitian", [False, True])
def test_operators_are_checked(hermitian):
    A, M, _ = pencil(complex_=hermitian)
    name = "Hermitian" if hermitian else "symmetric"
    skew = np.triu(np.ones_like(A), 1)
    for bad in (A + skew, aslinearoperator(A + skew)):
        with pytest.raises(ValueError, match=name):
            eigen.spectrum_bounds(bad, hermitian=hermitian)
    for bad in (-M, aslinearoperator(-M)):
        with pytest.raises(ValueError, match="positive definite"):
            eigen.spectrum_bounds(A, bad, bsolve=lambda x: -la.solve(M, x), hermitian=hermitian)
    nan = LinearOperator(A.shape, matvec=lambda x: np.nan*x, dtype=A.dtype)
    with pytest.raises(ValueError, match="finite"):
        eigen.spectrum_bounds(nan, hermitian=hermitian)
    single = LinearOperator(A.shape, matvec=lambda x: x, dtype=np.complex64 if hermitian else np.float32)
    with pytest.raises(TypeError, match="float64 or complex128"):
        eigen.spectral_density(single, hermitian=hermitian)
    declared = LinearOperator(A.shape, matvec=lambda x: x, dtype=A.dtype)
    declared.is_hermitian = declared.is_symmetric = False
    with pytest.raises(ValueError, match="=False"):
        eigen.spectrum_bounds(declared, hermitian=hermitian)


def test_invalid_options():
    A = np.diag([1., 2., 4.])
    with pytest.raises(TypeError, match="hermitian=True"):
        eigen.spectrum_bounds(A + 1j*np.eye(3, k=1) - 1j*np.eye(3, k=-1))
    with pytest.raises(ValueError, match="problem size"):
        eigen.spectrum_bounds(lambda x: x)
    for operands, n in (((A,), 4), ((A, np.eye(4)), None), ((aslinearoperator(A),), 4)):
        with pytest.raises(ValueError, match="shape"):
            eigen.spectrum_bounds(*operands, n=n)
    with pytest.raises(ValueError, match="bsolve='lu'"):
        eigen.spectrum_bounds(A, aslinearoperator(A))
    for options in (dict(method="exact"), dict(interval=(5., 6.)), dict(interval=(2., 1.)),
                    dict(nvec=0), dict(npts=1), dict(damping=3), dict(sigma=0.)):
        with pytest.raises(ValueError):
            eigen.spectral_density(A, **options)
    with pytest.raises(ValueError):
        eigen.exact_density([1., np.nan], (0., 2.))
    with pytest.raises(ValueError):
        eigen.exact_density([1., 2.], (0., 2.), interval=(3., 4.))
    d = eigen.exact_density([1., 2.], (0., 2.))
    with pytest.raises(ValueError):
        eigen.slice_spectrum(d, 2., 0., 4)
    with pytest.raises(TypeError):
        eigen.slice_spectrum(d, 0., 2., 2.5)


@pytest.mark.parametrize("call", [
    lambda A: eigen.spectrum_bounds(A.matvec, n=30),
    lambda A: eigen.spectrum_bounds(A),
    lambda A: eigen.trlan(A.matvec, 30, 2).eigenvalues,
    lambda A: eigen.extreme(A, 2).eigenvalues,
    lambda A: eigen.near(A, 2, 3.2, hermitian=True,
                         solve_shift=lambda z, b: (b.T / (A.d - z)).T).eigenvalues,
], ids=["product", "bounds", "trlan", "extreme", "near"])
def test_operator_with_an_attribute_called_layout(call):
    """Only the rows of a distributed matrix count as a layout."""
    class Operator:
        shape, dtype, d = (30, 30), np.dtype(float), np.arange(1., 31.)

        def matvec(self, x):
            return (self.d * x.T).T

        __matmul__ = matvec

    A = Operator()
    want = call(A)
    A.layout = "C"
    np.testing.assert_array_equal(call(A), want)
