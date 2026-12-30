# SPDX-License-Identifier: LGPL-2.1-only
"""Spectrum bounds, spectral density and eigenvalue counts (EVSL LanDos/LanDosG/kpmdos/exDOS)."""

import warnings

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.integrate import trapezoid
from scipy.sparse.linalg import LinearOperator, aslinearoperator, splu

import schurilu.eigen as ae

from ._problems import fem_2d, laplacian, reference


def test_bounds_enclose_spectrum():
    A = laplacian(15, 14, 3)
    w = reference(A)
    lo, hi = ae.spectrum_bounds(A)
    assert lo <= w[0] and hi >= w[-1]
    assert hi - lo <= (w[-1] - w[0]) * (1 + 1e-6)
    K, M = fem_2d(20, 19)
    w = reference(K, M)
    for kw in (dict(), dict(bsolve="poly")):
        lo, hi = ae.spectrum_bounds(K, M, **kw)
        assert lo <= w[0] * (1 + 1e-6) and hi >= w[-1] * (1 - 1e-6)


@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_counts_close_to_exact(method):
    A = laplacian(20, 20, 4)
    w = reference(A)
    d = ae.spectral_density(A, method=method)
    assert d.x.size == 200 and d.y.size == 200
    assert abs(trapezoid(d.y, d.x) - 1.0) < 0.02
    for a, b in [(1.0, 3.0), (4.0, 6.0), (0.5, 2.0)]:
        exact = np.count_nonzero((w >= a) & (w <= b))
        assert abs(d.count(a, b) - exact) <= 0.06 * exact + 3
    assert ae.eigenvalue_count(A, None, 1.0, 3.0, method=method) == pytest.approx(d.count(1.0, 3.0))


@pytest.mark.parametrize("method", ["lanczos", "kpm"])
@pytest.mark.parametrize("bsolve", ["lu", "poly"])
def test_generalized_counts(method, bsolve):
    K, M = fem_2d(30, 25)
    w = reference(K, M)
    a, b = w[100], w[300]
    d = ae.spectral_density(K, M, method=method, bsolve=bsolve)
    assert abs(d.count(a, b) - 201) <= 15
    assert d.lmin <= w[0] * (1 + 1e-6)


def test_exact_density_matches_lanczos_curve():
    A = laplacian(20, 20, 4)
    w = reference(A)
    d = ae.spectral_density(A, method="lanczos", nvec=100)
    ex = ae.exact_density(w, (d.lmin, d.lmax))
    np.testing.assert_allclose(ex.x, d.x)
    assert np.max(np.abs(d.y - ex.y)) < 0.05 * ex.y.max()
    assert float(np.diff(ex.cumulative(np.array([-1e9, 1e9])))[0]) == pytest.approx(w.size)
    assert ex.info["sigma"] == pytest.approx(d.info["sigma"])
    # Gaussian width as EVSL: H / sqrt(8 ln 1.25), H = (lmax - lmin) / 29
    assert d.info["sigma"] == pytest.approx((d.lmax - d.lmin) / 29 / np.sqrt(8 * np.log(1.25)))


def test_interval_grid_slices_and_operators():
    A = laplacian(20, 20, 4)
    w = reference(A)
    d = ae.spectral_density(aslinearoperator(A), interval=(1.0, 3.0), npts=51)
    assert d.x[0] == 1.0 and d.x[-1] == 3.0 and d.x.size == 51
    x, y = d
    assert x is d.x and y is d.y
    s = ae.slice_spectrum(d, 1.0, 3.0, 4)
    assert s[0] == 1.0 and s[-1] == 3.0 and np.all(np.diff(s) > 0)
    counts = [np.count_nonzero((w >= s[i]) & (w < s[i + 1])) for i in range(4)]
    assert max(counts) - min(counts) <= 0.25 * np.mean(counts) + 4
    with pytest.raises(ValueError, match="does not meet"):
        ae.spectral_density(A, interval=(100.0, 200.0))
    with pytest.raises(ValueError, match="method"):
        ae.spectral_density(A, method="exact")


@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_probe_sampling_error(method):
    # On [-1, 1], integrating the undamped degree-one KPM expansion from
    # -1 to 0 gives a weight 1/2 - (2/pi) x on each spectral atom x.
    diag = np.linspace(-0.8, 0.8, 6)
    rng = np.random.default_rng(123)
    samples = rng.standard_normal((7, 6)) ** 2
    if method == "kpm":
        counts = 6 * (samples @ (0.5 - 2 / np.pi * diag)) / samples.sum(axis=1)
    else:
        # Use a very narrow Gaussian and exact quadrature.
        counts = 6 * samples[:, :3].sum(axis=1) / samples.sum(axis=1)
    d = ae.spectral_density(np.diag(diag), bounds=(-1, 1), method=method, deg=1,
                            damping=0, sigma=1e-4, nvec=7, seed=123)
    assert d.info["seed"] == 123
    assert d.info["nvec"] == 7
    assert d.count(-1, 0) == pytest.approx(counts.mean())
    assert d.count_stderr(-1, 0) == pytest.approx(counts.std(ddof=1) / np.sqrt(7))
    assert d.count_stderr(2, 3) == 0


def test_sampling_error_requires_independent_probes():
    A = np.diag([-1.0, 1.0])
    assert np.isnan(ae.spectral_density(A, nvec=1).count_stderr(-1, 1))
    assert ae.spectral_density(np.eye(4)).count_stderr(0, 2) == 0
    with pytest.raises(ValueError, match="nvec"):
        ae.spectral_density(A, nvec=0)


def neumann(n):
    d = np.full(n, 2.)
    d[[0, -1]] = 1.
    return sp.diags([-np.ones(n - 1), d, -np.ones(n - 1)], [-1, 0, 1])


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


def test_zero_end_takes_few_products():
    A = sp.kronsum(neumann(40), neumann(40)).tocsr()
    calls = []

    def product(x):
        calls.append(1)
        return A @ x

    lo, hi = ae.spectrum_bounds(product, n=1600)
    assert -1e-10 < lo < 1e-12 and hi == pytest.approx(8*np.cos(np.pi/80)**2)
    assert len(calls) < 1000


@pytest.mark.parametrize("offset", [1e3, 1e6, -1e8])
def test_bounds_with_a_common_offset(offset):
    for seed in range(20):
        w = offset + np.random.default_rng(seed).random(400)
        lo, hi = ae.spectrum_bounds(sp.diags(w).tocsr(), seed=seed)
        slack = 1e-7 + 4e-16*abs(offset)
        assert w.min() - 100*slack <= lo <= w.min() + slack
        assert w.max() - slack <= hi <= w.max() + 100*slack


@pytest.mark.parametrize("hermitian", [False, True])
def test_narrow_spectrum_far_from_zero(hermitian):
    A = sp.diags(1e12 + np.linspace(0., 1., 1001)).tocsr()
    lo, hi = ae.spectrum_bounds(A, hermitian=hermitian)
    assert lo <= 1e12 + 1e-3 and hi >= 1e12 + 1 - 1e-3 and hi - lo < 1.01
    bounds = (1e12 - .01, 1e12 + 1.01)
    for method in ("kpm", "lanczos"):
        dos = ae.spectral_density(A, method=method, bounds=bounds, hermitian=hermitian)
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
        lo, hi = ae.spectrum_bounds(3*M, M, hermitian=complex_)
        assert 3 - 10*slack <= lo <= 3 + slack and 3 - slack <= hi <= 3 + 10*slack
        for method in ("kpm", "lanczos"):
            assert ae.eigenvalue_count(3*M, M, 2., 4., method=method,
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
        lo, hi = ae.spectrum_bounds(A, M, **solve(steps))
        assert w[0] - 1000*error < lo <= w[0] and w[-1] <= hi < w[-1] + 1000*error
    for bounds in (None, (99., 113.)):
        # Errors of about 1 hide the spectrum of width 12.
        d = ae.spectral_density(A, M, method="lanczos", nvec=5, bounds=bounds, **solve(3))
        assert d.count(0., 200.) == n and d.count(0., 50.) == 0
        with pytest.raises(ValueError, match="hide"):
            d.count(101., 104.)
        count = ae.eigenvalue_count(A, M, 101., 104., bounds=bounds, **solve(8))
        assert abs(count - np.count_nonzero((w >= 101) & (w <= 104))) < 6
    with pytest.warns(RuntimeWarning, match="error of bsolve"):
        ae.eigenvalue_count(A, M, 101., 104., method="lanczos", nvec=2, hermitian=hermitian,
                               bsolve=lambda x: 1.003*exact.solve(x))
    with pytest.raises(ValueError, match="bsolve does not apply"):
        ae.spectrum_bounds(A, M, bsolve=lambda x: 3*x, hermitian=hermitian)


@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("offset", [0., 1e6])
def test_bounds_include_the_error_of_a_mass_polynomial(offset, hermitian):
    m, w = np.linspace(1., 10., 200), offset + np.linspace(0., 10., 200)
    lo, hi = ae.spectrum_bounds(sp.diags(m*w), sp.diags(m), bsolve="poly", hermitian=hermitian)
    assert w[0] - 2e-6*offset - 1e-3 < lo <= w[0] and w[-1] <= hi < w[-1] + 2e-6*offset + 1e-3


def test_given_bounds_of_one_point():
    I = sp.identity(80, format="csr")
    for M in (None, I):
        assert ae.eigenvalue_count(3*I, M, 2., 4., bounds=(3., 3.)) == 80
        assert ae.eigenvalue_count(3*I, M, 3.5, 4., bounds=(3., 3.)) == 0
        assert ae.eigenvalue_count(3*I, M, 2., 4., sigma=1e-20) == 80
        with pytest.raises(ValueError, match="do not enclose"):
            ae.eigenvalue_count(3*I, M, 2., 4., bounds=(2., 2.))
    with pytest.raises(ValueError, match="do not enclose"):
        ae.eigenvalue_count(sp.diags(np.linspace(2., 4., 80)), None, 2., 4., bounds=(3., 3.))


@pytest.mark.parametrize("scale", [1e-320, 1e-307, 1e200, 1e308])
def test_bounds_in_extreme_units(scale):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo, hi = ae.spectrum_bounds(sp.diags(scale*np.linspace(-1., 1., 200)).tocsr())
    np.testing.assert_allclose([lo/scale, hi/scale], [-1., 1.], rtol=1e-2)
    assert lo <= -scale and hi >= scale*(1 - 1e-12)


@pytest.mark.parametrize("complex_", [False, True])
def test_kpm_error_does_not_grow_with_the_mass_condition(complex_):
    X, M, _ = pencil(n=200, cond=1e8, complex_=complex_)
    C, Q = la.cholesky(M, lower=True), la.eigh(X)[1]
    A = ((C @ Q)*np.linspace(0., 1., 200)) @ (C @ Q).conj().T
    d = ae.spectral_density((A + A.conj().T)/2, M, method="kpm", hermitian=complex_)
    assert d.count_stderr(.2, .6) < 2
    assert abs(d.count(.2, .6) - 80) < 6


@pytest.mark.parametrize("offset", [0., 1e9])
@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_eigenvalues_at_the_ends_keep_their_weight(method, offset):
    w = offset + np.repeat([0., 1.], [200, 400])
    d = ae.spectral_density(sp.diags(w).tocsr(), method=method)
    for curve in (d, ae.exact_density(w, (offset, offset + 1.))):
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


def test_unconverged_bounds_warn():
    A = sp.diags(np.linspace(0, 2, 400))
    with pytest.warns(RuntimeWarning, match="not converged"):
        ae.spectrum_bounds(A, lanm=2)
    with pytest.warns(RuntimeWarning, match="not converged"):
        ae.spectrum_bounds(A + 1e6*sp.identity(400), lanm=2, maxit=1)


def test_density_finds_its_bounds_with_few_products():
    calls = []
    for d in (np.linspace(0, 1, 1000)**2, np.logspace(-12, 0, 2000)):
        op = LinearOperator((len(d), len(d)), matvec=lambda x: calls.append(1) or d*x, dtype=float)
        ae.spectral_density(op, method="kpm", nvec=1, deg=10)
    assert len(calls) < 2500


@pytest.mark.parametrize("method", ["kpm", "lanczos"])
def test_default_bounds_with_an_uneven_mass(method):
    r = np.random.default_rng(1)
    w, m = np.sort(r.random(300)), 10.**r.uniform(-7, 0, 300)
    for seed in range(4):
        d = ae.spectral_density(sp.diags(w*m), sp.diags(m), method=method, seed=seed, nvec=10)
        assert abs(d.lmin - w[0]) < 1e-3 and abs(d.lmax - w[-1]) < 1e-3
        assert abs(d.count(.3, .6) - np.count_nonzero((w >= .3) & (w <= .6))) < 25


@pytest.mark.parametrize("nslices", [2, 8, 60])
def test_slices_of_a_clustered_spectrum(nslices):
    d = ae.spectral_density(sp.diags(np.linspace(0, 1, 1000)**4), method="kpm", deg=1000)
    s = ae.slice_spectrum(d, 0., 1., nslices)
    assert s[0] == 0. and s[-1] == 1. and np.all(np.diff(s) > 0)
    counts = [d.count(a, b) for a, b in zip(s, s[1:])]
    np.testing.assert_allclose(counts, np.mean(counts), rtol=.05)


@pytest.mark.parametrize("method", ["lanczos", "exact"])
def test_counts_outside_the_given_bounds(method):
    w = np.linspace(0, 1, 1000)
    if method == "exact":
        d = ae.exact_density(w, (.2, .8), sigma=.005)
    else:
        d = ae.spectral_density(sp.diags(w), bounds=(.2, .8), method=method, sigma=.005)
    assert abs(d.count(.85, .95) - 100) < 10
    assert d.count(.85, .95) == pytest.approx(d.cumulative(.95) - d.cumulative(.85))


def test_polynomials_that_miss_the_tolerance():
    A, M, _ = pencil(cond=1e6, complex_=False)
    A, M = aslinearoperator(A), aslinearoperator(M)
    for hermitian in (False, True):
        with pytest.raises(ValueError, match="mass polynomial error"):
            ae.spectrum_bounds(A, M, bsolve="poly", hermitian=hermitian)
    solve = la.cho_factor(pencil(cond=1e8)[1])
    A, M = (aslinearoperator(X) for X in pencil(cond=1e8)[:2])
    with pytest.warns(RuntimeWarning, match="density of states is approximate"):
        ae.spectral_density(A, M, hermitian=True, nvec=2, bsolve=lambda x: la.cho_solve(solve, x))


@pytest.mark.parametrize("hermitian", [False, True])
def test_callback_for_an_indefinite_mass(hermitian):
    m = np.ones(200)
    m[7] = -.1
    for M in (sp.diags(m).tocsr(), aslinearoperator(sp.diags(m).tocsr())):
        with pytest.raises(ValueError, match="positive definite"):
            ae.eigenvalue_count(sp.identity(200), M, 0., 2., bounds=(-20., 20.),
                                   bsolve=lambda x: (x.T/m).T, hermitian=hermitian)


def test_kpm_bounds_must_enclose_the_spectrum():
    A, M = sp.diags(np.linspace(0, 2, 300)), sp.diags(np.linspace(1, 2, 300))
    for mass in (None, M):
        with pytest.raises(ValueError, match="do not enclose"):
            ae.spectral_density(A if mass is None else A @ M, mass, method="kpm", bounds=(0, 1.8))
    # A single eigenvalue slightly outside, with a mass matrix of condition 1e8.
    M = sp.diags(np.logspace(-8, 0, 300))
    A = M @ sp.diags(np.r_[np.linspace(0, 1, 299), 1.001])
    with pytest.raises(ValueError, match="do not enclose"):
        ae.spectral_density(A, M, method="kpm", bounds=(0, 1))
    ae.spectral_density(A, M, method="kpm", bounds=(0, 1.001))


@pytest.mark.parametrize("hermitian", [False, True])
def test_operators_are_checked(hermitian):
    A, M, _ = pencil(complex_=hermitian)
    name = "Hermitian" if hermitian else "symmetric"
    skew = np.triu(np.ones_like(A), 1)
    for bad in (A + skew, aslinearoperator(A + skew)):
        with pytest.raises(ValueError, match=name):
            ae.spectrum_bounds(bad, hermitian=hermitian)
    for bad in (-M, aslinearoperator(-M)):
        with pytest.raises(ValueError, match="positive definite"):
            ae.spectrum_bounds(A, bad, bsolve=lambda x: -la.solve(M, x), hermitian=hermitian)
    nan = LinearOperator(A.shape, matvec=lambda x: np.nan*x, dtype=A.dtype)
    with pytest.raises(ValueError, match="finite"):
        ae.spectrum_bounds(nan, hermitian=hermitian)
    single = LinearOperator(A.shape, matvec=lambda x: x, dtype=np.complex64 if hermitian else np.float32)
    with pytest.raises(TypeError, match="float64 or complex128"):
        ae.spectral_density(single, hermitian=hermitian)
    declared = LinearOperator(A.shape, matvec=lambda x: x, dtype=A.dtype)
    declared.is_hermitian = declared.is_symmetric = False
    with pytest.raises(ValueError, match="=False"):
        ae.spectrum_bounds(declared, hermitian=hermitian)


def test_invalid_options():
    A = np.diag([1., 2., 4.])
    with pytest.raises(TypeError, match="hermitian=True"):
        ae.spectrum_bounds(A + 1j*np.eye(3, k=1) - 1j*np.eye(3, k=-1))
    with pytest.raises(ValueError, match="problem size"):
        ae.spectrum_bounds(lambda x: x)
    for options in (dict(method="exact"), dict(interval=(5., 6.)), dict(interval=(2., 1.)),
                    dict(nvec=0), dict(npts=1), dict(damping=3), dict(sigma=0.)):
        with pytest.raises(ValueError):
            ae.spectral_density(A, **options)
    with pytest.raises(ValueError):
        ae.exact_density([1., np.nan], (0., 2.))
    with pytest.raises(ValueError):
        ae.exact_density([1., 2.], (0., 2.), interval=(3., 4.))
    d = ae.exact_density([1., 2.], (0., 2.))
    with pytest.raises(ValueError):
        ae.slice_spectrum(d, 2., 0., 4)
    with pytest.raises(TypeError):
        ae.slice_spectrum(d, 0., 2., 2.5)


@pytest.mark.parametrize("scale", [1e-300, 1e-160, 1e160, 1e300])
def test_extreme_mass_units(scale):
    A, M = np.diag(np.linspace(-1., 1., 80)), np.diag(np.linspace(1., 2., 80))
    np.testing.assert_allclose(ae.spectrum_bounds(A*scale, M*scale), [-1., .5], rtol=1e-6)
    if scale in (1e-300, 1e300):
        with pytest.raises(ValueError, match="same factor"):
            ae.spectrum_bounds(A, M*scale)
    else:
        np.testing.assert_allclose(np.array(ae.spectrum_bounds(A, M*scale))*scale, [-1., .5],
                                   rtol=1e-6)
