# SPDX-License-Identifier: LGPL-2.1-only
"""Spectrum bounds, spectral density and eigenvalue counts (EVSL LanDos/LanDosG/kpmdos/exDOS)."""

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.integrate import trapezoid
from scipy.sparse.linalg import LinearOperator, aslinearoperator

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
        counts = samples @ (0.5 - 2 / np.pi * diag)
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


def test_unconverged_bounds_warn():
    A = sp.diags(np.linspace(0, 2, 400))
    with pytest.warns(RuntimeWarning, match="not converged"):
        ae.spectrum_bounds(A, lanm=2)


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


def test_kpm_bounds_must_enclose_the_spectrum():
    A, M = sp.diags(np.linspace(0, 2, 300)), sp.diags(np.linspace(1, 2, 300))
    for mass in (None, M):
        with pytest.raises(ValueError, match="do not enclose"):
            ae.spectral_density(A if mass is None else A @ M, mass, method="kpm", bounds=(0, 1.8))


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
