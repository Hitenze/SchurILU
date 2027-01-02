# SPDX-License-Identifier: LGPL-2.1-only
"""Interval solves against dense solutions."""

import warnings

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, aslinearoperator, factorized
from scipy.special import eval_chebyt

from schurilu import backend, eigen
from schurilu.eigen._evsl import _operators, _solvers
from schurilu.eigen._evsl._filter import cheb_eval, find_pol
from schurilu.eigen._evsl._hermitian import HermitianPencil
from schurilu.eigen._evsl._ops import NotPositiveDefiniteError, borth, random_start
from schurilu.eigen._evsl._solver import cut_slices, merge_slices, orthonormalize, spectral_range
from schurilu.eigen._kernels import cheb_apply

METHODS = ["PLanN", "PLanR", "PSI"]
needs_cpp = pytest.mark.skipif(not backend.compiled_available(),
                               reason="compiled extension not built")


def path(n):
    off = -np.ones(n - 1)
    return sp.diags([off, np.full(n, 2.), off], [-1, 0, 1]).tocsr()


def grid(*sizes):
    A = path(sizes[0])
    for n in sizes[1:]:
        A = sp.kronsum(A, path(n))
    return A.tocsr()


def fem(nx, ny):
    """Bilinear elements on a rectangle, ``(K, M)``."""
    def mass(n):
        return sp.identity(n) - path(n) / 6.
    return ((sp.kron(mass(ny), path(nx)) + sp.kron(path(ny), mass(nx))).tocsr(),
            sp.kron(mass(ny), mass(nx)).tocsr())


def rotated(d, seed=5, dtype=float):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((len(d), len(d)))
    if dtype is complex:
        Z = Z + 1j * rng.standard_normal(Z.shape)
    Q = np.linalg.qr(Z)[0]
    A = (Q * d) @ Q.conj().T
    return .5 * (A + A.conj().T)


def hermitian_pencil(n=15):
    """Noncommuting complex ``(A, M)`` with the eigenvalues 0, 1, 2, 3, 4, 5, 5, ..."""
    w = np.r_[np.arange(6.), 5., np.arange(6., n - 1)]
    L = np.linalg.cholesky(rotated(np.linspace(1., 3., n), 7, complex))
    A = L @ rotated(w, 3, complex) @ L.conj().T
    M = L @ L.conj().T
    return .5 * (A + A.conj().T), .5 * (M + M.conj().T), w


def check(r, wanted, A, M=None, atol=1e-10):
    """The count first, then the values, the residuals and the orthogonality."""
    assert len(r) == len(wanted), (len(r), len(wanted))
    np.testing.assert_allclose(r.eigenvalues, wanted, rtol=1e-10, atol=atol)
    X = r.eigenvectors
    MX = X if M is None else M @ X
    np.testing.assert_allclose(np.linalg.norm(A @ X - MX * r.eigenvalues, axis=0), r.residuals,
                               rtol=1e-5, atol=1e-11)
    assert np.all(r.residuals < r.info["tol"])
    np.testing.assert_allclose(X.conj().T @ MX, np.eye(len(r)), atol=1e-9)
    assert all(part.converged for part in r.info["slice_results"])


def solve(*args, **options):
    """A solve that must not warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return eigen.evsl(*args, **options)


def between(w, a, b):
    return w[(w >= a) & (w <= b)]


# -- real pencils ------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("nslices", [1, 3])
def test_standard_and_generalized(method, nslices):
    A = grid(30, 30)
    w = np.linalg.eigvalsh(A.toarray())
    r = solve(A, None, .4, 1., method, nslices)
    check(r, between(w, .4, 1.), A)
    cuts = r.info["slices"]
    assert len(cuts) == nslices + 1 and cuts[0] == .4 and cuts[-1] == 1.
    assert abs(r.info["ecount"] - len(r)) < 5*r.info["ecount_stderr"] + .1*len(r)
    assert r.info["matvecs"] > 0 and r.info["solves"] == 0

    K, M = fem(25, 20)
    w = la.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    check(solve(K, M, 1., 3., method, nslices), between(w, 1., 3.), K, M)


@pytest.mark.parametrize("method", METHODS)
def test_repeated_eigenvalues(method):
    # Multiplicities 3, 6 and more, also in the largest slice of the spectrum.
    A = grid(9, 9, 9)
    w = np.linalg.eigvalsh(A.toarray())
    distinct = np.unique(np.round(w, 9))
    a, b = .5*(distinct[40] + distinct[41]), .5*(distinct[48] + distinct[49])
    check(solve(A, None, a, b, method, 2), between(w, a, b), A)
    # The filter leaves nothing but the 20 copies of a repeated eigenvalue.
    d = np.r_[np.zeros(20), np.random.default_rng(1).uniform(.05, 1., 80)]
    r = solve(sp.diags(d), None, -1e-4, 1e-4, method)
    check(r, np.zeros(20), sp.diags(d))
    # Rounding errors of a filter of degree 10,000 exceed the default limit of PLanR.
    if method == "PLanR":
        d[20:] = np.random.default_rng(1).uniform(.001, 1., 80)
        check(solve(sp.diags(d), None, -1e-6, 1e-6, method), np.zeros(20), sp.diags(d))
    assert method != "PSI" or r.info["slice_results"][0].steps < 10


@pytest.mark.parametrize("method", METHODS)
def test_both_ends_of_the_spectrum(method):
    K, M = fem(20, 18)
    w = la.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    for a, b in ((w[0] - 1., .5*(w[7] + w[8])), (.5*(w[-9] + w[-10]), w[-1] + 1.),
                 (w[0] - 1., w[-1] + 1.)):
        check(solve(K, M, a, b, method), between(w, a, b), K, M)


@pytest.mark.parametrize("method", METHODS)
def test_eigenvalues_on_the_ends_of_the_interval(method):
    A = grid(25, 21)
    w = np.linalg.eigvalsh(A.toarray())
    check(solve(A, None, w[100], w[139], method, 2), w[100:140], A)
    # Eleven copies on the left end and a simple eigenvalue on the right one.
    d = np.r_[np.ones(11), 2., 5.]
    for nslices in (1, 4):
        for B in (np.diag(d), rotated(d)):
            check(solve(B, None, 1., 2., method, nslices), d[:12], B)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("offset", [-1e8, 1e10, 1e12])
def test_narrow_spectrum_far_from_zero(method, offset):
    # A residual limit relative to the ends of the interval exceeds the whole spectrum.
    for seed in range(3):
        w = np.sort(np.random.default_rng(seed).random(80))
        A = rotated(w, seed) + offset*np.eye(80)
        a, b = .5*(w[29] + w[30]), .5*(w[49] + w[50])
        gap = min(w[30] - w[29], w[50] - w[49])
        if gap < 1e-14*abs(offset):
            continue
        r = eigen.evsl(A, None, offset + a, offset + b, method, seed=seed)
        assert r.info["tol"] < .02
        assert len(r) == 20 and r.info["slice_results"][0].converged
        np.testing.assert_allclose(r.eigenvalues - offset, w[30:50], atol=1e-15*abs(offset) + 1e-7)


@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_one_point_and_narrow_spectra(method, hermitian):
    s = np.sqrt(np.linspace(1., 2., 9))
    for nslices in (1, 4):
        for c in (1., -2., 1e5, 0.):
            size = abs(c) or 1.
            for M in (None, sp.diags(s**2)):
                A = c*np.eye(9) if M is None else c*M.toarray()
                for a, b in ((c, c + size), (c - size, c), (c, c + 1e12*size)):
                    r = solve(A, M, a, b, method, nslices, hermitian=hermitian)
                    assert r.info["slices"][0] == a and r.info["slices"][-1] == b
                    assert len(r) == 9
                    np.testing.assert_allclose(r.eigenvalues, c, atol=1e-10*size)
                assert not len(solve(A, M, c + .5*size, c + size, method, nslices,
                                     hermitian=hermitian))
        for width in (1e-6, 1e-8, 1e-9):
            d = 1. + width*np.linspace(0., 1., 10)
            for a, b, wanted in ((d[0], d[-1], d), (.5*(d[2] + d[3]), 2., d[3:])):
                r = solve(rotated(d), None, a, b, method, nslices, hermitian=hermitian)
                assert len(r) == len(wanted)
                np.testing.assert_allclose(r.eigenvalues, wanted, rtol=0., atol=1e-12)


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("method", METHODS)
def test_low_rank(method, dtype):
    rng = np.random.default_rng(0)
    values = (np.zeros(40), np.r_[1.3, np.zeros(39)], rng.choice([-1., 0., .5, 1.], 40),
              np.r_[rng.uniform(.1, 2., 20)*rng.choice([-1, 1], 20), np.zeros(20)])
    for w in values:
        A, w = rotated(w, 1, dtype), np.sort(w)
        for a, b in ((.05, 10.), (-10., -.05), (-.01, .01)):
            r = solve(A, None, a, b, method, hermitian=dtype is complex)
            check(r, between(w, a, b), A)


@pytest.mark.parametrize("scale, mass", [(1e-300, 1.), (1e-150, 1.), (1e150, 1.), (1e280, 1.),
                                         (1., 1e-200), (1., 1e200)])
@pytest.mark.parametrize("method", METHODS)
def test_units_do_not_matter(method, scale, mass):
    K, M = fem(13, 9)
    w = la.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    a, b, f = .5*(w[9] + w[10]), .5*(w[19] + w[20]), scale/mass
    r = solve(scale*K, mass*M, a*f, b*f, method)
    np.testing.assert_allclose(r.eigenvalues/f, w[10:20], rtol=1e-9)
    w = np.linalg.eigvalsh(K.toarray())
    a, b = .5*(w[9] + w[10]), .5*(w[19] + w[20])
    r = solve(scale*K, None, a*scale, b*scale, method)
    np.testing.assert_allclose(r.eigenvalues/scale, w[10:20], rtol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_light_masses(method):
    K, M = fem(16, 12)
    d = 10.**np.random.default_rng(1).uniform(-4, 4, M.shape[0])
    D = sp.diags(d)
    w = la.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    r = solve(D @ K @ D, D @ M @ D, 1., 3., method)
    np.testing.assert_allclose(r.eigenvalues, between(w, 1., 3.), rtol=1e-8)


def test_slices_give_orthogonal_vectors():
    # Vectors from two slices with close eigenvalues are orthogonal only up to their residuals.
    w = np.sort(np.random.default_rng(3).random(200))
    A = rotated(w)
    r = solve(A, None, .3, .7, "PSI", 5, tol=1e-4)
    np.testing.assert_allclose(r.eigenvectors.T @ r.eigenvectors, np.eye(len(r)), atol=1e-12)
    assert len(r) == len(between(w, .3, .7)) and np.all(r.residuals < 1e-4)


# -- operators ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_matrix_free_products(method):
    A = grid(18, 16)
    w = np.linalg.eigvalsh(A.toarray())
    want = eigen.evsl(A, None, .5, 1.2, method)
    for op in (aslinearoperator(A), lambda x: A @ x,
               LinearOperator(A.shape, matvec=lambda x: A @ x, dtype=float)):
        r = solve(op, None, .5, 1.2, method, n=A.shape[0])
        check(r, between(w, .5, 1.2), A)
        assert r.info["matvecs"] == want.info["matvecs"]
    assert not len(solve(lambda x: np.arange(1., 11.)*x, None, 1.2, 1.5, method, n=10))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("how", ["poly", "callback", "operators"])
def test_mass_solves_without_a_factorization(method, how):
    K, M = fem(16, 14)
    w = la.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    L = np.linalg.cholesky(M.toarray())
    options = dict(bsolve="poly") if how == "poly" else dict(
        bsolve=factorized(M.tocsc()),
        bsqrt=lambda x: la.solve_triangular(L, x, lower=True, trans="T"))
    A, B = (aslinearoperator(K), aslinearoperator(M)) if how == "operators" else (K, M)
    check(solve(A, B, 1., 2., method, **options), between(w, 1., 2.), K, M)


# -- complex Hermitian pencils -----------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_hermitian(method):
    A, M, w = hermitian_pencil()
    for nslices in (1, 2):
        r = solve(A, M, 4., 9., method, nslices, hermitian=True)
        check(r, w[4:11], A, M)
        assert r.eigenvectors.dtype == np.complex128 and np.linalg.norm(r.eigenvectors.imag) > 0
    if method == "PLanN":
        r = solve(lambda x: A @ x, lambda x: M @ x, 3., 6., n=len(w), hermitian=True, bsolve="poly")
        check(r, w[3:8], A, M)
        assert r.info["bsolve_err"] <= 1e-12
    r = solve(A, M, 16., 18., method, hermitian=True)
    assert r.eigenvectors.shape == (len(w), 0) and r.eigenvectors.dtype == np.complex128
    with pytest.raises(TypeError, match="hermitian=True"):
        eigen.evsl(A, None, 3., 9., method)


# -- convergence reports -----------------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_a_slice_that_stops_early_is_reported(method):
    A = sp.diags(np.linspace(0., 1., 1500))
    short = dict(max_its=1) if method != "PLanN" else dict(mlan=5)
    with pytest.warns(RuntimeWarning, match="before convergence"):
        r = eigen.evsl(A, None, .3, .6, method, nev=4, filter_deg=8, **short)
    assert not r.info["slice_results"][0].converged and np.all(r.residuals < r.info["tol"])
    # A limit below the rounding errors.
    B = 1e10*grid(6, 6)
    with pytest.warns(RuntimeWarning, match="before convergence"):
        r = eigen.evsl(B, 1e10*sp.identity(36), 1., 2., method, tol=1e-12, mlan=36, max_its=40)
    assert r.info["tol"] == 1e-12 and np.all(r.residuals < 1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_a_wide_spectrum_hides_no_eigenvalue(method):
    # Large entries of both signs leave the filter almost flat on the rest of the spectrum.
    for seed in range(3):
        rng = np.random.default_rng(seed)
        d = np.zeros(144)
        d[rng.choice(144, 4, False)] = 1e4*np.array([1., .7, -.6, -1.])
        A = grid(12, 12) + sp.diags(d)
        w = np.linalg.eigvalsh(A.toarray())
        i = 40 + 20*seed
        r = solve(A, None, .5*(w[i-1] + w[i]), .5*(w[i+4] + w[i+5]), method, seed=seed, max_deg=200)
        check(r, w[i:i+5], A, atol=1e-7)


@pytest.mark.parametrize("method", METHODS)
def test_an_eigenvalue_next_to_a_dense_band(method):
    # The Ritz values of the band reach their limits long before the wanted one.
    rng = np.random.default_rng(4)
    w = np.sort(np.r_[.49*rng.random(150), .52 + .01*rng.random(448), 1., .52 - 6e-6])
    check(solve(sp.diags(w), None, .5, .52, method), between(w, .5, .52), sp.diags(w))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("options", [dict(max_deg=20), dict(filter_deg=5)])
def test_low_degrees_miss_nothing_silently(method, options):
    for seed in range(3):
        w = np.sort(np.random.default_rng(seed).random(500))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = eigen.evsl(sp.diags(w), None, .5*(w[199] + w[200]), .5*(w[202] + w[203]), method,
                           seed=seed, **options)
        assert len(r) == 3 or not r.info["slice_results"][0].converged


def test_emptiness_has_the_claimed_probability():
    # An eigenvalue at bar, just above the rest. The bound for c^2 < x/n is sqrt(2 x/pi).
    n, claims, bar = 200, 0, 1.
    w = np.r_[np.linspace(0., .97, n - 1), bar]
    for seed in range(400):
        v = np.random.default_rng(seed).standard_normal(n)
        V, alpha, beta = [v/la.norm(v)], [], []
        test = _solvers._Emptiness(bar - 1e-12, n)
        test.goal = 25.*n
        for _ in range(60):
            v = w*V[-1]
            alpha.append(V[-1] @ v)
            for _ in range(2):
                v = v - np.array(V).T @ (np.array(V) @ v)
            beta.append(la.norm(v))
            V.append(v/beta[-1])
            if test.step(alpha[-1], beta[-1]):
                claims += 1
                break
            if test.hit:
                break
    assert claims < 400*(np.sqrt(2./(25.*np.pi)) + .06)


@pytest.mark.parametrize("method", METHODS)
def test_far_ends_of_the_interval(method):
    A = grid(9, 9)
    w = np.linalg.eigvalsh(A.toarray())
    for far in (1e14, 1e300):
        check(solve(A, None, -far, 1., method, 2), between(w, -far, 1.), A)
        check(solve(A, None, 7., far, method), between(w, 7., far), A)


@pytest.mark.parametrize("method", METHODS)
def test_no_eigenvalue_in_the_interval(method):
    A, M = path(40), .1*path(40) + sp.identity(40)
    w = la.eigh(A.toarray(), M.toarray(), eigvals_only=True)
    a, b = w[20] + .3*(w[21] - w[20]), w[20] + .7*(w[21] - w[20])
    for mass in (M, lambda x: M @ x):
        r = solve(A, mass, a, b, method, 2, n=40, bsolve="poly", dos_deg=30, dos_nvec=5)
        assert len(r) == 0 and r.eigenvectors.shape == (40, 0)


@pytest.mark.parametrize("method", METHODS)
def test_mass_polynomial_that_does_not_commute(method):
    rng = np.random.default_rng(2)
    d = 1. + rng.random(150)
    A, M = grid(15, 10) + 10.*sp.diags(d), sp.diags(d)
    w = la.eigh(A.toarray(), M.toarray(), eigvals_only=True)
    a, b = .5*(w[59] + w[60]), .5*(w[69] + w[70])
    check(solve(A, M, a, b, method, bsolve="poly"), w[60:70], A, M)


@pytest.mark.parametrize("method", METHODS)
def test_bounds_must_enclose_the_spectrum(method):
    with pytest.raises(ValueError, match="do not enclose the spectrum"):
        eigen.evsl(grid(12, 12), None, .4, 1., method, bounds=(0., 5.), dos="lanczos")


def test_small_filter_degrees_find_all_pairs():
    # The check pass completes a slice where the block iteration stalls.
    A = grid(30, 17)
    w = np.linalg.eigvalsh(A.toarray())
    a, b = w[0] - 1e-3, .5*(w[244] + w[245])
    check(solve(A, None, a, b, "PSI", 3), w[:245], A)
    d = np.sort(np.random.default_rng(22).uniform(-1., 1., 48))
    check(solve(sp.diags(d), None, .044, .054, "PSI", max_deg=100), between(d, .044, .054),
          sp.diags(d))
    # An interval with the whole spectrum uses A itself as the filter.
    d = np.arange(11.)
    check(solve(sp.diags(d), None, -1., 11., "PSI", max_its=1), d, sp.diags(d))


@pytest.mark.parametrize("method", ["PLanN", "PLanR"])
def test_tight_clusters(method):
    rng = np.random.default_rng(3)
    d = np.r_[np.zeros(3), 1e-13*rng.random(3), 1e-3*(.3 + 1e-6*rng.random(3)),
              1e-3*(.31 + 1e-6*rng.random(5)), 1e-3*np.linspace(.05, 1.2, 30),
              np.linspace(1.3e-3, 1., 1400)]
    r = solve(sp.diags(d), None, 1.2e-5, 1.2e-3, method, 2)
    check(r, between(np.sort(d), 1.2e-5, 1.2e-3), sp.diags(d))


# -- parts -------------------------------------------------------------------------------
def test_interior_filters():
    for damping, thresh in ((2, .8), (1, .8), (0, .5)):
        for a, b in ((.3, .5), (.45, .451), (1e-5, 6e-4), (.9, .99)):
            f = find_pol(a, b, 0., 1., damping=damping, thresh_int=thresh)
            x = np.linspace(a, b, 5001)
            assert f(x).min() >= f.bar - 1e-12 and f.bar <= thresh
            far = np.r_[np.linspace(0., a - .3*(b - a), 999), np.linspace(b + .3*(b - a), 1., 999)]
            assert f(far[(far >= 0) & (far <= 1)]).max() < f.bar
            # The degree is minimal.
            lower = find_pol(a, b, 0., 1., damping=damping, thresh_int=thresh, deg=f.deg - 1)
            assert f.deg <= 3 or lower(np.array([a, b])).max() > thresh
    assert find_pol(.5, .5 + 1e-7, 0., 1., max_deg=500).deg == 500


def test_end_filters_are_quotients_of_chebyshev_polynomials():
    t = np.linspace(-1., 1., 257)
    for side in (-1., 1.):
        for width in np.geomspace(1e-5, .85, 32):
            x = side*(1. - 2.*width)
            edge = x - side*.1*np.sqrt(abs(side - x)*.5)
            c, e = .5*(edge - side), .5*abs(edge + side)
            for degree in (0, 13):
                f = find_pol(min(side, x), max(side, x), -1., 1., max_deg=96, deg=degree)

                def exact(k, s):
                    return eval_chebyt(k, (s - c)/e)/eval_chebyt(k, (side - c)/e)

                low = 1e-3 if degree else .2
                k = next((k for k in range(1, degree or 96) if exact(k, x) < low), degree or 96)
                assert f.deg == k
                np.testing.assert_allclose(f(t), exact(k, t), atol=1e-10)
                assert abs(f.bar - exact(k, x)) < 1e-10


def test_bounds_and_cuts_of_a_point():
    lo, hi = spectral_range(3., 3., 0., 1.)
    assert lo < 3. < hi and hi - lo < 1e-9
    assert spectral_range(-1., 1., 0., 1.) == (-1., 1.)
    lo, hi = spectral_range(0., 0., 0., 5.)
    assert lo < 0. < hi
    density = eigen.spectral_density(3.*np.eye(6))
    np.testing.assert_array_equal(cut_slices(density, 1., 7., 3., 3. + 1e-10, 3, 100),
                                  [1., 7., 7., 7.])


def test_copies_from_two_slices_are_merged():
    # Two bases of the same null space with very different rounding errors.
    V = np.eye(3)[:, :2]
    W = V @ np.array([[1., 1.], [-1., 1.]])/np.sqrt(2)
    mu, X = merge_slices(_operators.OperatorPencil(np.diag([0., 0., 1.])), np.diag([0., 0., 1.]),
                         [np.array([1e-37, 2e-36]), np.array([1e-32, 4e-31])], [V, W], 1.)
    np.testing.assert_allclose(mu, [0., 0.], atol=1e-15)
    np.testing.assert_allclose(X @ X.T, V @ V.T, atol=1e-15)


def test_copies_with_a_large_tolerance_are_merged():
    A = np.diag([1., 1.1, 1.2, 1.4])
    for error, count in ((np.array([0., 1e-3, 0., 1e-3]), 2), (np.array([0., 1e-3, 0., 0.]), 3)):
        # The second error is an eigenvector that no slice returned by itself.
        u = np.eye(4)[0] + error
        u /= np.linalg.norm(u)
        X = np.c_[np.eye(4)[:, 0], u, np.eye(4)[:, 2]]
        lam = np.array([1., u @ A @ u, 1.2])
        lam, X, res = orthonormalize(_operators.OperatorPencil(A), A, None, lam, X, np.full(3, 1e-4), 1e-3)
        np.testing.assert_allclose(lam, [1., 1.2] if count == 2 else [1., 1.1, 1.2], atol=1e-6)
        np.testing.assert_allclose(X.T @ X, np.eye(count), atol=1e-13)
        assert np.all(res < 1e-3)


def test_dependent_basis_is_reduced():
    w = np.r_[np.zeros(20), np.linspace(.1, 2., 20)]
    A = rotated(w, 1, complex)
    V = la.eigh(A)[1][:, -3:]
    P = HermitianPencil(A)
    out = _solvers._rayleigh_ritz(P, np.hstack([V, V[:, :2]]), .05, 10., 1e-8)
    np.testing.assert_allclose(out.eigenvalues, w[-3:], atol=1e-12)
    # An indefinite mass is an error, not a dependent basis.
    P.B = np.diag(np.r_[-1., np.ones(39)])
    with pytest.raises(NotPositiveDefiniteError):
        _solvers._rayleigh_ritz(P, np.eye(40, 3, dtype=complex), .05, 10., 1e-8)


# -- options and backends ----------------------------------------------------------------
@pytest.mark.parametrize("options", [
    dict(mlan=0), dict(max_its=0), dict(nev=0), dict(nev_factor=-1.), dict(max_deg=0),
    dict(damping=3), dict(thresh_int=1.5), dict(thresh_ext=0.), dict(filter_deg=-1),
    dict(seed=-1), dict(method="RLanN"), dict(dos="exact"), dict(tol=0.), dict(nslices=0),
    dict(bounds=(2., 1.)), dict(a=2., b=1.), dict(bsolve="qr")])
def test_bad_options(options):
    with pytest.raises(ValueError):
        eigen.evsl(path(10), sp.identity(10), **dict(dict(a=1., b=2.), **options))


def test_empty_interval_and_values_only():
    A = grid(10, 10)
    r = solve(A, None, 20., 30.)
    assert len(r) == 0 and r.eigenvectors.shape == (100, 0) and r.info["slice_results"] == []
    r = solve(A, None, 1., 2., "plann", eigvecs=False)
    assert r.eigenvectors is None and len(r) == len(between(np.linalg.eigvalsh(A.toarray()), 1., 2.))


@pytest.mark.parametrize("kind", ["real", "mass", "complex"])
def test_gram_schmidt(kind):
    n, rng = 60, np.random.default_rng(4)
    if kind == "complex":
        pencil = HermitianPencil(sp.csr_matrix(rotated(np.arange(1., n + 1), dtype=complex)))
    else:
        pencil = _operators.OperatorPencil(grid(n), fem(n, 1)[1] if kind == "mass" else None)
    Q = BQ = np.empty((n, 0), dtype=pencil.dtype, order="F")
    for size in range(12):
        # Almost all of the vector lies in the last two columns, or in all of them.
        for part in (slice(-2, None), slice(None)):
            C = pencil.random(rng, max(size, 1))[:size, 0]
            x = Q[:, part] @ C[part] + 1e-6 * pencil.random(rng)
            y, By, h, before, after = borth(Q, BQ, x, pencil)
            np.testing.assert_allclose(y + Q @ h, x, rtol=0., atol=1e-14)
            np.testing.assert_allclose(By, pencil.bmul(y), rtol=0., atol=1e-15)
            assert np.max(np.abs(BQ.conj().T @ y), initial=0.) < 1e-14 * after
            assert after == pytest.approx(np.sqrt(np.vdot(y, By).real))
            assert before == pytest.approx(np.sqrt(np.vdot(x, pencil.bmul(x)).real))
        Q, BQ = (np.asfortranarray(np.column_stack([U, u / after])) for U, u in ((Q, y), (BQ, By)))
    assert borth(Q, BQ, Q @ np.ones(12), pencil)[-1] < 1e-14


def test_restarted_lanczos_stops_with_its_basis_half_full():
    # Both methods stop at the same step if no restart is needed.
    A = grid(11, 12, 13)
    A = A + sp.diags(np.random.default_rng(0).uniform(-.1, .1, A.shape[0]))
    steps, pairs = [], []
    for method in ("PLanN", "PLanR"):
        r = solve(A, None, 2., 2.4, method, mlan=500)
        steps.append(r.info["slice_results"][0].steps)
        pairs.append(r.eigenvalues)
    np.testing.assert_allclose(*pairs, rtol=0., atol=1e-12)
    assert steps[1] <= steps[0] + 20 < 300


def test_restarted_lanczos_fills_its_basis_after_a_failed_stop(monkeypatch):
    w = np.random.default_rng(0).uniform(0., 10., 400)
    pencil = _operators.OperatorPencil(sp.csr_matrix(rotated(w)))
    ritz, sizes = _solvers._rayleigh_ritz, []

    def first_fails(pencil, Y, *args):
        out = ritz(pencil, Y, *args)
        out.candidates += not sizes
        sizes.append(len(out.eigenvalues))
        return out

    steps = []
    for replaced in (ritz, first_fails):
        monkeypatch.setattr(_solvers, "_rayleigh_ritz", replaced)
        out = _solvers.lanczos_tr(pencil, find_pol(4., 4.5, 0., 10.), 4., 4.5, nev=24, mlan=200,
                                  max_its=600, tol=1e-10, rng=np.random.default_rng(1))
        assert out.converged
        np.testing.assert_allclose(out.eigenvalues, between(np.sort(w), 4., 4.5), atol=1e-12)
        steps.append(out.steps)
    # Early, with the whole basis, and after one restart to confirm the number of pairs.
    assert steps[0] < 150 and len(sizes) == 3 and 200 < steps[1] < 400


@needs_cpp
@pytest.mark.parametrize("index", [np.int32, np.int64])
def test_compiled_filter(index):
    A = grid(12, 10)
    A.indices, A.indptr = A.indices.astype(index), A.indptr.astype(index)
    rng = np.random.default_rng(1)
    for deg in (0, 1, 2, 7, 60):
        mu = rng.standard_normal(deg + 1)
        for X in (rng.standard_normal(120), rng.standard_normal((120, 3)),
                  np.asfortranarray(rng.standard_normal((120, 4)))[:, ::2]):
            want = cheb_apply(A, mu, 4., 4.05, X, "python")
            got = cheb_apply(A, mu, 4., 4.05, X, "cpp")
            np.testing.assert_allclose(got, want, rtol=0., atol=1e-13*max(1., abs(want).max()))
            np.testing.assert_array_equal(cheb_apply(A.tocsc(), mu, 4., 4.05, X, "cpp"), got)
    for mu, dd, x in ((np.ones(3), 0., np.ones(120)), (np.ones(3), 1., np.ones(119)),
                      (np.zeros(0), 1., np.ones(120))):
        with pytest.raises(ValueError):
            cheb_apply(A, mu, 0., dd, x, "cpp")
    if index is np.int64:
        # Not cut to 32 bits, also when X has to be converted.
        far = A.indices.copy()
        far[7] += 2**32
        with pytest.raises(ValueError, match="out of range"):
            backend._core.cheb_apply(A.indptr, far, A.data, 120, np.ones(4), 0., 1.,
                             np.asfortranarray(np.ones((120, 2))), np.empty((120, 2)))
    A.indices[7] = 500
    for x in (np.ones(120), np.ones((120, 2))):
        with pytest.raises(ValueError, match="out of range"):
            cheb_apply(A, np.ones(4), 0., 1., x, "cpp")


@needs_cpp
@pytest.mark.parametrize("method", METHODS)
def test_backends_agree(method):
    A = grid(20, 18)
    python, cpp = (solve(A, None, .5, 1., method, backend=name) for name in ("python", "cpp"))
    assert python.info["backend"] == "python" and cpp.info["backend"] == "cpp"
    np.testing.assert_allclose(python.eigenvalues, cpp.eigenvalues, rtol=1e-12)
    with backend.use_backend("python"):
        assert solve(A, None, .5, 1., method).info["backend"] == "python"


@pytest.mark.parametrize("mass", [None, 1e4])
def test_no_eigenvalue_is_lost_between_slices(mass):
    # The error that tol allows can move an eigenvalue across a cut.
    for seed in (11, 25):
        w = np.sort(np.random.default_rng(seed).random(100))
        a, b = .5*(w[19] + w[20]), .5*(w[79] + w[80])
        A, M = sp.diags(w), None
        if mass:
            A, M = mass*A, mass*sp.identity(100, format="csr")
        r = solve(A, M, a, b, "PSI", 30, seed=seed, tol=1e-2*np.sqrt(mass or 1.))
        assert len(r) == 60


@pytest.mark.parametrize("nslices", [1, 4])
@pytest.mark.parametrize("tol", [1e-4, 1e-2])
def test_a_large_tolerance_keeps_eigenvalues_on_the_ends(tol, nslices):
    w = np.arange(1., 41.)
    for seed in range(5):
        r = solve(rotated(w, seed), None, 18., 22., "PSI", nslices, tol=tol, seed=seed)
        np.testing.assert_allclose(r.eigenvalues, w[17:22], atol=tol)


@pytest.mark.parametrize("method", METHODS)
def test_an_eigenvalue_at_the_minimum_of_a_given_filter(method):
    for a, b, degree in ((.7, .85, 70), (-.2, -.05, 75), (-.5, -.25, 50)):
        f = find_pol(a, b, -1., 1., deg=degree, damping=0)
        x = np.cos(np.linspace(np.arccos(b), np.arccos(a), 200001))
        assert f.bar <= f(x).min()
        w = np.r_[x[np.argmin(f(x))], -1., 1., np.random.default_rng(1).uniform(-1., 1., 80)]
        r = solve(sp.diags(w), None, a, b, method, filter_deg=degree, damping=0, bounds=(-1., 1.))
        assert len(r) == len(between(w, a, b))


@pytest.mark.parametrize("method", ["PLanN", "PLanR"])
def test_errors_of_bsolve_larger_than_the_interval(method):
    # The filter sees eigenvalues that are off by 1e-3 of their size.
    rng = np.random.default_rng(0)
    w, d = np.sort(rng.uniform(99., 100., 400)), rng.uniform(1., 3., 400)
    e = 1. + 1e-3*rng.choice([-1., 1.], 400)
    a, b = .5*(w[149] + w[150]), .5*(w[159] + w[160])
    r = solve(sp.diags(w*d), sp.diags(d), a, b, method, bsolve=lambda x: e*x/d,
              bsqrt=lambda x: x/np.sqrt(d))
    np.testing.assert_allclose(r.eigenvalues, w[150:160], rtol=1e-10)


def test_mass_is_scaled_before_it_is_inverted(monkeypatch):
    d = 10.**np.linspace(-4., 4., 60)
    D, w = sp.diags(np.sqrt(d)), np.linalg.eigvalsh(path(60).toarray())
    A, M = D @ path(60) @ D, sp.diags(d)
    assert len(solve(A, M, 1., 2., bsolve="poly")) == len(between(w, 1., 2.))
    factored = []
    factor = _operators._factor_spd
    monkeypatch.setattr(_operators, "_factor_spd", lambda B: factored.append(B) or factor(B))
    assert len(solve(A, M, 1., 2.)) == len(between(w, 1., 2.))
    assert len(factored) == 1


@pytest.mark.parametrize("method", METHODS)
def test_one_repeated_eigenvalue_and_many_slices(method):
    assert len(solve(sp.identity(350), None, 0., 2., method, 10)) == 350


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("nslices", [1, 3])
def test_all_products_are_counted(method, nslices):
    calls, A = [0], grid(12, 12)

    def product(x):
        calls[0] += 1
        return A @ x

    r = solve(product, None, 1., 3., method, nslices, n=144)
    # Two products check that a function is symmetric.
    assert r.info["matvecs"] == calls[0] - 2


@pytest.mark.parametrize("method", METHODS)
def test_no_eigenvalue_outside_the_interval(method):
    A = sp.diags(np.arange(101.))
    for seed in range(3):
        r = solve(A, None, 1e-12, 1000., method, seed=seed)
        assert len(r) == 100 and r.eigenvalues[0] > .5
    # Rounding errors of a large penalty leave large residuals, but not large errors.
    d = np.zeros(144)
    d[::12] = 1e10
    A = grid(12, 12) + sp.diags(d)
    w = np.linalg.eigvalsh(grid(11, 12).toarray())
    b = w[20] - 1e-3
    r = solve(A, None, 1., b, "PLanR" if method == "PSI" else method)
    np.testing.assert_allclose(r.eigenvalues, between(w, 1., b), atol=1e-4)


@pytest.mark.parametrize("method", METHODS)
def test_dense_matrices_with_eigenvalues_on_the_ends(method):
    for seed in range(8):
        A = rotated(np.sort(np.random.default_rng(seed).random(60)), seed)
        w = np.linalg.eigvalsh(A)
        r = solve(A, None, w[10], w[30], method, seed=seed)
        assert len(r) == 21
        np.testing.assert_allclose(r.eigenvalues, w[10:31], rtol=0., atol=5e-15)


@pytest.mark.parametrize("method", ["PLanN", "PLanR"])
@pytest.mark.parametrize("options", [dict(hermitian=True), dict(diag_scale=False)])
def test_an_eigenvector_of_small_mass(method, options):
    # A Gaussian start vector holds almost nothing of it.
    for seed in range(2):
        rng = np.random.default_rng(seed)
        w, m = rng.random(400), np.full(400, 1e14)
        w[(w > .43) & (w < .47)] = .7
        w[7], m[7] = .45, 1.
        r = solve(sp.diags(w*m), sp.diags(m), .44, .46, method, seed=seed, **options)
        np.testing.assert_allclose(r.eigenvalues, [.45], rtol=1e-10)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("options", [dict(filter_deg=150), dict(filter_deg=400),
                                     dict(thresh_ext=1e-16)])
def test_strong_filter_at_an_end_of_the_spectrum(method, options):
    # Its value at the inner end must stay above the rounding errors.
    for seed in range(8):
        w = np.sort(np.random.default_rng([seed, 6]).random(100))
        a, b = [(-1., .5 * (w[9] + w[10])), (.5 * (w[-11] + w[-10]), 2.)][seed % 2]
        r = solve(sp.diags(w), None, a, b, method, seed=seed, **options)
        np.testing.assert_allclose(r.eigenvalues, between(w, a, b), rtol=0., atol=1e-13)


@pytest.mark.parametrize("bounds, a, b", [((0., 6.), 6.5, 9.), ((1., 8.), -1., .9)])
def test_bounds_that_leave_out_the_interval(bounds, a, b):
    A = grid(12, 11)
    with pytest.raises(ValueError, match="do not enclose the spectrum"):
        eigen.evsl(A, None, a, b, bounds=bounds)
    # Nothing is missing on the other side.
    assert len(solve(A, None, -3., -1., bounds=bounds)) == 0
    assert len(solve(A, None, 8., 9., bounds=(0., 7.9))) == 0


def test_basis_that_rounding_keeps_from_being_orthonormal():
    # The masses cover 14 decades and the diagonal scaling does not cure M = L L^T.
    n = 60
    for seed in (6, 10):
        rng = np.random.default_rng(seed)
        w, m = np.sort(rng.random(n)), 10. ** rng.uniform(0, 14, n)
        L = np.tril(rng.uniform(-.3, .3, (n, n)) * (rng.random((n, n)) < .05), -1) + np.eye(n)
        L = L * np.sqrt(m)
        A, M = (L * w) @ L.T, L @ L.T
        a, b = .5 * (w[20] + w[21]), .5 * (w[25] + w[26])
        for method in METHODS:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = eigen.evsl(sp.csr_matrix(.5 * (A + A.T)), sp.csr_matrix(.5 * (M + M.T)), a, b,
                               method, seed=seed, max_deg=300)
            assert len(r) == 5 or caught


@pytest.mark.parametrize("hermitian", [False, True])
def test_warning_for_a_mass_near_singular_after_scaling(hermitian):
    rng = np.random.default_rng(3)
    Q, w = np.linalg.qr(rng.standard_normal((60, 60)))[0], np.linspace(0., 1., 60)

    def problem(cond):
        L = Q * np.sqrt(np.geomspace(1./cond, 1., 60))
        A, M = (L * w) @ L.T, L @ L.T
        return .5*(A + A.T), .5*(M + M.T)

    with pytest.warns(RuntimeWarning, match="condition number of about"):
        eigen.evsl(*problem(3e14), .4, .5, max_deg=200, hermitian=hermitian)
    solve(*problem(1e8), .4, .5, hermitian=hermitian)
    # The bounds come from the solver, so their errors must not raise.
    w += 10.
    for seed in range(6):
        Q = np.linalg.qr(np.random.default_rng(seed).standard_normal((60, 60)))[0]
        with pytest.warns(RuntimeWarning, match="condition number of about"):
            eigen.evsl(*problem(3e14), 10.4, 10.5, "PSI", max_deg=200, hermitian=hermitian)
    w -= 10.
    # Different masses alone do no harm.
    m = 10. ** rng.uniform(0., 15., 60)
    assert len(solve(sp.diags(w*m), sp.diags(m), .395, .5, hermitian=hermitian)) == 6


@pytest.mark.parametrize("method", METHODS)
def test_ends_on_eigenvalues_with_a_heavy_mass(method):
    # The heavy mass makes a residual look like a much smaller error of the eigenvalue.
    w, m = np.arange(1., 41.), np.r_[np.ones(39), 1e10]
    r = solve(sp.diags(w*m), sp.diags(m), 11., 15., method)
    np.testing.assert_allclose(r.eigenvalues, np.arange(11., 16.), rtol=1e-12)


@pytest.mark.parametrize("method", ["PLanR", "PSI"])
def test_an_early_stop_with_eigenvalues_on_the_ends(method):
    A = sp.diags(np.arange(1., 41.))
    assert len(solve(A, None, 18., 24., method, tol=.01)) == 7
    for max_its in range(1, 25):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = eigen.evsl(A, None, 18., 24., method, tol=.01, max_its=max_its)
        record, = r.info["slice_results"]
        assert len(r) == 7 or caught and not record.converged
        assert record.steps <= max_its


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("hermitian", [False, True])
def test_a_mass_between_very_different_ones(method, hermitian):
    # Neither a Gaussian vector nor M^-1 times one has much of it.
    m = np.array([1e-28, 1e-14, 1.])
    for seed in range(5):
        r = solve(sp.diags(np.array([.25, .5, .75])*m), sp.diags(m), .45, .55, method,
                  hermitian=hermitian, diag_scale=False, seed=seed)
        np.testing.assert_allclose(r.eigenvalues, [.5])


def test_residuals_belong_to_the_returned_eigenvalues():
    # Rounding an eigenvalue near 1e12 changes the residual by about 1e-4.
    M, reported = np.diag([1.1, 1.3]), 0.
    for shift in range(20):
        A = np.array([[1e12 + shift, .3], [.3, 1e12]])
        for tol in (None, 1e-6):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                r = eigen.evsl(A, M, 5e11, 1.5e12, tol=tol)
            X = r.eigenvectors
            direct = np.linalg.norm(A @ X - M @ X * r.eigenvalues, axis=0)
            np.testing.assert_allclose(r.residuals, direct, rtol=0., atol=2e-16 * 1e12)
            assert tol is None or np.all(r.residuals < tol)
            reported = max(reported, r.residuals.max(initial=0.))
    assert reported > 1e-5


@pytest.mark.parametrize("bounds", [None, (0., 1.)])
def test_errors_of_bsolve_and_given_bounds(bounds):
    A = sp.diags(np.linspace(0., 1., 101))
    r = solve(A, sp.identity(101), .495, .505, bsolve=lambda x: 1.01*x, bounds=bounds)
    np.testing.assert_allclose(r.eigenvalues, [.5])
    with pytest.raises(ValueError, match="do not enclose the spectrum"):
        eigen.evsl(A, sp.identity(101), .495, .505, bsolve=lambda x: 1.01*x, bounds=(0., .9))


@pytest.mark.parametrize("method", METHODS)
def test_an_end_far_outside_the_spectrum(method):
    w = np.linspace(0., 1., 500)
    near = solve(sp.diags(w), None, -1., .01, method)
    far = solve(sp.diags(w), None, -1e22, .01, method)
    assert len(near) == len(far) == 5 and far.info["tol"] <= 1.01*near.info["tol"]
    assert solve(sp.diags(w + 1.), None, -1e300, 1.01, method).info["tol"] < 1e-5
    # The error of bsolve is relative to the eigenvalues and not to the end.
    r = solve(sp.diags(w), sp.identity(500), -1000., .01, method, bsolve=lambda x: 1.001*x)
    assert len(r) == 5


@pytest.mark.parametrize("method", METHODS)
def test_ends_on_eigenvalues_with_a_mass_near_singular(method):
    # The Rayleigh quotients have errors of about EPS times the condition number of M.
    for gap in (1e-4, 1e-6, 1e-8, 1e-10):
        block = np.array([[1., 1. - gap], [1. - gap, 1.]])
        for seed in range(3):
            for ends in ((1., 2.), (0., 1.)):
                assert len(solve(block, block, *ends, method, seed=seed)) == 2
    w, gaps = np.repeat(np.arange(6.), 4), 10. ** -np.linspace(1., 10., 24)
    blocks = [np.array([[1., 1. - gap], [1. - gap, 1.]]) for gap in gaps]
    M, A = la.block_diag(*blocks), la.block_diag(*(x*block for x, block in zip(w, blocks)))
    for seed in range(6):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = eigen.evsl(A, M, 2., 5., method, nslices=1 + seed % 3, seed=seed)
        # The default tol of PSI is close to the rounding errors of these residuals.
        if not (method == "PSI" and caught):
            np.testing.assert_allclose(r.eigenvalues, np.repeat(np.arange(2., 6.), 8), atol=1e-4)


def test_residuals_after_the_slices_are_joined():
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((40, 40)))[0]
    A = (Q * (1e12 + 1e10*np.sort(rng.random(40)))) @ Q.T
    A = sp.csr_matrix((A + A.T)/2)
    r = solve(A, None, 1e12, 1.011e12, "PSI", nslices=3)
    direct = np.linalg.norm(A @ r.eigenvectors - r.eigenvectors*r.eigenvalues, axis=0)
    assert len(r) == 40
    np.testing.assert_allclose(r.residuals, direct, rtol=1e-6)


def test_solves_with_blocks_are_counted():
    w, m = np.linspace(0., 1., 100), np.linspace(1., 2., 100)
    unseen = set()
    for method in METHODS:
        calls = []
        r = solve(sp.diags(w*m), sp.diags(m), .45, .55, method,
                  bsolve=lambda x: calls.append(1) or x/m)
        unseen.add(len(calls) - r.info["solves"])
    # Only the check of bsolve is left out.
    assert len(unseen) == 1 and unseen.pop() < 50


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("hermitian", [False, True])
def test_tiny_matrix_with_a_mass(method, hermitian):
    w, m = np.linspace(.1, 1., 10), np.linspace(1., 2., 10)
    r = solve(sp.diags(w*m*1e-300), sp.diags(m), .35e-300, .65e-300, method, hermitian=hermitian)
    np.testing.assert_allclose(r.eigenvalues * 1e300, [.4, .5, .6])


def test_start_vectors_without_an_accurate_square_root():
    # The polynomial for M^(-1/2) misses the middle mass, and M^-1 g has little of it.
    m = np.array([1e-31, 1e-20, 1.])
    P = _operators.OperatorPencil(sp.identity(3), sp.diags(m), bsolve=lambda x: x/m)
    rng = np.random.default_rng(0)
    with pytest.warns(RuntimeWarning, match="the density of states is approximate"):
        P.inv_sqrt
    parts = [abs(random_start(P, rng)[0][1]) * 1e-10 for _ in range(50)]
    assert np.median(parts) > 1e-6


def test_projection_when_divide_and_conquer_fails(monkeypatch):
    eigh = la.eigh

    def fail(*args, driver=None, **options):
        if driver is None:
            raise np.linalg.LinAlgError
        return eigh(*args, driver=driver, **options)

    monkeypatch.setattr(_solvers.sla, "eigh", fail)
    A = np.diag([1., 2., 2., 3.])
    lam, Z, R = _solvers.project(_operators.OperatorPencil(A), A, np.eye(4), np.eye(4), np.eye(4))
    np.testing.assert_allclose(lam, [1., 2., 2., 3.])
    assert np.max(np.abs(R)) < 1e-14


@pytest.mark.parametrize("interval,nslices,count", [((5., 6.), 1, 120), ((4., 6.), 3, 165)])
def test_psi_goes_on_while_the_slice_is_empty(interval, nslices, count):
    """Before the filter has worked no Ritz value may be inside, although 6 has 120 copies."""
    A = sp.csr_matrix(sum(sp.kron(sp.kron(sp.eye(2**i), [[1., -1.], [-1., 1.]]), sp.eye(2**(9 - i)))
                          for i in range(10)))
    r = eigen.evsl(A, None, *interval, nslices=nslices, method="PSI")
    assert len(r.eigenvalues) == count
    np.testing.assert_allclose(r.eigenvalues, np.round(r.eigenvalues), atol=1e-9)


@pytest.mark.parametrize("huge", [1e6, 1e10, 1e12, 1e14])
def test_interval_narrower_than_the_rounding_errors(huge):
    d = np.random.default_rng(3).uniform(-1, 1, 150)
    inside = np.sort(d[1:][np.abs(d[1:]) <= .5])
    d[0] = huge
    if huge <= 1e10:
        r = eigen.evsl(sp.diags(d), None, -.5, .5, max_deg=1000)
        np.testing.assert_allclose(r.eigenvalues, inside, atol=1e-6)
    else:
        with pytest.warns(RuntimeWarning, match="rounding errors do not show"):
            r = eigen.evsl(sp.diags(d), None, -.5, .5, max_deg=1000)
        assert not any(rec.converged for rec in r.info["slice_results"])


@pytest.mark.parametrize("condition", [1e4, 1e7, 1e9])
def test_psi_with_an_ill_conditioned_mass(condition):
    """Solves with M leave errors in the residuals that a limit of 1e-10 does not allow."""
    rng = np.random.default_rng(0)
    c = 1 - 2 / condition
    blocks, wanted = [], []
    for _ in range(40):
        G = rng.standard_normal((2, 2))
        L = np.array([[1., 0.], [c, np.sqrt((1 - c) * (1 + c))]])
        blocks.append(L @ (G + G.T) @ L.T)
        wanted.extend(la.eigvalsh(G + G.T))
    A, M = (sp.csr_matrix(la.block_diag(*x)) for x in (blocks, [[[1., c], [c, 1.]]] * 40))
    wanted = np.sort(wanted)
    r = eigen.evsl(A, M, -1., 1.5, method="PSI")
    assert all(rec.converged for rec in r.info["slice_results"])
    np.testing.assert_allclose(r.eigenvalues, between(wanted, -1., 1.5), atol=1e-14 * condition + 1e-10)


def test_filter_values_in_blocks():
    mu = np.random.default_rng(0).standard_normal(3000)
    t = np.random.default_rng(1).uniform(-1, 1, (3, 1000))
    whole = np.cos(np.multiply.outer(np.arccos(t), np.arange(3000))) @ mu
    np.testing.assert_allclose(cheb_eval(mu, t), whole, atol=1e-11)


@pytest.mark.parametrize("method", METHODS)
def test_an_end_on_an_eigenvalue_and_many_seeds(method):
    # The Ritz value of a slice has larger errors than the quotient of its vector.
    rng, w = np.random.default_rng(0), np.arange(1., 21.)
    for cond in (1e10, 1e11, 1e12):
        L = np.linalg.qr(rng.standard_normal((20, 20)))[0] * np.sqrt(np.geomspace(1./cond, 1., 20))
        A, M = (L*w) @ L.T, L @ L.T
        A, M = .5*(A + A.T), .5*(M + M.T)
        for seed in range(15):
            r = solve(A, M, 6., 12., method, seed=seed)
            np.testing.assert_allclose(r.eigenvalues, np.arange(6., 13.), atol=1e-2)
            # Values outside by more than the rounding errors are not returned.
            r = solve(A, M, 6.01, 11.99, method, seed=seed)
            np.testing.assert_allclose(r.eigenvalues, np.arange(7., 12.), atol=1e-2)


@pytest.mark.parametrize("method", METHODS)
def test_an_ill_conditioned_block_does_not_loosen_the_others(method):
    block = np.array([[1., 1. - 2.**-32], [1. - 2.**-32, 1.]])
    A = la.block_diag(block, np.diag(np.arange(1., 101.)))
    M = la.block_diag(block, np.eye(100))
    for seed in range(12):
        r = solve(A, M, 48. - 1e-9, 52. + 1e-9, method, tol=.003, seed=seed)
        np.testing.assert_allclose(r.eigenvalues, np.arange(48., 53.), atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_a_large_eigenvalue_and_an_ill_conditioned_block(method):
    # Neither makes the other values uncertain.
    block = np.array([[1., 1. - 2.**-32], [1. - 2.**-32, 1.]])
    A, M = la.block_diag(0., 3.*block, 1000.), la.block_diag(1., block, 1.)
    r = solve(A, M, 0., 2.998, method)
    np.testing.assert_allclose(r.eigenvalues, [0.], atol=1e-12)


def test_the_last_step_keeps_to_the_interval():
    A = np.diag([1., 1.1])
    u = np.array([1., 1e-3]) / np.sqrt(1. + 1e-6)
    X = np.c_[[1., 0.], u]
    lam = np.array([1., u @ A @ u])
    res = np.linalg.norm(A @ X - X*lam, axis=0)
    lam, _, _ = orthonormalize(_operators.OperatorPencil(A), A, None, lam, X, res, 1e-3, a=.95, b=1.09999999)
    np.testing.assert_allclose(lam, [1.])


def test_wide_bounds_and_few_iterations():
    r = eigen.evsl(np.diag(np.arange(8.)), a=3.5, b=4.5, method="PSI", bounds=(0., 1e14),
                   max_deg=30, dos_deg=2, dos_nvec=1, max_its=10)
    np.testing.assert_allclose(r.eigenvalues, [4.])


def test_a_pair_lost_in_the_last_step_is_reported():
    A = np.diag([1., 1.0002, 1.2])
    u = np.array([1., .3, 0.])/np.sqrt(1.09)
    records = [eigen.SliceResult((1., 1.1), np.ones(1), np.zeros(1), 1, 1, 1, True),
               eigen.SliceResult((1.1, 1.3), np.ones(1), np.zeros(1), 1, 1, 1, True)]
    X = np.c_[u, u]
    lam, _, _ = orthonormalize(_operators.OperatorPencil(A), A, None, np.full(2, u @ A @ u), X, np.full(2, 1e-4), 1e-5, records)
    assert len(lam) == 0 and [r.converged for r in records] == [False, True]


@pytest.mark.parametrize("method", METHODS)
def test_bounds_that_are_far_too_wide(method):
    for M in (None, sp.identity(3)):
        for top in (1e8, 1e16, 1e30):
            r = solve(sp.diags([0., 1., 2.]), M, .5, 1.5, method, bounds=(0., top))
            np.testing.assert_allclose(r.eigenvalues, [1.])


@pytest.mark.parametrize("method", METHODS)
def test_an_operator_and_an_ill_conditioned_mass(method):
    d = 2.**-13
    M = np.array([[1. + d, 1. - d], [1. - d, 1. + d]])
    for A in (M + 1., aslinearoperator(M + 1.)):
        r = solve(A, M, 1. - 2.**-43, 1.5, method)
        np.testing.assert_allclose(r.eigenvalues, [1.])


@pytest.mark.parametrize("b", [1.001, 1.001001])
def test_almost_parallel_vectors_and_an_end_on_an_eigenvalue(b):
    A = np.diag([1., 1.001])
    u = np.array([1., .0006])
    u /= np.linalg.norm(u)
    X = np.c_[[1., 0.], u]
    lam = np.diag(X.T @ A @ X)
    res = np.linalg.norm(A @ X - X*lam, axis=0)
    lam, _, _ = orthonormalize(_operators.OperatorPencil(A), A, None, lam, X, res, 2e-6, a=.9, b=b)
    np.testing.assert_allclose(lam, [1., 1.001])
