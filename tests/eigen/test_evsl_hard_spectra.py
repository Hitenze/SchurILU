"""Narrow spectra far from zero, many equal eigenvalues, filters of high degree."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen
from schurilu.eigen._evsl._filter import find_pol
from schurilu.eigen._evsl.solver import drop_copies

METHODS = ("PLanN", "PLanR", "PSI")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("offset", [1e4, -1e8, 1e10])
def test_narrow_spectrum_far_from_zero(method, offset):
    # A residual limit relative to the ends of the interval exceeds the whole spectrum.
    for seed in range(3):
        rng = np.random.default_rng(seed)
        w = np.sort(rng.random(80))
        Q = np.linalg.qr(rng.standard_normal((80, 80)))[0]
        A = (Q * w) @ Q.T
        A = .5 * (A + A.T) + offset * np.eye(80)
        r = eigen.evsl(sp.csr_matrix(A), None, offset + .5*(w[29] + w[30]),
                       offset + .5*(w[49] + w[50]), method, seed=seed)
        assert r.info["tol"] < .02
        assert len(r) == 20 and r.info["slice_results"][0].converged
        np.testing.assert_allclose(r.eigenvalues - offset, w[30:50], atol=1e-15*abs(offset) + 1e-7)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("gap, half", [(.05, 1e-4), (.001, 1e-6)])
def test_many_copies_and_nothing_else(method, gap, half):
    d = np.r_[np.zeros(20), np.random.default_rng(1).uniform(gap, 1., 80)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = eigen.evsl(sp.diags(d), None, -half, half, method)
    np.testing.assert_allclose(r.eigenvalues, np.zeros(20), atol=1e-10)
    assert method != "PSI" or r.info["slice_results"][0].matvecs < 10


@pytest.mark.parametrize("a, b", [(0., .01), (.3, .31), (.98, 1.)])
def test_filter_degree_is_minimal(a, b):
    f = find_pol(a, b, 0., 1.)
    ends = np.array([a, b])[[a > 0., b < 1.]]
    assert np.all(f(ends) >= f.bar - 1e-12)
    if 0. < a and b < 1.:
        shorter = find_pol(a, b, 0., 1., deg=f.deg - 1)
        assert max(shorter(ends)) > max(f(ends))


def solve(*args, **options):
    """A solve and whether it warned that eigenvalues can be missing."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = eigen.evsl(*args, **options)
    return r, any("before convergence" in str(w.message) for w in seen)


def grid(n):
    off = -np.ones(n - 1)
    return sp.kronsum(*2*[sp.diags([off, np.full(n, 2.), off], [-1, 0, 1])]).tocsr()


@pytest.mark.parametrize("method", METHODS + ("RLanN", "RLanR"))
def test_a_wide_spectrum_hides_no_eigenvalue(method):
    for seed in range(3):
        rng = np.random.default_rng(seed)
        d = np.zeros(144)
        d[rng.choice(144, 4, False)] = 1e4*np.array([1., .7, -.6, -1.])
        A = (grid(12) + sp.diags(d)).tocsr()
        w = np.linalg.eigvalsh(A.toarray())
        i = 40 + 20*seed
        r, warned = solve(A, None, .5*(w[i-1] + w[i]), .5*(w[i+4] + w[i+5]), method, seed=seed,
                          max_deg=200)
        assert not warned
        np.testing.assert_allclose(r.eigenvalues, w[i:i+5], atol=1e-7)


@pytest.mark.parametrize("method", METHODS + ("RLanN", "RLanR"))
def test_an_eigenvalue_next_to_a_dense_band(method):
    rng = np.random.default_rng(4)
    w = np.sort(np.r_[.49*rng.random(150), .52 + .01*rng.random(448), 1., .52 - 6e-6])
    r, warned = solve(sp.diags(w), None, .5, .52, method)
    assert len(r) == 1 or warned and method[0] == "R"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("options", [dict(max_deg=20), dict(filter_deg=5)])
def test_low_degrees_miss_nothing_silently(method, options):
    for seed in range(3):
        w = np.sort(np.random.default_rng(seed).random(500))
        r, warned = solve(sp.diags(w), None, .5*(w[199] + w[200]), .5*(w[202] + w[203]), method,
                          seed=seed, **options)
        assert len(r) == 3 or warned


@pytest.mark.parametrize("method", ("PLanN", "RLanR"))
def test_a_start_vector_without_the_wanted_part(method):
    # Only a random start vector can show that nothing is left.
    d = np.arange(60.)
    v0 = np.ones(60)
    v0[20:23] = 0.
    r, warned = solve(sp.diags(d), None, 19.5, 22.5, method, v0=v0)
    assert not warned
    np.testing.assert_allclose(r.eigenvalues, [20., 21., 22.], atol=1e-8)


@pytest.mark.parametrize("method", METHODS + ("RLanN", "RLanR"))
def test_far_ends_of_the_interval(method):
    A = grid(9)
    w = np.linalg.eigvalsh(A.toarray())
    for a, b in ((-1e14, 1.), (-1e300, 1.), (7., 1e14), (7., 1e300)):
        r, warned = solve(A, None, a, b, method, 2)
        assert not warned
        np.testing.assert_allclose(r.eigenvalues, w[(w >= a) & (w <= b)], atol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_bounds_must_enclose_the_spectrum(method):
    with pytest.raises(ValueError, match="do not enclose the spectrum"):
        eigen.evsl(grid(12), None, .4, 1., method, bounds=(0., 5.), dos="lanczos")


def test_copies_with_a_large_tolerance_are_merged():
    A = np.diag([1., 1.1, 1.2])
    u = np.array([1., 1e-3, 0.])/np.sqrt(1. + 1e-6)
    X = np.c_[np.eye(3)[:, 0], u, np.eye(3)[:, 2]]
    lam, X, res = drop_copies(A, None, np.array([1., u @ A @ u, 1.2]), X, np.full(3, 1e-4), 1e-3)
    np.testing.assert_allclose(lam, [1., 1.2], atol=1e-6)
    np.testing.assert_allclose(X.T @ X, np.eye(2), atol=1e-14)
    assert np.all(res < 1e-3)


@pytest.mark.parametrize("mass", [None, 1e4])
def test_no_eigenvalue_is_lost_between_slices(mass):
    # The error that tol allows can move an eigenvalue across a cut.
    for seed in (11, 25):
        w = np.sort(np.random.default_rng(seed).random(100))
        a, b = .5*(w[19] + w[20]), .5*(w[79] + w[80])
        A, M = sp.diags(w), None
        if mass:
            A, M = mass*A, mass*sp.identity(100, format="csr")
        r, warned = solve(A, M, a, b, "PSI", 30, seed=seed, tol=1e-2*np.sqrt(mass or 1.))
        assert len(r) == 60 and not warned
