# SPDX-License-Identifier: LGPL-2.1-only
"""Eigenvalues on the ends of an interval and spectra of (almost) one point."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen
from schurilu.eigen._evsl.solver import cut_slices, spectral_range

METHODS = ["PLanN", "PLanR", "PSI", "RLanN", "RLanR"]


def rotated(d, seed=5):
    Q = np.linalg.qr(np.random.default_rng(seed).standard_normal((len(d), len(d))))[0]
    A = (Q * d) @ Q.T
    return .5 * (A + A.T)


def pencil(d, generalized, rotate):
    A = rotated(d) if rotate else np.diag(d)
    if not generalized:
        return sp.csr_matrix(A), None
    s = np.sqrt(np.linspace(1., 2., len(d)))
    return sp.csr_matrix(A * np.outer(s, s)), sp.diags(s ** 2).tocsr()


@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("nslices", [1, 4])
@pytest.mark.parametrize("method", METHODS)
def test_one_point_spectrum(method, nslices, hermitian):
    n = 9
    for k, c in enumerate((1., 3., -2., 1e5, 0.)):
        A, M = pencil(np.full(n, c), k % 2 == 1, k % 3 == 1)
        s = abs(c) or 1.
        intervals = (c, c + s), (c - s, c), (c - s, c + s), (c, c + 1e12 * s)
        for a, b in (intervals[k % 4], intervals[(k + 1) % 4]):
            r = eigen.evsl(A, M, a, b, method, nslices, hermitian=hermitian)
            assert len(r) == n, (c, a, b)
            np.testing.assert_allclose(r.eigenvalues, c, atol=1e-10 * s)
            assert r.info["slices"][0] == a and r.info["slices"][-1] == b
        assert len(eigen.evsl(A, M, c + .5 * s, c + s, method, nslices, hermitian=hermitian)) == 0


@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_narrow_spectrum(method, hermitian):
    n = 10
    for k, width in enumerate((1e-6, 1e-8, 1e-9)):
        d = 1. + width * np.arange(n) / (n - 1)
        A, M = pencil(d, k % 2 == 1, True)
        for nslices in (1, 3):
            r = eigen.evsl(A, M, d[0], d[-1], method, nslices, hermitian=hermitian)
            assert len(r) == n
            np.testing.assert_allclose(r.eigenvalues, d, rtol=0, atol=1e-12)
            r = eigen.evsl(A, M, .5 * (d[2] + d[3]), 2., method, nslices, hermitian=hermitian)
            np.testing.assert_allclose(r.eigenvalues, d[3:], rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_eigenvalues_on_both_ends(method):
    # Eleven copies on the left end and a simple eigenvalue on the right one.
    d = np.r_[np.ones(11), 2., 5.]
    for hermitian in (False, True):
        for nslices in (1, 4):
            for A in (np.diag(d), rotated(d)):
                r = eigen.evsl(sp.csr_matrix(A), None, 1., 2., method, nslices,
                               hermitian=hermitian)
                np.testing.assert_allclose(r.eigenvalues, d[:12], atol=1e-10)


def test_schurcheb_zero_eigenvalue_on_the_end():
    # The error of a zero eigenvalue scales with the matrix, not with b.
    n = 300
    A = sp.diags([-np.ones(n - 1), np.r_[1., np.full(n - 2, 2.), 1.], -np.ones(n - 1)],
                 [-1, 0, 1], format="csr")
    w = np.sort(2. - 2. * np.cos(np.pi * np.arange(n) / n))
    for p in range(4):
        q = np.random.default_rng(p).permutation(n)
        r = eigen.schurcheb(A[q][:, q], a=0., b=w[5], neig=9, ndom=4)
        np.testing.assert_allclose(r.eigenvalues, w[:6], atol=1e-13)


def test_range_and_cuts():
    lo, hi = spectral_range(3., 3., 0., 1.)
    assert lo < 3. < hi and hi - lo < 1e-9
    assert spectral_range(-1., 1., 0., 1.) == (-1., 1.)
    lo, hi = spectral_range(0., 0., 0., 5.)
    assert lo < 0. < hi
    cuts = cut_slices(None, 1., 7., 3., 3. + 1e-10, 3, 100)
    np.testing.assert_array_equal(cuts, [1., 7., 7., 7.])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(eigen.evsl(3. * sp.identity(6, format="csr"), None, 2., 4., "RLanN", 4,
                              hermitian=True)) == 6


def penalty_problem():
    """Boundary rows fixed by a penalty of 1e12 leave decoupled segments of 19 points."""
    n = 100
    d = np.full(n, 2.)
    d[::20] += 1e12
    A = sp.diags([d, -np.ones(n-1), -np.ones(n-1)], [0, 1, -1]).tocsr()
    return A, 2. - 2.*np.cos(np.arange(1, 3)*np.pi/20)


@pytest.mark.parametrize("mass", [None, 1., 1e-3])
def test_large_entries_do_not_widen_the_interval(mass):
    A, (first, second) = penalty_problem()
    M = None if mass is None else mass*sp.eye(A.shape[0], format="csr")
    unit = 1. if mass is None else mass
    r = eigen.evsl(A, M, -.01/unit, .5*(first + second)/unit, method="RLanR")
    np.testing.assert_allclose(r.eigenvalues*unit, np.full(5, first), atol=.02, rtol=0.)


def test_large_entries_do_not_hide_small_eigenvalues_from_eigs():
    A, (first, _) = penalty_problem()
    for seed in range(3):
        r = eigen.eigs(A, 3, which="SR", seed=seed)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, first, atol=.02, rtol=0.)
