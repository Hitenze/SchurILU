# SPDX-License-Identifier: LGPL-2.1-only
"""EVSL against dense reference eigenvalues on self-made problems."""

import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import pytest

import schurilu.eigen as ae
from schurilu.eigen import evsl_tools as et
from ._problems import fem_2d, laplacian, random_pencil, reference

METHODS = ["PLanN", "PLanR", "PSI", "RLanN", "RLanR"]


def _check(A, M, r, a, b, rtol=1e-10):
    w = reference(A, M)
    ref = w[(w >= a) & (w <= b)]
    assert len(r.eigenvalues) == len(ref)
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=rtol)
    V = r.eigenvectors
    Mv = V if M is None else M @ V
    R = A @ V - Mv * r.eigenvalues
    np.testing.assert_allclose(np.linalg.norm(R, axis=0), r.residuals, rtol=1e-6, atol=1e-12)
    assert np.all(r.residuals <= 1e-6 * np.maximum(1.0, np.abs(r.eigenvalues)))
    np.testing.assert_allclose(V.T @ Mv, np.eye(len(ref)), atol=1e-8)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("nslices", [1, 3])
def test_standard_laplacian(method, nslices):
    A = laplacian(30, 30)
    r = ae.evsl(A, a=0.4, b=1.0, method=method, nslices=nslices)
    _check(A, None, r, 0.4, 1.0)
    assert len(r.info["slices"]) == nslices + 1


@pytest.mark.parametrize("method", METHODS)
def test_generalized_fem(method):
    K, M = fem_2d(25, 20)
    r = ae.evsl(K, M, a=100.0, b=600.0, method=method, nslices=2)
    _check(K, M, r, 100.0, 600.0)


@pytest.mark.parametrize("method", ["PLanN", "RLanR"])
def test_interval_at_the_ends_of_the_spectrum(method):
    A, M = random_pencil(20, 20, seed=5)
    w = reference(A, M)
    for a, b in ((w[0] - 1.0, 0.5 * (w[7] + w[8])), (0.5 * (w[-9] + w[-10]), w[-1] + 1.0)):
        r = ae.evsl(A, M, a=a, b=b, method=method)
        _check(A, M, r, a, b)


def test_empty_interval_and_aliases():
    A = laplacian(10, 10)
    r = ae.evsl(A, a=20.0, b=30.0)
    assert len(r.eigenvalues) == 0
    r1 = ae.evsl(A, a=1.0, b=2.0, method="nr")
    r2 = ae.evsl(A, a=1.0, b=2.0, method="plann")
    np.testing.assert_allclose(r1.eigenvalues, r2.eigenvalues)


def test_bounds_dos_and_slices():
    A = laplacian(25, 25)
    w = reference(A)
    p = et.Pencil(A)
    lmin, lmax = et.lanczos_bounds(p)
    assert lmin <= w[0] + 1e-10 and lmax >= w[-1] - 1e-10
    assert lmax - lmin < 1.01 * (w[-1] - w[0])
    true = np.sum((w >= 1.0) & (w <= 3.0))
    for dos in (et.kpm_dos(p, lmin, lmax), et.lanczos_dos(p, lmin, lmax)):
        assert abs(dos.count(1.0, 3.0) - true) < 0.15 * true
        s = et.slice_interval(dos, 1.0, 3.0, 4, 400)
        assert s[0] == 1.0 and s[-1] == 3.0 and np.all(np.diff(s) > 0)
        counts = [np.sum((w >= s[i]) & (w < s[i + 1])) for i in range(4)]
        assert max(counts) - min(counts) < 0.3 * true


def test_generalized_lanczos_dos_counts():
    K, M = fem_2d(20, 20)
    w = reference(K, M)
    p = et.Pencil(K, M)
    lmin, lmax = et.lanczos_bounds(p)
    true = np.sum((w >= 100) & (w <= 900))
    dos = et.lanczos_dos(p, lmin, lmax, nvec=30)
    assert abs(dos.count(100, 900) - true) < 0.25 * true


def test_polynomial_filter_shape():
    for a, b in ((0.3, 0.5), (0.0, 0.2), (0.9, 1.0), (0.45, 0.46)):
        f = et.find_pol(a, b, 0.0, 1.0)
        x = np.linspace(0, 1, 4001)
        v = f(x)
        inside = (x >= a) & (x <= b)
        assert v[inside].min() >= f.bar - 1e-12
        assert v.max() == pytest.approx(1.0, abs=1e-3)
        far = (x < a - 0.05) | (x > b + 0.05)
        assert v[far].max() < f.bar


def test_rational_filter_values():
    r = et.RatFilter(0.3, 0.5)
    np.testing.assert_allclose(r(np.array([0.3, 0.4, 0.5])), [0.5, 1.0, 0.5])
    assert r(np.array([0.1]))[0] < 0.1
    A = laplacian(12, 12)
    p = et.Pencil(A)
    x = np.random.default_rng(0).standard_normal(144)
    w, U = np.linalg.eigh(A.toarray())
    np.testing.assert_allclose(r.apply(p, x), U @ (r(w) * (U.T @ x)), atol=1e-10)


@pytest.mark.parametrize("method", ae.evsl_tools.METHODS)
def test_repeated_eigenvalues_all_found(method):
    # 3D Laplacian on a cube: eigenvalues of multiplicity 3, 6 and more.
    A = laplacian(9, 9, 9)
    w = sla.eigh(A.toarray(), eigvals_only=True)
    u = np.unique(np.round(w, 9))
    a, b = 0.5 * (u[40] + u[41]), 0.5 * (u[48] + u[49])
    ref = w[(w >= a) & (w <= b)]
    r = ae.evsl(A, a=a, b=b, method=method, nslices=2)
    assert len(r.eigenvalues) == len(ref)
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=1e-9)


def test_wide_end_slice_low_degree_filter():
    # The first slice touches the bottom of the spectrum and gets a degree-3
    # filter; subspace iteration alone stalls there, the check pass completes it.
    A = laplacian(30, 17)
    w = sla.eigh(A.toarray(), eigvals_only=True)
    a, b = w[0] - 1e-3, 0.5 * (w[244] + w[245])
    ref = w[(w >= a) & (w <= b)]
    r = ae.evsl(A, a=a, b=b, method="PSI", nslices=3)
    assert len(r.eigenvalues) == len(ref)
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=1e-9)


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "RLanN"])
def test_eigenvalues_on_the_interval_ends_are_kept(method):
    # a and b are eigenvalues themselves; both must be returned.
    A = laplacian(25, 21)
    w = sla.eigh(A.toarray(), eigvals_only=True)
    a, b = w[100], w[139]
    r = ae.evsl(A, a=a, b=b, method=method, nslices=2)
    assert len(r.eigenvalues) == 40
    np.testing.assert_allclose(r.eigenvalues, w[100:140], rtol=1e-10)
    K, M = fem_2d(20, 18)
    wg = sla.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    r = ae.evsl(K, M, a=wg[50], b=wg[79], method=method, nslices=2)
    assert len(r.eigenvalues) == 30
    np.testing.assert_allclose(r.eigenvalues, wg[50:80], rtol=1e-10)


def test_filter_stays_above_bar_near_spectrum_end():
    # A slice just above the bottom of the spectrum (as in EVSL's NM1 example):
    # the filter must be at least ``bar`` everywhere on the slice.
    lmin, lmax = 0.0, 0.0325
    a, b = 3.9e-7, 2.06e-5
    f = et.find_pol(a, b, lmin, lmax, damping=2, thresh_int=0.8, thresh_ext=0.2)
    x = np.linspace(a, b, 5001)
    assert np.min(f(x)) >= f.bar - 1e-12
    assert f(np.array([lmax]))[0] < f.bar


@pytest.mark.parametrize("method", ["PLanN", "PLanR"])
def test_tight_cluster_near_spectrum_end(method):
    # Spectrum [0, 1] with a few (near) zero eigenvalues, tight clusters just
    # above them and a wanted interval close to the bottom.
    rng = np.random.default_rng(3)
    vals = np.concatenate([np.zeros(3), 1e-13 * rng.random(3),
                           1e-3 * (0.3 + 1e-6 * rng.random(3)),      # cluster of 3
                           1e-3 * (0.31 + 1e-6 * rng.random(5)),     # cluster of 5
                           1e-3 * np.linspace(0.05, 1.2, 30),
                           np.linspace(1.3e-3, 1.0, 1400)])
    A = sp.diags(vals).tocsr()
    a, b = 1.2e-5, 1.2e-3
    ref = np.sort(vals[(vals >= a) & (vals <= b)])
    r = ae.evsl(A, a=a, b=b, method=method, nslices=2)
    assert len(r.eigenvalues) == len(ref)
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=1e-8)


def test_weak_end_filter_reports_converged():
    # A wide slice at the top of the spectrum gets a degree-4 filter; the
    # trace test then never settles although every eigenvalue is found. The
    # check pass sees nothing left in the slice, so no warning is raised.
    K, M = random_pencil(20, 20, 5)
    w = sla.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    a, b = 7.6064, 10.648
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = ae.evsl(K, M, a=a, b=b, method="PLanN", nslices=1)
    np.testing.assert_allclose(r.eigenvalues, w[(w >= a) & (w <= b)], rtol=1e-9)


@pytest.mark.parametrize("method", ["PLanN", "PSI"])
def test_end_slice_filter_is_monotone_and_complete(method):
    # The filter must retain the eigenvalue nearest the inner slice boundary.
    K, M = random_pencil(20, 20, 5)
    w = sla.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    f = et.find_pol(7.6064, 10.648, w[0], w[-1], damping=0, thresh_int=0.5, thresh_ext=0.2)
    x = np.linspace(7.6064, w[-1], 2001)
    assert np.all(np.diff(f(x)) >= -1e-12) and f.bar > 0
    r = ae.evsl(K, M, a=7.6064, b=10.648, method=method, nslices=1)
    np.testing.assert_allclose(r.eigenvalues, w[w >= 7.6064], rtol=1e-9)
