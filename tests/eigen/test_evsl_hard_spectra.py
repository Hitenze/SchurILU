"""Narrow spectra far from zero, many equal eigenvalues, filters of high degree."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen
from schurilu.eigen._evsl._filter import find_pol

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
