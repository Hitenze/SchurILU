# SPDX-License-Identifier: LGPL-2.1-only
"""Row-only spectral tools and probe reproducibility across ownerships."""

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator

pytest.importorskip("mpi4py")
from mpi4py import MPI


def _diag(layout, d):
    local = layout.local(d)
    return RowOperator(layout, lambda x: local * x)


@pytest.mark.parametrize("method", ["kpm", "lanczos"])
def test_dos_independent_of_layout(method, monkeypatch):
    comm = MPI.COMM_WORLD
    # An empty owner at rank zero, except on a single process.
    rows = (17 if comm.size == 1 else 0) if comm.rank == 0 else (3 + comm.rank)
    layout = RowLayout.from_local_size(rows)
    n = layout.n
    w = np.linspace(-1, 2, n)
    d = np.linspace(.7, 1.6, n)
    options = dict(method=method, bounds=(-1.1, 2.1), seed=12, nvec=6, deg=20, msteps=8)
    full = eigen.mpi.spectral_density(sp.diags(d * w) if not comm.rank else None,
                                      sp.diags(d) if not comm.rank else None, **options)

    def forbidden(*args):
        pytest.fail("the solver collected global rows")

    monkeypatch.setattr(RowLayout, "gather", forbidden)
    monkeypatch.setattr(RowLayout, "allgather", forbidden)
    local = layout.local(d)
    work = np.empty(layout.nloc)
    A, M = _diag(layout, w * d), _diag(layout, d)
    result = eigen.mpi.spectral_density(A, M, bsolve=lambda x: np.divide(x, local, out=work),
                                        bsqrt=lambda x: np.divide(x, np.sqrt(local), out=work),
                                        **options)
    assert full.info["bsolve"] == "lu"
    assert result.info["seed"] == 12 and result.info["bsolve"] == "user"
    assert result.info["nprocs"] == comm.size and result.info["row_distributed"]
    np.testing.assert_allclose(result.y, full.y, atol=2e-10)
    assert result.count_stderr(.2, 1.6) == pytest.approx(full.count_stderr(.2, 1.6), abs=1e-10)
    assert result.count_stderr(.2, 1.6) > 0
    cuts = eigen.mpi.slice_spectrum(result, -1., 2., 3)
    assert cuts[0] == -1 and cuts[-1] == 2 and np.all(np.diff(cuts) > 0)
    standard = eigen.mpi.eigenvalue_count(_diag(layout, w), a=.2, b=1.6, **options)
    assert result.count(.2, 1.6) == pytest.approx(standard)


def test_mass_polynomials_and_point():
    layout = RowLayout.from_global_size(11)
    d = np.linspace(.7, 1.5, layout.n)
    M = _diag(layout, d)
    A = _diag(layout, d * np.arange(layout.n))
    lo, hi = eigen.mpi.spectrum_bounds(A, M, bsolve="poly", seed=7)
    np.testing.assert_allclose([lo, hi], [0, 10], atol=1e-9)
    result = eigen.mpi.spectral_density(A, M, nvec=3, msteps=6, bounds=(-1., 11.))
    assert 1 <= result.info["bsqrt_deg"] <= 200
    assert result.info["bsolve_err"] < 1e-12
    assert result.info["mass_bound_matvecs"] > 0
    point = eigen.mpi.spectral_density(RowOperator(layout, lambda x: 2*x))
    assert point.count(1., 3.) == layout.n
    assert point.count_stderr(1., 3.) == 0.


@pytest.mark.parametrize("n", [40, 200])
@pytest.mark.parametrize("explicit", [False, True])
def test_offsets_and_point_spectra(n, explicit):
    layout = RowLayout.from_global_size(n)
    d = np.logspace(-6, 0, n)

    def matrix(x):
        if explicit:
            return sp.diags(x) if not layout.rank else None
        return _diag(layout, x)

    w = 1e8 + np.random.default_rng(3).random(n)
    lo, hi = eigen.mpi.spectrum_bounds(matrix(w))
    assert w.min() - 1e-5 <= lo <= w.min() + 1e-7 and w.max() - 1e-7 <= hi <= w.max() + 1e-5
    M = matrix(d)
    options = {} if explicit else dict(bsolve=lambda x: x / layout.local(d),
                                       bsqrt=lambda x: x / np.sqrt(layout.local(d)))
    for method in ("kpm", "lanczos"):
        for bounds in (None, (3., 3.)):
            assert eigen.mpi.eigenvalue_count(matrix(3*d), M, 2., 4., method=method,
                                              bounds=bounds, **options) == n
    with pytest.raises(ValueError, match="do not enclose"):
        eigen.mpi.spectral_density(matrix(d*np.linspace(0, 2, n)), M, method="kpm",
                                   bounds=(0., 1.9), **options)


def test_inexact_mass_callback():
    n = 240
    layout = RowLayout.from_global_size(n)
    rng = np.random.default_rng(5)
    d, w = np.linspace(1., 3., n), 100. + 12.*np.linspace(0., 1., n)
    A, M, error = _diag(layout, d*w), _diag(layout, d), layout.local(rng.uniform(-1., 1., n))

    def solve(size):
        return dict(bsolve=lambda x: x*(1. + size*error)/layout.local(d))

    lo, hi = eigen.mpi.spectrum_bounds(A, M, **solve(1e-3))
    assert 99. < lo <= w[0] and w[-1] <= hi < 113.
    q = eigen.mpi.spectral_density(A, M, nvec=3, **solve(.2))
    assert q.count(0., 300.) == n
    with pytest.raises(ValueError, match="hide"):
        q.count(103., 109.)
    with pytest.raises(ValueError, match="bsolve does not apply"):
        eigen.mpi.spectrum_bounds(A, M, bsolve=lambda x: 3*x)


@pytest.mark.parametrize("method", ["kpm", "lanczos"])
def test_repeated_eigenvalues_at_the_ends(method):
    layout = RowLayout.from_global_size(600)
    w = np.r_[np.zeros(200), np.random.default_rng(3).random(300), np.ones(100)]
    q = eigen.mpi.spectral_density(_diag(layout, w), method=method, seed=2, sigma=1e-3)
    assert abs(q.count(0., .5) - np.sum(w <= .5)) < 5*q.count_stderr(0., .5) + 3
    assert abs(q.count(.5, 1.) - np.sum(w >= .5)) < 5*q.count_stderr(.5, 1.) + 3
    assert q.info["bounds"][0] <= 0. and 1. <= q.info["bounds"][1]


def test_mass_callbacks_that_are_wrong_in_light_directions():
    n = 300
    layout = RowLayout.from_global_size(n)
    d, w = np.geomspace(1e-6, 1., n), 1. + np.random.default_rng(4).random(n)
    A, M = _diag(layout, d*w), _diag(layout, d)
    for eps in (1e-7, 3e-7):
        lo, hi = eigen.mpi.spectrum_bounds(A, M, bsolve=lambda x: x/(layout.local(d) + eps))
        assert lo <= w.min() and w.max() <= hi
    with pytest.raises(ValueError, match="bsolve does not apply"):
        eigen.mpi.spectrum_bounds(A, M, bsolve=lambda x: x/(layout.local(d) + 1e-5))
    for wrong in (lambda x: x, lambda x: x/layout.local(d)):
        with pytest.raises(ValueError, match="bsqrt"):
            eigen.mpi.spectral_density(A, M, bsolve=lambda x: x/layout.local(d), bsqrt=wrong)


def test_collective_mass_errors():
    layout = RowLayout.from_global_size(12)
    d = np.arange(1., 13.)
    A, M = _diag(layout, d), _diag(layout, d[::-1])
    with pytest.raises(ValueError, match="lu"):
        eigen.mpi.spectrum_bounds(A, M, bsolve="lu")
    with pytest.raises((ValueError, RuntimeError), match="bsolve_deg"):
        eigen.mpi.spectrum_bounds(A, M, bsolve_deg=1)
    with pytest.raises(ValueError, match="positive definite"):
        eigen.mpi.spectrum_bounds(A, _diag(layout, d - 2))
    with pytest.raises(ValueError, match="finite"):
        eigen.mpi.spectrum_bounds(A, M, bsolve=lambda x: x if layout.rank else x * np.nan)
    with pytest.raises(ValueError, match="positive definite"):
        eigen.mpi.spectral_density(A, _diag(layout, d - 2.5), method="kpm", bounds=(-99., 99.),
                                   bsolve=lambda x: x / layout.local(d - 2.5))
    with pytest.raises(ValueError, match="bsqrt"):
        eigen.mpi.spectral_density(A, M, bounds=(0, 20), bsqrt=lambda x: x * 0)
    with pytest.raises(ValueError, match="msteps"):
        eigen.mpi.spectral_density(A, msteps=1 if layout.rank else 0)
