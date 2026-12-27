# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest

from schurilu import eigen


@pytest.mark.parametrize("dos", ["kpm", "lanczos"])
@pytest.mark.parametrize("hermitian", [False, True])
def test_interval_probe_error_matches_same_sampled_density(dos, hermitian):
    A = np.diag(np.arange(12, dtype=float))
    options = dict(hermitian=hermitian, seed=2, bounds=(-1., 12.))
    result = eigen.solve(A, (2., 7.), method="PLanR", dos=dos, dos_nvec=3,
                         dos_deg=7, **options)
    density = eigen.spectral_density(A, method=dos, nvec=3, deg=7, msteps=7,
                                     sigma=13 / 14, **options)
    info = result.info
    assert info["ecount"] == pytest.approx(density.count(2., 7.))
    assert info["ecount_stderr"] == pytest.approx(density.count_stderr(2., 7.))
    assert info["ecount_stderr"] > 0.
    assert (info["seed"], info["dos_nvec"], info["dos_deg"]) == (2, 3, 7)


def test_no_samples_one_sample_and_tiny_gaussian_width():
    A = np.diag(np.arange(6.))
    opts = dict(dos_deg=6, dos_nvec=1, bounds=(-.5, 5.5))
    r = eigen.solve(A, (-4., -1.), **opts)
    assert r.info["dos_nvec"] == 0 and r.info["ecount_stderr"] == 0.
    r = eigen.solve(A, (2., 4.), **opts)
    assert np.isnan(r.info["ecount_stderr"])
    d = eigen.spectral_density(A * 0., method="lanczos", nvec=2, msteps=5,
                                bounds=(-1e-164, 1e-164), sigma=2e-165)
    assert np.isfinite(d.y).all()
    assert d.count(-1e-163, 1e-163) == pytest.approx(6.)
