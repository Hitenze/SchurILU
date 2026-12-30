"""Narrow spectra far from zero and many equal eigenvalues with several processes."""

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI  # noqa: E402

from schurilu.eigen.mpi import evsl  # noqa: E402

METHODS = ("PLanN", "PLanR", "PSI")


@pytest.mark.parametrize("ngroups", [1, MPI.COMM_WORLD.size])
@pytest.mark.parametrize("method", METHODS)
def test_narrow_spectrum_far_from_zero(method, ngroups):
    rng = np.random.default_rng(1)
    w = np.sort(rng.random(80))
    Q = np.linalg.qr(rng.standard_normal((80, 80)))[0]
    offset = 1e8
    A = (Q * w) @ Q.T
    A = sp.csr_matrix(MPI.COMM_WORLD.bcast(.5 * (A + A.T) + offset * np.eye(80), root=0))
    r = evsl(A, None, offset + .5*(w[29] + w[30]), offset + .5*(w[49] + w[50]), method,
             nslices=ngroups, ngroups=ngroups)
    assert r.info["tol"] < .02 and all(s.converged for s in r.info["slice_results"])
    assert len(r) == 20 and np.all(r.residuals < r.info["tol"])
    np.testing.assert_allclose(r.eigenvalues - offset, w[30:50], atol=2e-7)


@pytest.mark.parametrize("method", METHODS)
def test_many_copies_and_nothing_else(method):
    d = np.r_[np.zeros(20), np.random.default_rng(1).uniform(.001, 1., 80)]
    r = evsl(sp.diags(d).tocsr(), None, -1e-6, 1e-6, method)
    assert len(r) == 20 and r.info["slice_results"][0].converged
    np.testing.assert_allclose(r.eigenvalues, np.zeros(20), atol=1e-10)
