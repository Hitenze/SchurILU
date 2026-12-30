"""Narrow spectra far from zero and many equal eigenvalues with several processes."""

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI  # noqa: E402

from schurilu.distributed import RowLayout, RowOperator  # noqa: E402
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
    d = np.r_[np.zeros(20), np.random.default_rng(1).uniform(.05, 1., 80)]
    r = evsl(sp.diags(d).tocsr(), None, -1e-4, 1e-4, method)
    assert len(r) == 20 and r.info["slice_results"][0].converged
    np.testing.assert_allclose(r.eigenvalues, np.zeros(20), atol=1e-10)


@pytest.mark.parametrize("rows", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_nothing_is_missed_silently(method, rows):
    rng = np.random.default_rng(3)
    d = np.zeros(144)
    d[rng.choice(144, 4, False)] = 1e4*np.array([1., .7, -.6, -1.])
    off = -np.ones(11)
    A = (sp.kronsum(*2*[sp.diags([off, np.full(12, 2.), off], [-1, 0, 1])]) + sp.diags(d)).tocsr()
    w = np.linalg.eigvalsh(A.toarray())
    a, b = .5*(w[59] + w[60]), .5*(w[64] + w[65])
    layout = RowLayout.from_global_size(144)
    mine = w[layout.rows]
    B = RowOperator(layout, lambda x: (mine * x.T).T) if rows else A
    r = evsl(B, None, a, b, method, max_deg=200)
    assert all(s.converged for s in r.info["slice_results"])
    np.testing.assert_allclose(r.eigenvalues, w[60:65], atol=1e-7)
    r = evsl(B, None, -1e30, .5*(w[11] + w[12]), method, max_deg=200)
    assert len(r) == 12
