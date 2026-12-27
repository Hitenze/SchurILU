# SPDX-License-Identifier: LGPL-2.1-only
"""Parallel EVSL against dense reference eigenvalues and the sequential driver.

Run with any number of processes, for example::

    mpiexec -n 1 python -m pytest -q tests_mpi/test_evsl_mpi.py
    mpiexec -n 4 python -m pytest -q tests_mpi/test_evsl_mpi.py

Every process runs every test; all of them must reach the same asserts, so
the checks only use data that is identical on all processes.
"""

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI  # noqa: E402

import schurilu.eigen as ae  # noqa: E402
from schurilu.eigen.mpi import evsl as pevsl  # noqa: E402

from tests.eigen._problems import fem_2d, laplacian, random_pencil, reference  # noqa: E402

COMM = MPI.COMM_WORLD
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
    # the same answer on every process
    lam = COMM.allgather(r.eigenvalues)
    for other in lam:
        np.testing.assert_array_equal(other, r.eigenvalues)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("nslices", [1, 3])
def test_standard_laplacian(method, nslices):
    A = laplacian(30, 30)
    r = pevsl(A, a=0.4, b=1.0, method=method, nslices=nslices)
    _check(A, None, r, 0.4, 1.0)
    assert len(r.info["slices"]) == nslices + 1
    assert r.info["nprocs"] == COMM.size
    assert r.info["group_sizes"].sum() == COMM.size
    assert len(r.info["slice_results"]) == nslices
    s = ae.evsl(A, a=0.4, b=1.0, method=method, nslices=nslices)
    np.testing.assert_allclose(r.eigenvalues, s.eigenvalues, rtol=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_generalized_fem(method):
    K, M = fem_2d(25, 20)
    r = pevsl(K, M, a=100.0, b=600.0, method=method, nslices=2)
    _check(K, M, r, 100.0, 600.0)
    s = ae.evsl(K, M, a=100.0, b=600.0, method=method, nslices=2)
    np.testing.assert_allclose(r.eigenvalues, s.eigenvalues, rtol=1e-10)


@pytest.mark.parametrize("method", ["PLanN", "RLanR"])
def test_interval_at_the_ends_of_the_spectrum(method):
    A, M = random_pencil(20, 20, seed=5)
    w = reference(A, M)
    for a, b in ((w[0] - 1.0, 0.5 * (w[7] + w[8])), (0.5 * (w[-9] + w[-10]), w[-1] + 1.0)):
        r = pevsl(A, M, a=a, b=b, method=method, nslices=2)
        _check(A, M, r, a, b)


@pytest.mark.parametrize("ngroups", [1, "all"])
def test_group_layouts(ngroups):
    """One group with all processes (rows split everywhere), or one group per process."""
    A, M = random_pencil(18, 16, seed=2)
    w = reference(A, M)
    a, b = w[40], w[90]
    ns = max(COMM.size, 3)
    g = 1 if ngroups == 1 else min(ns, COMM.size)
    r = pevsl(A, M, a=a, b=b, method="PLanN", nslices=ns, ngroups=g)
    _check(A, M, r, a, b)
    assert r.info["ngroups"] == g
    assert list(r.info["slice_groups"]) == sorted(r.info["slice_groups"])
    assert set(r.info["slice_groups"]) == set(range(g))


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI"])
def test_split_rows_with_chebyshev_mass_inverse(monkeypatch, method):
    """Force the row split inside groups (Chebyshev M^{-1} for the generalized problem)."""
    import functools
    import importlib

    mod = importlib.import_module("schurilu.eigen.mpi.evsl")
    monkeypatch.setattr(mod, "plan_group", functools.partial(mod.plan_group, force_split=True))
    K, M = fem_2d(20, 15)
    r = pevsl(K, M, a=100.0, b=600.0, method=method, nslices=1)
    _check(K, M, r, 100.0, 600.0)
    if COMM.size > 1:
        assert r.info["bsolve"] == ["cheb"] and r.info["working_sizes"][0] == COMM.size
    A = laplacian(20, 20)
    r = pevsl(A, a=0.5, b=1.5, method=method, nslices=1)
    _check(A, None, r, 0.5, 1.5)
    assert r.info["working_sizes"][0] == COMM.size


def test_small_groups_work_on_one_process():
    """Too few rows, an LU solve or a rational filter: the group's first process works alone."""
    K, M = fem_2d(20, 15)
    for method in ("PLanN", "RLanN"):
        r = pevsl(K, M, a=100.0, b=600.0, method=method, nslices=1)
        _check(K, M, r, 100.0, 600.0)
        assert r.info["bsolve"] == ["direct"] and r.info["working_sizes"][0] == 1


def test_matrix_on_rank_zero_only():
    A = laplacian(20, 20)
    r = pevsl(A if COMM.rank == 0 else None, a=0.5, b=1.5, nslices=2)
    _check(A, None, r, 0.5, 1.5)


def test_empty_interval_aliases_and_no_vectors():
    A = laplacian(10, 10)
    r = pevsl(A, a=20.0, b=30.0)
    assert len(r.eigenvalues) == 0 and r.eigenvectors.shape == (100, 0)
    r1 = pevsl(A, a=1.0, b=2.0, method="nr")
    r2 = pevsl(A, a=1.0, b=2.0, method="plann", eigvecs=False)
    np.testing.assert_allclose(r1.eigenvalues, r2.eigenvalues)
    assert r2.eigenvectors is None
    assert len(r2.residuals) == len(r2.eigenvalues)


def test_bad_ngroups():
    A = laplacian(10, 10)
    with pytest.raises(ValueError):
        pevsl(A, a=1.0, b=2.0, nslices=1, ngroups=2)
    with pytest.raises(ValueError):
        pevsl(A, a=1.0, b=2.0, nslices=2, ngroups=COMM.size + 1)


# -- a failure on some processes reaches all of them (no hang) ---------------------
def test_matrix_missing_on_rank_0_raises_everywhere():
    A = laplacian(8, 8)
    if COMM.size == 1:
        pytest.skip("needs more than one process")
    with pytest.raises(ValueError, match="rank 0"):
        pevsl(None if COMM.rank == 0 else A, None, 1.0, 2.0, comm=COMM)


@pytest.mark.parametrize("phase", ["serial_bounds", "lanczos_bounds"])
def test_failure_on_one_process_raises_everywhere(monkeypatch, phase):
    import importlib

    mod = importlib.import_module("schurilu.eigen.mpi.evsl")

    A, M = fem_2d(8, 8)
    real = getattr(mod, phase)

    def boom(*args, **kwargs):
        if COMM.rank == 0:
            raise FloatingPointError("injected failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, phase, boom)
    with pytest.raises((FloatingPointError, RuntimeError), match="injected failure"):
        pevsl(A, M, 50.0, 200.0, nslices=2, dos="lanczos", comm=COMM)


def test_bad_options_raise_everywhere():
    A = laplacian(8, 8)
    with pytest.raises(ValueError):
        pevsl(A, None, 1.0, 2.0, mlan=0, comm=COMM)
    with pytest.raises(ValueError, match="not symmetric"):
        pevsl(sp.triu(A).tocsr(), None, 1.0, 2.0, comm=COMM)
