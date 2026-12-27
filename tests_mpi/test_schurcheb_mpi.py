# SPDX-License-Identifier: LGPL-2.1-only
"""Parallel SchurCheb: run inside MPI, on any number of processes.

    mpiexec -n 4 python -m pytest tests_mpi/test_schurcheb_mpi.py
    python -m pytest tests_mpi

Every process runs every test with the same arguments (the solver is
collective) and checks the result it received.  All the process grids that
fit ``comm.size`` are tried.
"""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI  # noqa: E402

import schurilu.eigen as ae  # noqa: E402
from schurilu.eigen.mpi import SchurCheb, schurcheb  # noqa: E402
from tests.eigen._problems import fem_2d, laplacian, random_pencil, reference  # noqa: E402

COMM = MPI.COMM_WORLD
NCOLS = [d for d in range(1, COMM.size + 1) if COMM.size % d == 0]


def _expected(w, a, b, neig):
    w = w[:neig]
    return w[(w >= a) & (w <= b)]


def _check(A, M, r, a, b, neig, rtol):
    ref = _expected(reference(A, M), a, b, neig)
    assert len(r.eigenvalues) == len(ref)
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=rtol, atol=rtol * max(abs(a), abs(b)))
    V = r.eigenvectors
    assert V.shape == (A.shape[0], len(ref))
    Mv = V if M is None else M @ V
    R = A @ V - Mv * r.eigenvalues
    np.testing.assert_allclose(np.linalg.norm(R, axis=0), r.residuals, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(V.T @ Mv, np.eye(len(ref)), atol=1e-8)


def _gap(w, i):
    """A point between the distinct eigenvalues w[i] and w[i+1]."""
    return 0.5 * (w[i] + w[i + 1])


@pytest.mark.parametrize("ncol", NCOLS)
def test_laplacian_3d_matches_dense(ncol):
    A = laplacian(9, 8, 7)
    w = np.unique(np.round(reference(A), 10))
    a, b = 0.0, _gap(w, 6)
    r = schurcheb(A, None, a, b, neig=24, ndom=4, nnode=8, ncol=ncol)
    _check(A, None, r, a, b, 24, 1e-9)
    assert r.info["ncol"] == ncol and r.info["nrow"] == COMM.size // ncol


@pytest.mark.parametrize("ncol", NCOLS)
def test_generalized_fem_matches_dense_and_serial(ncol):
    A, M = fem_2d(26, 23)
    w = reference(A, M)
    a, b = 0.5 * w[0], _gap(w, 11)
    # check_dd: with b above the smallest interior eigenvalue the Ritz values
    # depend on the partition and on unconverged Schur eigenvectors.
    r = schurcheb(A, M, a, b, neig=16, ndom=6, nnode=6, ncol=ncol, check_dd=True)
    _check(A, M, r, a, b, 16, 1e-9)
    s = ae.schurcheb(A, M, a, b, neig=16, ndom=6, nnode=6, check_dd=True)
    np.testing.assert_allclose(r.eigenvalues, s.eigenvalues, rtol=1e-10)
    np.testing.assert_allclose(r.info["ritz_values"], s.info["ritz_values"], rtol=1e-8)
    # the residuals are of the same size as the serial ones
    assert np.all(r.residuals <= 10 * s.residuals + 1e-10)


def test_all_grids_give_the_same_answer():
    A, M = random_pencil(24, 22, seed=3)
    w = reference(A, M)
    a, b = w[2] - 1e-3, _gap(w, 13)
    res = [schurcheb(A, M, a, b, neig=18, ndom=8, nnode=8, ncol=c) for c in NCOLS]
    for r in res:
        _check(A, M, r, a, b, 18, 1e-8)
        np.testing.assert_allclose(r.eigenvalues, res[0].eigenvalues, rtol=1e-12)
    # and on every process
    allw = COMM.allgather(res[-1].eigenvalues)
    for x in allw:
        np.testing.assert_array_equal(x, allw[0])


def test_result_format_matches_serial():
    A, M = fem_2d(14, 13)
    w = reference(A, M)
    a, b = 0.0, _gap(w, 5)
    r = schurcheb(A, M, a, b, neig=8, ndom=4, nnode=4)
    s = ae.schurcheb(A, M, a, b, neig=8, ndom=4, nnode=4)
    assert isinstance(r, ae.EigResult)
    assert set(s.info) <= set(r.info)
    lam, V = r
    assert lam is r.eigenvalues and V is r["eigenvectors"]
    assert np.all(np.diff(lam) >= 0)
    assert r.info["ritz_values"].shape == s.info["ritz_values"].shape
    p = r.info["perm"]
    assert np.array_equal(np.sort(p), np.arange(A.shape[0]))
    assert r.info["nprocs"] == COMM.size
    assert r.info["matvecs"] > 0 and r.info["basis_rank"] >= 8


@pytest.mark.parametrize("orth,block", [("mgs", 1), ("mgs", 5), ("cholqr", 1)])
def test_orthogonalization_options(orth, block):
    A, M = random_pencil(18, 17, seed=1)
    w = reference(A, M)
    a, b = w[0] - 1e-3, _gap(w, 9)
    r = schurcheb(A, M, a, b, neig=12, ndom=4, nnode=5, orth=orth, orth_block=block,
                  ncol=NCOLS[0])
    _check(A, M, r, a, b, 12, 1e-8)


def test_node_vectors_and_single_node():
    A = laplacian(20, 19)
    w = np.unique(np.round(reference(A), 10))
    a, b = 0.0, _gap(w, 3)
    r = schurcheb(A, None, a, b, neig=6, ndom=4, nnode=1, node_vectors=6)
    assert len(r.eigenvalues) >= 1
    assert r.info["nnode"] == 1 and r.info["ncol"] == 1
    r = schurcheb(A, None, a, b, neig=6, ndom=4, nnode=8, node_vectors=6)
    _check(A, None, r, a, b, 6, 1e-6)


def test_user_partition_and_class_reuse():
    from schurilu.eigen._schurcheb._dd import decompose

    A, M = fem_2d(16, 15)
    dd = decompose(A, M, 6)
    S = SchurCheb(A, M, partition=(dd.perm, dd.dom_ptr), ncol=NCOLS[0])
    w = reference(A, M)
    for k in (4, 8):
        r = S.solve(0.0, _gap(w, k), neig=12, nnode=6)
        _check(A, M, r, 0.0, _gap(w, k), 12, 1e-8)


def test_arpack_on_column_grid():
    A, M = fem_2d(15, 14)
    w = reference(A, M)
    a, b = 0.0, _gap(w, 6)
    r = schurcheb(A, M, a, b, neig=10, ndom=4, nnode=max(8, COMM.size), krylov="arpack",
                  ncol=COMM.size)
    _check(A, M, r, a, b, 10, 1e-8)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="arpack"):
            schurcheb(A, M, a, b, neig=10, ndom=4, krylov="arpack", ncol=1)


def test_check_dd_and_small_ndom():
    A = laplacian(16, 16)
    w = np.unique(np.round(reference(A), 10))
    b = _gap(w, 40)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = schurcheb(A, None, 0.0, b, neig=60, ndom=2, nnode=6, check_dd=True, ncol=1)
    assert r.info["ndom"] >= 2
    assert any(issubclass(x.category, ae.DDQualityWarning) for x in rec) or r.info["ndom"] > 2
    # ndom smaller than the number of process rows is raised
    if COMM.size > 1:
        r = schurcheb(A, None, 0.0, _gap(w, 3), neig=6, ndom=1, nnode=4, ncol=1)
        assert r.info["ndom"] >= COMM.size


def test_check_dd_keeps_the_last_usable_partition():
    A = laplacian(4, 4)
    w = np.linalg.eigvalsh(A.toarray())
    with pytest.warns(ae.DDQualityWarning):
        r = schurcheb(A, None, 0., w[-1] + 1., neig=16, ndom=2, check_dd=True)
    np.testing.assert_allclose(r.eigenvalues, w, atol=1e-11)


def test_empty_interval_and_no_vectors():
    A = laplacian(12, 12)
    r = schurcheb(A, None, -2.0, -1.0, neig=4, ndom=4, nnode=3)
    assert r.eigenvalues.shape == (0,) and r.eigenvectors.shape == (144, 0)
    r = schurcheb(A, None, 0.0, 1.0, neig=4, ndom=4, nnode=3, eigvecs=False, residuals=False)
    assert r.eigenvectors is None and r.residuals is None


def test_errors_are_raised_on_every_process():
    A = laplacian(10, 10)
    with pytest.raises(ValueError):
        schurcheb(A, None, 1.0, 0.0)
    with pytest.raises(ValueError):
        schurcheb(A, None, 0.0, 1.0, nnode=2, ncol=COMM.size + 1)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="divisible"):
            SchurCheb(A, ncol=COMM.size + 1 if COMM.size % (COMM.size + 1) else 7)
    with pytest.raises(TypeError):
        schurcheb(A, None, 0.0, 1.0, comm="world")


def test_identity():
    r = schurcheb(sp.identity(30, format="csr"), None, 0.0, 2.0, neig=30, ndom=4, nnode=2)
    np.testing.assert_allclose(r.eigenvalues, np.ones(30), rtol=1e-14)


@pytest.mark.parametrize("ncol", [1, COMM.size])
@pytest.mark.parametrize("n", [1, 2, 3, 5, 9])
def test_default_partition_of_small_matrices(n, ncol):
    G = np.random.default_rng(n).standard_normal((n, n))
    path = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(n, n)).tocsr()
    for A in (path, sp.csr_matrix(G + G.T)):
        w = np.linalg.eigvalsh(A.toarray())
        r = schurcheb(A, None, w[0] - 1., w[-1] + 1., ncol=ncol)
        np.testing.assert_allclose(r.eigenvalues, w, atol=1e-10)
        assert r.info["converged"]
        assert len(schurcheb(A, None, w[0] - 2., w[0] - 1., ncol=ncol).eigenvalues) == 0


def test_comm_self_runs_alone():
    A, M = fem_2d(12, 11)
    w = reference(A, M)
    r = schurcheb(A, M, 0.0, _gap(w, 4), neig=8, ndom=4, nnode=8, comm=MPI.COMM_SELF)
    _check(A, M, r, 0.0, _gap(w, 4), 8, 1e-8)
    assert r.info["nprocs"] == 1


def test_a_failing_node_stops_every_process(monkeypatch):
    """A singular interior block on one process must not leave the others waiting."""
    import sys

    mod = sys.modules["schurilu.eigen.mpi.schurcheb"]

    real = mod.make_shifted
    last = COMM.size - 1

    def flaky(split, sigma, backend=None, opts=None):
        if COMM.rank == last and sigma < 0.5:
            raise RuntimeError("B - sigma*MB is singular (test)")
        return real(split, sigma, backend, opts)

    monkeypatch.setattr(mod, "make_shifted", flaky)
    A = laplacian(14, 14)
    with pytest.raises(RuntimeError, match="singular"):
        schurcheb(A, None, 0.0, 1.0, neig=4, ndom=4, nnode=4, ncol=NCOLS[-1])
    # the communicator is still usable afterwards
    assert COMM.allreduce(1) == COMM.size
