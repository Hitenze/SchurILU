# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb with one group of subdomains per process."""

import warnings

import numpy as np
import pytest
from scipy import linalg, sparse

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import distributed as dist, eigen
from schurilu.utils import fd3d

COMM = MPI.COMM_WORLD


def solve(A, M, b, nev, rows=None, **options):
    """Compare with the dense solution and check the vectors and the report."""
    n = A.shape[0]
    rows = dist.RowLayout.from_global_size(n, COMM) if rows is None else rows
    K = dist.matrix(A[rows.rows], layout=rows)
    N = None if M is None else dist.matrix(M[rows.rows], layout=rows)
    r = eigen.schurcheb(K, N, 0., b, nev, **options)
    rows.require_same((r.eigenvalues, r.info["converged"], r.info["basis_rank"]))
    A, M = A.astype(float), None if M is None else M.astype(float)
    w = linalg.eigh(A.toarray(), None if M is None else M.toarray(), eigvals_only=True)
    w = w[w <= b]
    assert r.info["converged"] and len(r.eigenvalues) == len(w)
    np.testing.assert_allclose(r.eigenvalues, w, atol=1e-8 * abs(A).sum(axis=1).max())
    assert r.eigenvectors.shape == (rows.nloc, len(w))
    V = rows.allgather(r.eigenvectors)
    MV = V if M is None else M @ V
    np.testing.assert_allclose(V.T @ MV, np.eye(len(w)), atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(A @ V - MV * r.eigenvalues, axis=0), r.residuals,
                               atol=1e-12 * abs(A).sum(axis=1).max())
    return r


@pytest.mark.parametrize("generalized", [False, True])
@pytest.mark.parametrize("ndom", [1, 8])
def test_grids(ndom, generalized):
    A = fd3d(14, 13)
    off = A - sparse.diags(A.diagonal())
    M = (sparse.diags(np.linspace(1., 2., A.shape[0])) - .1 * off).tocsr() if generalized else None
    r = solve(A, M, .4, 14, ndom=ndom)
    # A process has a subdomain if it has a row without entries in the columns of others.
    rows = dist.RowLayout.from_global_size(A.shape[0], COMM)
    inner = np.any(np.diff(dist.matrix(A[rows.rows], layout=rows).offdiag.indptr) == 0)
    assert r.info["ndom"] >= rows.sum(int(inner)) and r.info["ndom"] > 0


def test_processes_without_subdomains():
    """With one grid line per process all unknowns belong to the interface."""
    A = fd3d(14, COMM.size)
    r = solve(A, None, 2.5, 60, dist.RowLayout.from_local_size(14, COMM))
    assert (r.info["ndom"] == 0) == (COMM.size > 1)


def test_uneven_rows():
    A = fd3d(5, 5, 6)
    solve(A, None, 1.5, 14, dist.RowLayout.from_local_size(150 if COMM.rank == 0 else 0, COMM))
    counts = [2] * COMM.size
    counts[-1] += 150 - sum(counts)
    solve(A, None, 1.5, 14, dist.RowLayout(counts, COMM))


def test_uncoupled_processes():
    path = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(30, 30))
    solve(sparse.block_diag([path] * COMM.size, format="csr"), None, .1, 5 * COMM.size,
          dist.RowLayout.from_local_size(30, COMM))


def test_rejected_input():
    rows = dist.RowLayout.from_global_size(36, COMM)
    A = fd3d(6, 6)
    K = dist.matrix(A[rows.rows], layout=rows)
    with pytest.raises(TypeError, match="distributed.matrix"):
        eigen.schurcheb(dist.RowOperator(rows, lambda x: x), b=1.)
    with pytest.raises(TypeError, match="distributed.matrix"):
        eigen.schurcheb(K, sparse.eye(36).tocsr(), b=1.)
    with pytest.raises(ValueError, match="positive definite"):
        eigen.schurcheb(K, dist.matrix(-A[rows.rows], layout=rows), b=1.)
    with pytest.raises(ValueError, match="symmetric"):
        U = sparse.triu(A).tocsr()
        eigen.schurcheb(dist.matrix(U[rows.rows], layout=rows), b=1.)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="same"):
            eigen.schurcheb(K, b=1., nev=5 + COMM.rank)
        with pytest.raises(ValueError, match="nnode"):
            eigen.schurcheb(K, b=1., nnode=0 if COMM.rank else 4)


def test_single_precision():
    A = fd3d(14, 13)
    M = sparse.diags(np.linspace(1., 2., A.shape[0]), format="csr")
    solve(A.astype(np.float32), M.astype(np.float32), .4, 14)


def test_entry_without_its_transpose():
    """A stored zero or a rounding error, as check_symmetric allows it."""
    n = 2 * COMM.size
    for value in (0., 1e-14):
        A = sparse.identity(n, format="lil")
        for i in range(1, n - 1, 2):
            A[i, i + 1] = 1.
        A = A.tocsr()
        A.data[A.indices > np.repeat(np.arange(n), np.diff(A.indptr))] = value
        rows = dist.RowLayout.from_global_size(n, COMM)
        r = eigen.schurcheb(dist.matrix(A[rows.rows], layout=rows), b=2., nev=n)
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, 1.)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("options", [dict(nev=1), dict(nev=4, m=5, maxiter=1, node_tol=1e-15)])
def test_warning_as_an_error_on_one_process(options):
    A = fd3d(14, 13)
    rows = dist.RowLayout.from_global_size(A.shape[0], COMM)
    K = dist.matrix(A[rows.rows], layout=rows)
    with warnings.catch_warnings():
        if COMM.rank == 0:
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(RuntimeWarning):
                eigen.schurcheb(K, b=.4, **options)
        else:
            assert not eigen.schurcheb(K, b=.4, **options).info["converged"]


def test_one_uncoupled_unknown_per_process():
    k = np.arange(COMM.size)
    rows = dist.RowLayout.from_global_size(COMM.size, COMM)
    for values, mass in ((1. + 2. * k, 1. + 99. * k), (-1. - k, 1. + k)):
        A, M = (dist.matrix(np.diag(x)[rows.rows], layout=rows) for x in (values * mass, mass))
        for nev in (1, COMM.size, COMM.size + 3):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                r = eigen.schurcheb(A, M, a=-20., b=3.5, nev=nev)
            w = np.sort(values[values <= 3.5])
            np.testing.assert_allclose(r.eigenvalues, w[:nev], atol=1e-13)
            assert r.info["converged"] == (len(w) <= nev)


@pytest.mark.parametrize("name", ["_blocks", "_own", "extend"])
def test_one_process_runs_out_of_memory(name, monkeypatch):
    from schurilu.eigen._schurcheb import _schur

    cls = _schur.ShiftedSchur if name == "extend" else _schur.DistributedSplit
    original = getattr(cls, name)

    def fail(self, *args):
        if COMM.rank == COMM.size - 1:
            raise MemoryError("simulated")
        return original(self, *args)

    monkeypatch.setattr(cls, name, fail)
    A = sparse.csr_matrix(fd3d(24, 20))
    rows = dist.RowLayout.from_global_size(480)
    with pytest.raises(MemoryError, match="simulated"):
        eigen.schurcheb(dist.matrix(A[rows.rows], layout=rows), b=.15, nev=12)


def test_every_absolute_value_fails_once(monkeypatch):
    """The norms and the checks of the matrices take absolute values of their entries."""
    A = sparse.csr_matrix(fd3d(24, 20))
    rows = dist.RowLayout.from_global_size(480)
    K = dist.matrix(A[rows.rows], layout=rows)
    original, calls = type(A).__abs__, [0, 0]

    def fail(self):
        calls[0] += 1
        if calls[0] == calls[1] and COMM.rank == COMM.size - 1:
            raise MemoryError("simulated")
        return original(self)

    monkeypatch.setattr(type(A), "__abs__", fail)
    eigen.schurcheb(K, b=.15, nev=12)
    total = COMM.bcast(calls[0], COMM.size - 1)
    assert total
    for number in range(1, total + 1):
        calls[:] = 0, number
        with pytest.raises(MemoryError, match="simulated"):
            eigen.schurcheb(K, b=.15, nev=12)
