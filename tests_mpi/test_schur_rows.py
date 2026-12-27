# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb local matrix panels and an independent output row layout."""

import importlib

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

from schurilu import eigen
from schurilu.distributed import RowLayout
from schurilu.eigen._schurcheb._schur import ShiftedSchur
from tests.eigen._problems import fem_2d, laplacian

pytest.importorskip("mpi4py")
from mpi4py import MPI

COMM = MPI.COMM_WORLD
NCOLS = [k for k in (1, 2, 4) if COMM.size % k == 0]


def _layout(n):
    if COMM.size == 1:
        return RowLayout.from_global_size(n)
    # One empty owner and an unbalanced split unrelated to graph ordering.
    sizes = np.diff(np.linspace(0, n, COMM.size, dtype=int))
    return RowLayout.from_local_size(0 if not COMM.rank else int(sizes[COMM.rank-1]))


@pytest.mark.parametrize("ncol", NCOLS)
def test_distributed_pencil_and_partition_reuse(ncol, monkeypatch):
    A, M = fem_2d(10, 9)
    owner = _layout(A.shape[0])
    AA, MM = A[owner.rows], M[owner.rows]
    w = la.eigvalsh(A.toarray(), M.toarray())
    a, b = (w[1] + w[2]) / 2, (w[4] + w[5]) / 2

    def forbidden(*args):
        raise AssertionError("unexpected global Ritz vector gather")

    module = importlib.import_module("schurilu.eigen.mpi.schurcheb")
    monkeypatch.setattr(module, "allgather_rows", forbidden)
    solver = eigen.mpi.SchurCheb(AA, MM, layout=owner, ndom=4, ncol=ncol)
    try:
        assert not COMM.allreduce((solver.M - MM).nnz)
        assert bool(solver._graph is not None) == (COMM.rank == 0)
        if not COMM.rank:
            assert np.all(solver._graph.data == 1)
        first = solver.solve(a, b, neig=8, nnode=8)
        second = solver.solve(0., b, neig=8, nnode=8)
        setup = next(iter(solver._setups.values()))
        assert solver.A.shape == (owner.nloc, owner.n)
        assert setup.A.shape[0] == setup.rows.size
        assert setup.output is not None
        assert setup.halo.n_need <= owner.n - setup.rows.size
        assert len(solver._setups) == 1
    finally:
        solver.free()

    assert first.info["ritz_vectors"] is None and first.info["row_distributed"]
    assert first.info["group_interface_rows"].sum() == first.info["n_interface"]
    assert first.info["group_interior_rows"].sum() == first.info["n_interior"]
    if COMM.size > 1:
        assert first.info["halo_values"]["projection"] > 0
        assert first.info["halo_values"]["output"] > 0
    assert first.info["local_ritz_vectors"].shape == (owner.nloc, 8)
    assert first.info["shift_structure"]["factorizations"] == 8 * COMM.size // ncol
    assert second.info["shift_structure"]["factorizations"] == 16 * COMM.size // ncol
    assert second.info["shift_structure"]["orderings"] == COMM.size
    np.testing.assert_allclose(first.eigenvalues, w[2:5], rtol=2e-8)
    np.testing.assert_allclose(second.eigenvalues, w[:5], rtol=2e-8)
    V = first.gather_vectors(root=COMM.size - 1)
    if COMM.rank == COMM.size - 1:
        assert V.shape == (owner.n, 3)
        R = A @ V - (M @ V) * first.eigenvalues
        np.testing.assert_allclose(np.linalg.norm(R, axis=0), first.residuals, atol=2e-11)
        np.testing.assert_allclose(V.T @ (M @ V), np.eye(3), atol=2e-10)


def test_low_end_cap_and_inexact_interior():
    A = laplacian(8, 9)
    owner = RowLayout.from_global_size(A.shape[0])
    w = np.linalg.eigvalsh(A.toarray())
    a, b = (w[0] + w[1])/2, (w[5] + w[6])/2
    r = eigen.mpi.solve(A[owner.rows], (a, b), solver="schurcheb", layout=owner,
                        ndom=4, nnode=6, neig=4, interior_solver="ilu",
                        interior_tol=1e-11, ilu_droptol=1e-3, eigvecs=False)
    assert r.local_eigenvectors is None and r.info["local_ritz_vectors"] is None
    assert r.info["ncol"] == 1
    assert r.info["interior"]["solves"] > 0
    assert r.info["interior"]["failures"] == 0
    assert len(r.info["ritz_values"]) == 4
    np.testing.assert_allclose(r.eigenvalues, w[1:4], rtol=1e-6)


def test_interior_iteration_budget_and_collective_validation():
    A = laplacian(8, 9)
    layout = _layout(A.shape[0])
    local = A[layout.rows]
    opts = dict(layout=layout, ndom=4, nnode=1, neig=3, interior_solver="ilu",
                interior_tol=1e-30, ilu_droptol=.5)
    with pytest.raises((ValueError, RuntimeError), match="interior_restart"):
        eigen.mpi.schurcheb(local, **opts, interior_restart=0 if not COMM.rank else 2)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="agree"):
            eigen.mpi.schurcheb(local, **opts, interior_maxiter=1 + COMM.rank)
    with pytest.warns(RuntimeWarning) as reported:
        result = eigen.mpi.solve(local, (0., .7), solver="schurcheb", **opts,
                                 interior_maxiter=3, interior_restart=2)
    assert any("interior GMRES" in str(warning.message) for warning in reported)
    st = result.info["interior"]
    assert (st["maxiter"], st["restart"]) == (3, 2)
    assert 0 < st["iterations"] <= 3 * st["solves"]
    assert 0 < st["failures"] <= st["solves"]


def test_invalid_local_matrices_and_partition():
    A = laplacian(6, 7)
    n = A.shape[0]
    owner = RowLayout.from_global_size(n)
    X = A[owner.rows]
    bad = X.copy()
    if not owner.rank:
        j = min(owner.stop, n - 1)
        bad = X + sp.csr_matrix(([1.], ([0], [j])), shape=X.shape)
    with pytest.raises(ValueError, match="not symmetric"):
        eigen.mpi.SchurCheb(bad, layout=owner)
    with pytest.raises(ValueError, match="local rows"):
        eigen.mpi.SchurCheb(X[:-1] if not owner.rank else X, layout=owner)
    indefinite = sp.eye(n, format="csr") + sp.csr_matrix(
        ([2., 2.], ([0, n-1], [n-1, 0])), shape=A.shape)
    with pytest.raises(ValueError, match="positive definite"):
        eigen.mpi.SchurCheb(X, indefinite[owner.rows], layout=owner)
    with pytest.raises(ValueError, match="interface"):
        eigen.mpi.schurcheb(sp.eye(n, format="csr")[owner.rows], layout=owner)
    with pytest.raises(ValueError, match="permutation"):
        eigen.mpi.schurcheb(X, partition=(np.arange(n-1), [0, 1]), layout=owner)
    with pytest.raises(ValueError, match="nnode"):
        eigen.mpi.schurcheb(X, layout=owner, nnode=0 if not owner.rank else 2)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="agree"):
            eigen.mpi.schurcheb(X, layout=owner, nnode=COMM.rank + 1)


def test_failed_inner_solve_reaches_every_grid_column(monkeypatch):
    owner = RowLayout.from_global_size(72)
    X = laplacian(8, 9)[owner.rows]
    original = ShiftedSchur.solve_B

    def fail_one(self, x):
        if COMM.rank == COMM.size - 1:
            raise RuntimeError("injected inner solve failure")
        return original(self, x)

    monkeypatch.setattr(ShiftedSchur, "solve_B", fail_one)
    with pytest.raises(RuntimeError, match="injected inner"):
        eigen.mpi.schurcheb(X, layout=owner, ncol=2 if COMM.size >= 4 else 1,
                            ndom=4, nnode=4, neig=4)
