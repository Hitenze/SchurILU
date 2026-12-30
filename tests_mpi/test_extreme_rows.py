"""Collective extreme eigenpairs without replicated Krylov vectors."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator

COMM = MPI.COMM_WORLD


@pytest.mark.parametrize("which", ["SA", "LA"])
def test_hidden_multiplicity(which):
    rows = RowLayout.from_global_size(77)
    ids = np.arange(rows.start, rows.stop)
    diag = np.where(ids < 3, 0., 1. + ids % 11)
    if which == "LA":
        diag = -diag
    v0 = np.array(ids >= 3, dtype=float) * 1.e-300
    calls = []

    def mv(x):
        calls.append(1)
        return diag * x

    A = RowOperator(rows, mv)
    res = eigen.mpi.extreme(A, 3, which=which, m=24, v0=v0, tol=1e-9, comm=COMM)
    w, V = res
    assert res.converged and res.nconv == 3 and res.restarts > 0
    assert len(calls) == res.matvecs <= res.info["budget"]
    rows.require_same(res.info)
    rows.require_same(w)
    np.testing.assert_allclose(w, 0., atol=1.e-10)
    assert V.shape == (rows.nloc, 3)
    np.testing.assert_allclose(rows.dot(V, V), np.eye(3), atol=1.e-12)
    np.testing.assert_allclose(rows.column_norms(V * diag[:, None] - V * w),
                               res.residuals, atol=1.e-12)
    root_V = res.gather_vectors()
    if COMM.rank == 0:
        np.testing.assert_allclose(root_V[3:], 0., atol=1.e-10)
    else:
        assert root_V is None


def test_uneven_random_and_budget():
    rows = RowLayout.from_local_size(18 if COMM.rank == 0 else 0)
    diag = np.arange(18.)
    A = SimpleNamespace(shape=(18, 18), dtype=float, layout=rows,
                        matvec=lambda x: x * diag[rows.rows])
    r = eigen.mpi.extreme(A, 2, m=7, maxiter=1)
    assert r.matvecs == 9 and not r.converged and r.nconv == 0
    res = eigen.mpi.extreme(A, 2, m=9, seed=11)
    expected = eigen.extreme(np.diag(diag), 2, m=9, seed=11)
    assert res.converged
    np.testing.assert_allclose(res.eigenvalues, expected.eigenvalues, atol=1e-11)
    np.testing.assert_allclose(abs(rows.allgather(res.local_eigenvectors)),
                               abs(expected.eigenvectors), atol=2e-8)


@pytest.mark.parametrize("scale", [1.e-200, 1.e200])
@pytest.mark.parametrize("empty", [True, False])
def test_extreme_scale_collective_norms(scale, empty):
    # The exceptional local norm can occur on one rank only. All processes
    # must agree before using the fallback reduction.
    rows = (RowLayout.from_local_size(25 if COMM.rank == 0 else 0) if empty
            else RowLayout.from_global_size(25))
    d = np.arange(rows.start, rows.stop, dtype=float)
    A = RowOperator(rows, lambda x: (scale*d)*x)
    res = eigen.mpi.extreme(A, 3, m=9, tol=scale*1.e-8)
    assert res.converged and res.matvecs <= res.info["budget"]
    rows.require_same(res.info)
    w, V = res
    np.testing.assert_allclose(w/scale, np.arange(3.), atol=1.e-10, rtol=0.)
    reference = rows.column_norms(d[:, None]*V - V*(w/scale))
    np.testing.assert_allclose(res.residuals/scale, reference, atol=1.e-14)
    assert max(reference) <= 1.e-8


def test_small_and_dense():
    rows = RowLayout.from_global_size(2)
    A = RowOperator(rows, lambda x: -x)
    with pytest.raises(ValueError, match="allow_dense"):
        eigen.mpi.extreme(A, 2)
    res = eigen.mpi.extreme(A, 2, allow_dense=True)
    assert res.info["dense"] and res.converged
    np.testing.assert_allclose(res.eigenvalues, -1.)
    rows = RowLayout.from_global_size(1)
    r = eigen.mpi.extreme(RowOperator(rows, lambda x: 3*x), 1)
    np.testing.assert_array_equal(r.eigenvalues, [3.])


def test_collective_checks():
    rows = RowLayout.from_global_size(12)
    A = RowOperator(rows, lambda x: x)
    with pytest.raises(ValueError, match="starting vector"):
        eigen.mpi.extreme(A, 2, v0=np.zeros(rows.nloc + int(rows.rank == 0)))
    with pytest.raises(ValueError, match="nonzero"):
        eigen.mpi.extreme(A, 2, v0=np.zeros(rows.nloc))
    with pytest.raises(TypeError, match="float64"):
        eigen.mpi.extreme(RowOperator(rows, lambda x: x, dtype=np.float32), 2)
    with pytest.raises(ValueError, match="finite"):
        bad = RowOperator(rows, lambda x: x*np.nan if not rows.rank else x)
        eigen.mpi.extreme(bad, 2)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            eigen.mpi.extreme(A, rows.rank + 1)
        with pytest.raises(ValueError, match="same"):
            eigen.mpi.extreme(A, 1, v0=rows.random() if not rows.rank else None)
        with pytest.raises(ValueError, match="comm"):
            eigen.mpi.extreme(A, 1, comm=COMM if rows.rank else MPI.COMM_SELF)
        with pytest.raises(ValueError, match="symmetric"):
            A.is_symmetric = rows.rank > 0
            eigen.mpi.extreme(A, 1)
    assert rows.sum(1) == rows.size


def test_narrow_spectrum_far_from_zero():
    n = 400
    d = 1e14 + np.r_[np.random.default_rng(0).random(n - 2), -.5, 1.5]
    rows = RowLayout.from_global_size(n)
    local = rows.local(d)
    A = RowOperator(rows, lambda x: local * x)
    for tol in (None, 0.):
        r = eigen.mpi.extreme(A, 2, which="LA", tol=tol, maxiter=60)
        V = r.local_eigenvectors
        np.testing.assert_allclose(rows.dot(V, V), np.eye(2), atol=1e-13)
        np.testing.assert_allclose(r.eigenvalues, [d[-1], d[:-2].max()], rtol=0.,
                                   atol=.5 if r.converged else 2.)


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
def test_products_with_large_rounding_errors(method):
    rows = RowLayout.from_global_size(400)
    A = RowOperator(rows, lambda x: np.round(x * 2.**46) / 2.**46)
    for k in (1, 3):
        r = eigen.mpi.extreme(A, k, method=method, seed=k)
        assert r.converged and r.matvecs < 400
        np.testing.assert_allclose(r.eigenvalues, 1., atol=1e-12)
