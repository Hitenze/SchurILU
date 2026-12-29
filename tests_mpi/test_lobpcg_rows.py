"""Generalized and constrained Hermitian problems using only local rows."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator


@pytest.mark.parametrize("which", ["SA", "LA"])
@pytest.mark.parametrize("complex_data", [False, True])
def test_mass_and_preconditioning(which, complex_data):
    n = 18
    rows = RowLayout.from_global_size(n)
    q = np.linspace(.25, 1.5, n)
    values = np.r_[np.ones(3), np.arange(2., n-1)]
    C = np.random.default_rng(19).normal(size=(n, n))
    if complex_data:
        C = C + 1j*C.T
    Q = np.linalg.qr(C)[0]
    X = Q / np.sqrt(q[:, None])
    AX = Q * np.sqrt(q[:, None])
    matrix = (AX * values) @ AX.conj().T
    M = RowOperator(rows, lambda v: v*q[rows.rows])
    A = RowOperator.from_local_matrix(rows, rows.local(matrix))
    inv = np.linalg.inv(matrix)
    P = RowOperator.from_local_matrix(rows, rows.local(inv))
    # A single exact but unwanted direction is supplied twice.
    v0 = rows.local(X[:, [8, 8]])
    fixed = rows.local(X[:, :1])
    r = eigen.mpi.extreme(A, 2, which=which, M=M, preconditioner=P, constraints=fixed,
                          v0=v0, tol=1.e-9, seed=100, maxiter=150)
    rows.require_same(r.info, "result")
    assert r.converged and r.info["initial_rank"] == 1
    w, V = r
    expected = values[1:3] if which == "SA" else values[:-3:-1]
    np.testing.assert_allclose(w, expected, atol=1e-10)
    np.testing.assert_allclose(rows.dot(V, M @ V), np.eye(2), atol=1e-11)
    np.testing.assert_allclose(rows.dot(fixed, M @ V), 0., atol=1e-11)
    np.testing.assert_allclose(rows.column_norms(A @ V - (M @ V)*w), r.residuals, atol=1e-12)


def test_empty_ranks_and_checked_failure():
    rows = RowLayout.from_local_size(7 if MPI.COMM_WORLD.rank == 0 else 0)
    diag = np.arange(1., 8.)[rows.rows]
    A = RowOperator(rows, lambda x: diag*x)
    M = RowOperator(rows, lambda x: x)
    r = eigen.mpi.extreme(A, 2, M=M, method="lobpcg")
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, [1., 2.])
    assert r.local_eigenvectors.shape == (rows.nloc, 2)

    def bad(x):
        if not rows.rank:
            raise ValueError("injected")
        return x

    with pytest.raises(ValueError, match="injected"):
        eigen.mpi.extreme(A, 2, preconditioner=bad)
    with pytest.raises(ValueError, match="positive definite"):
        eigen.mpi.extreme(A, 2, M=RowOperator(rows, lambda v: -v))
    with pytest.raises(ValueError, match="layout"):
        eigen.mpi.extreme(A, 2, M=np.eye(7))
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            eigen.mpi.extreme(A, 2, M=M if rows.rank else None)
        with pytest.raises(ValueError, match="same"):
            eigen.mpi.extreme(A, 2, M=M, v0=np.ones((rows.nloc, 1 + rows.rank)))
        with pytest.raises(ValueError, match="same"):
            eigen.mpi.extreme(A, 2, preconditioner=SimpleNamespace(
                accepts_blocks=bool(rows.rank), solve=lambda x: x))
    assert rows.sum(1) == rows.size


def test_nonhermitian_projection_is_rejected_on_every_rank():
    rows = RowLayout.from_global_size(8)
    bad = RowOperator(rows, lambda x: (1.+1.j)*x, dtype=complex)
    with pytest.raises(ValueError, match="Hermitian"):
        eigen.mpi.extreme(bad, 2, M=bad)
    with pytest.raises(ValueError, match="Hermitian"):
        eigen.mpi.extreme(bad, 2)
    good = RowOperator(rows, lambda x: x, dtype=complex)
    r = eigen.mpi.extreme(good, 2)
    assert r.converged and r.info["orthogonality_error"] < 1.e-12


@pytest.mark.parametrize("local", [False, True])
def test_masses_of_very_different_size(local):
    n = 50
    rows = RowLayout.from_global_size(n)
    m = np.r_[1e8, np.ones(n-1)]
    K = np.diag(2.*m) - np.eye(n, k=1) - np.eye(n, k=-1)
    s = 1. / np.sqrt(m)
    expected = np.linalg.eigvalsh(K * s * s[:, None])[:2]
    A = RowOperator.from_local_matrix(rows, rows.local(K))
    M = (RowOperator.from_local_matrix(rows, rows.local(np.diag(m))) if local
         else RowOperator(rows, lambda v: v*m[rows.rows]))
    for seed in range(3):
        r = eigen.mpi.extreme(A, 2, M=M, seed=seed, maxiter=500)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, expected, rtol=1e-7)


def test_independent_constraints_and_invariant_start():
    rows = RowLayout.from_global_size(30)
    d = np.r_[1000., 10., 9.99, 9.989, np.linspace(1., 9.988, 26)]
    A = RowOperator(rows, lambda x: x*d[rows.rows])
    E = rows.local(np.eye(30)[:, :4])
    r = eigen.mpi.extreme(A, 2, which="LA", v0=E[:, 2:], tol=1e-9)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, d[:2], rtol=1e-9)
    fixed = np.column_stack([E[:, 0], E[:, 0] + 1e-7*E[:, 1], E[:, 0]/3.])
    B = RowOperator(rows, lambda x: x*np.arange(rows.start + 1., rows.stop + 1.))
    r = eigen.mpi.extreme(B, 1, constraints=fixed)
    assert r.converged and r.info["constraint_rank"] == 2
    np.testing.assert_allclose(r.eigenvalues, 3.)
