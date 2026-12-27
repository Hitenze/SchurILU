"""End-to-end tests with public interfaces only."""

import numpy as np
import pytest
import scipy.linalg as la
from scipy.spatial.distance import cdist

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import eigen, kernels
from schurilu.distributed import RowLayout


def problem(n, cols=3):
    rows = RowLayout.from_global_size(n, comm=MPI.COMM_WORLD)
    X = rows.random(seed=147, columns=2)
    B = rows.random(seed=22, columns=cols) - .5
    K = kernels.matrix(X, length_scale=.21, noise=.08, layout=rows, block_size=33)
    return rows, K, B


def test_distributed_nystrom_empty_rows_and_collective_errors():
    for n in (2, 95):
        rows, K, B = problem(n)
        p = min(n, 16)
        P = kernels.nystrom(K, rank=p, seed=31, jitter=1e-8)
        rows.require_same(P.landmarks)
        rows.require_same(P.logdet())
        local = kernels.matrix(rows.allgather(K.X), length_scale=.21, noise=.08)
        expected = kernels.nystrom(local, rank=p, seed=31, jitter=1e-8)
        rhs = rows.allgather(B)
        np.testing.assert_allclose(P.logdet(), expected.logdet(), atol=1e-10)
        for result, ref in [(P.solve(B), expected.solve(rhs)),
                            (P @ B, expected @ rhs),
                            (P.factor(B), expected.factor(rhs)),
                            (P.factor(B, inverse_transpose=True), expected.factor(rhs, inverse_transpose=True))]:
            np.testing.assert_allclose(result, ref[rows.rows], atol=1e-10)
        with pytest.raises(ValueError, match="landmarks"):
            kernels.nystrom(K, landmarks=[0, n] if rows.rank == 0 else [0, 1])
        with pytest.raises(ValueError, match="rows"):
            P.solve(B[:-1] if rows.rank == rows.size-1 else B)
        if rows.size > 1:
            with pytest.raises(ValueError, match="same"):
                kernels.nystrom(K, rank=1 if rows.rank else 2)


def test_full_nystrom_tiny_noise_uneven_rows():
    comm = MPI.COMM_WORLD
    rows = RowLayout.from_local_size(5 if comm.rank == 0 else int(comm.rank == comm.size - 1))
    X = np.arange(rows.n, dtype=float)[:, None]
    options = dict(length_scale=.3, noise=1.e-20)
    K = kernels.matrix(X[rows.rows], layout=rows, **options)
    P = kernels.nystrom(K, rank=rows.n, seed=51)
    B = X + 1.j
    H = kernels.matrix(X, **options) @ np.eye(rows.n)
    np.testing.assert_allclose(P.solve(B[rows.rows]), np.linalg.solve(H, B)[rows.rows],
                               atol=1.e-12)


def test_global_eigenvalues_and_local_vectors():
    rows, K, B = problem(131)
    res = eigen.mpi.extreme(K, k=3, which="LA", m=20, v0=B[:, 0], tol=1e-9)
    X = rows.allgather(K.X)
    A = np.exp(-.5*cdist(X, X, "sqeuclidean")/.21**2) + .08*np.eye(len(X))
    evals = la.eigvalsh(A)
    assert res.converged and res.local_eigenvectors.shape == (rows.nloc, 3)
    np.testing.assert_allclose(res.eigenvalues, evals[:-4:-1], atol=1e-10)
    V = rows.allgather(res.local_eigenvectors)
    np.testing.assert_allclose(V.T @ V, np.eye(3), atol=1e-10)
    assert max(la.norm(A @ V - V * res.eigenvalues, axis=0)) <= 1e-9


def test_preconditioned_systems_with_independent_stopping():
    from schurilu import distributed as dist

    rows, K, B = problem(87)
    B[:, 1] = 0.
    P = kernels.nystrom(K, rank=18, seed=7)
    U, status = dist.pcg(K, B, M=P, tol=1e-9, method="pseudo", maxiter=150)
    assert not status.any() and not U[:, 1].any()
    x = rows.allgather(K.X)
    A = np.exp(-.5*cdist(x, x, "sqeuclidean")/.21**2) + .08*np.eye(len(x))
    ref = la.solve(A, rows.allgather(B), assume_a="pos")
    np.testing.assert_allclose(U, ref[rows.rows], atol=1e-8, rtol=1e-8)


def test_distributed_nystrom_with_small_noise():
    rows = RowLayout.from_global_size(200, comm=MPI.COMM_WORLD)
    X = np.linspace(0., 1., 200)[:, None]
    K = kernels.matrix(X[rows.rows], length_scale=.3, noise=1e-10, layout=rows)
    P = kernels.nystrom(K, rank=40)
    x = np.sin(3*X[rows.rows])
    b = P @ x
    assert rows.norm(P @ P.solve(b) - b) < 1e-13*rows.norm(b)
    assert rows.norm(P.solve(b) - x) < .1*rows.norm(x)
    S = kernels.nystrom(kernels.matrix(X, length_scale=.3, noise=1e-10), rank=40)
    np.testing.assert_allclose(P.logdet(), S.logdet(), rtol=1e-7)
