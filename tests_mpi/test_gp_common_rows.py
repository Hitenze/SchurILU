"""Training and test rows can live on disjoint sets of ranks."""

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import kernels
from schurilu.distributed import RowLayout
from schurilu.gp._common import options, predict_moments, solve


def test_prediction_coordinates_follow_the_test_owners():
    comm = MPI.COMM_WORLD
    rows = RowLayout.from_local_size(11 if not comm.rank else 0)
    test = RowLayout.from_local_size(7 if comm.rank == comm.size-1 else 0)
    X, Z = np.linspace(-1., 1., 11)[:, None], np.linspace(-.8, .9, 7)[:, None]
    y = X[:, 0]**2
    K = kernels.matrix(rows.local(X), layout=rows, length_scale=.3, noise=.15)
    opts = options(K, 3, None, 1.e-10, 100, 7)
    P = opts.build(K)
    w, report = solve(K, rows.local(y), P, opts)
    assert max(report.relative_residuals) <= 1.e-10
    result = predict_moments(K, test.local(Z), [K], w[:, None], P, opts, 3)
    mean, var, info = result
    rows.require_same(info, "prediction diagnostics")
    A = np.exp(-.5*((X-X.T)/.3)**2) + .15*np.eye(11)
    B = np.exp(-.5*((X-Z.T)/.3)**2)
    np.testing.assert_allclose(mean[:, 0], test.local(B.T @ np.linalg.solve(A, y)), atol=1.e-9)
    exact = 1. - (B * np.linalg.solve(A, B)).sum(axis=0)
    np.testing.assert_allclose(var[:, 0], test.local(exact), atol=1.e-9)
    quick = predict_moments(K, test.local(Z), [K], w[:, None], P, opts, 2, False)
    np.testing.assert_allclose(mean, quick[0], atol=1.e-11)
    empty = predict_moments(K, Z[:0], [K], w[:, None], P, opts, 1)
    assert empty[0].shape == empty[1].shape == (0, 1)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            options(K, None, None, 1.e-8, 100, rows.rank)
        with pytest.raises(ValueError, match="same"):
            predict_moments(K, test.local(Z), [K], w[:, None], P, opts, rows.rank + 1)
    with pytest.raises(ValueError, match="finite"):
        bad = Z.copy()
        bad[0] = np.nan
        predict_moments(K, test.local(bad), [K], w[:, None], P, opts, 3)
    assert rows.sum(1) == rows.size
