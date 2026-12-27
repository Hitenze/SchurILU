import numpy as np
import pytest

pytest.importorskip("mpi4py")
from schurilu import distributed as dist, estimators as est, kernels


def test_afn_ptss_on_uneven_rows():
    r = dist.RowLayout.from_global_size(11)
    rng = np.random.default_rng(88)
    X = rng.normal(size=(11, 2))
    y = rng.normal(size=11)
    opts = dict(kind="matern32", noise=.24, length_scale=.54)
    K = kernels.matrix(X[r.rows], layout=r, **opts)
    A = kernels.matrix(X, **opts)
    P = kernels.afn(K, landmarks=[7, 1, 3], neighbors=2, batch_size=4)
    Q = kernels.afn(A, pattern=kernels.neighbor_pattern(A, 2, landmarks=P.landmarks))
    params = dict(base=2, maxiter=7, depths=[4, 7, 7], probes=3, seed=44, control_variate=True)
    result = est.ptss_loss(K, y[r.rows], P=P, **params)
    target = est.ptss_loss(A, y, P=Q, **params)
    np.testing.assert_allclose(result.draws, target.draws, atol=2.e-8)
    np.testing.assert_allclose(result.alpha, target.alpha[r.rows], atol=1.e-9)
