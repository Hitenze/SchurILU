import numpy as np
import pytest
pytest.importorskip("mpi4py")

from schurilu import distributed as dist, kernels, estimators as est


def test_wide_observation_with_empty_owners():
    r = dist.RowLayout.from_global_size(1)
    A = kernels.matrix(np.ones((r.nloc, 1), dtype=np.float32), layout=r)
    y = np.array([1.e-50]) if r.nloc else np.empty(0, dtype=np.float32)
    out = est.ptss_loss(A, y, base=0, maxiter=1, probes="basis", parameters=["noise"])
    np.testing.assert_allclose(out.alpha, y, atol=0.)
    np.testing.assert_allclose(out.quadratic, 1.e-100, atol=0.)
    np.testing.assert_allclose(out.data_terms[1, 1], -1.e-100, atol=0.)


@pytest.mark.parametrize("n", [2, 13])
def test_gp_terms(n):
    r = dist.RowLayout.from_global_size(n)
    rng = np.random.default_rng(22)
    X = rng.normal(size=(n, 2))
    y = rng.normal(size=n)
    A = kernels.matrix(X, noise=.7)
    K = kernels.matrix(X[r.rows], layout=r, noise=.7)
    P = kernels.nystrom(A, rank=min(n, 3))
    M = kernels.nystrom(K, rank=min(n, 3))
    opts = dict(probes=5, seed=314, depths=[2, 2, 3, 5, 2], base=1, maxiter=5, tol=1.e-10,
                control_variate=True, batch_size=2)
    truth = est.ptss_loss(A, y, P=P, **opts)
    rows = est.ptss_loss(K, y[r.rows], P=M, **opts)
    workers = est.ptss_loss(A, y, P=P, probe_comm=r.comm, **opts)
    for z in [rows, workers]:
        np.testing.assert_allclose(z.data_terms, truth.data_terms, atol=2.e-10)
        np.testing.assert_allclose(z.probe_terms, truth.probe_terms, atol=2.e-10)
        np.testing.assert_allclose(z.draws, truth.draws, atol=2.e-9)
    np.testing.assert_allclose(rows.alpha, truth.alpha[r.rows], atol=2.e-9)
    with pytest.raises(ValueError, match="observations"):
        est.ptss_loss(K, y[r.rows] if r.rank else [np.nan], P=M, **opts)
