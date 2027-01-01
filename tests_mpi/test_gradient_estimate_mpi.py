import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import estimators, kernels
from schurilu.distributed import RowLayout


@pytest.mark.parametrize("n,dtype", [(2, float), (8, float), (4, np.float32)])
@pytest.mark.parametrize("control", [False, True])
def test_logdet_gradient(n, dtype, control):
    r = RowLayout.from_global_size(n)
    X = np.random.default_rng(457).normal(size=(n, 2)).astype(dtype)
    A = kernels.matrix(X, length_scale=[1., .63], noise=.5)
    K = kernels.matrix(X[r.rows], layout=r, length_scale=[1., .63], noise=.5)
    local = kernels.nystrom(A, rank=min(3,n))
    rows = kernels.nystrom(K, rank=min(3,n))
    opts = dict(probes=5, batch_size=2, seed=18, control_variate=control, tol=1.e-10)
    target = estimators.logdet_gradient(A, P=local, **opts)
    row = estimators.logdet_gradient(K, P=rows, **opts)
    probe = estimators.logdet_gradient(A, P=local, probe_comm=MPI.COMM_WORLD, **opts)
    for result in [row, probe]:
        np.testing.assert_allclose(result.samples, target.samples, atol=1.e-9)
        np.testing.assert_allclose(result.stderr, target.stderr, atol=1.e-9)
        assert result.relative_residuals.max() < 1.1e-10


def test_options_and_solve_failure():
    r = RowLayout.from_global_size(9)
    A = kernels.matrix(r.random(11, 2), layout=r, noise=.2)
    with pytest.raises(np.linalg.LinAlgError, match="converge"):
        estimators.logdet_gradient(A, maxiter=1)
    with pytest.raises(ValueError, match="batch_size"):
        estimators.logdet_gradient(A, batch_size=int(r.rank != 0))
    if r.size > 1:
        with pytest.raises(ValueError, match="same"):
            estimators.logdet_gradient(A, parameters=["noise" if r.rank else "amplitude"])
