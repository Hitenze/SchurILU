import numpy as np
import pytest
pytest.importorskip("mpi4py")

from schurilu import kernels, estimators as est
from schurilu.distributed import RowLayout


def test_depth_law_on_rows_and_probe_groups():
    r = RowLayout.from_global_size(11)
    X = np.random.default_rng(34).normal(size=(11, 2))
    A = kernels.matrix(X, noise=.25)
    K = kernels.matrix(X[r.rows], noise=.25, layout=r)
    kw = dict(base=1, maxiter=7, nsamples=9, probes=6, seed=423)
    ref = est.ptss_logdet(A, **kw)
    for result in [est.ptss_logdet(K, **kw), est.ptss_logdet(A, **kw, probe_comm=r.comm)]:
        np.testing.assert_array_equal(result.plan.depths, ref.plan.depths)
        np.testing.assert_allclose(result.baselines, ref.baselines, atol=1.e-11)
        np.testing.assert_allclose(result.draws, ref.draws, atol=1.e-9)
    if r.size > 1:
        with pytest.raises(ValueError, match="same"):
            est.ptss_logdet(K, depth_seed=r.rank, **kw)
