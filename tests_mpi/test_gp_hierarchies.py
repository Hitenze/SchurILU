import numpy as np
import pytest
pytest.importorskip("mpi4py")

import schurilu as si


@pytest.mark.parametrize("storage", ["h2", "hss"])
def test_unequal_training_and_prediction_layouts(storage):
    r = si.distributed.RowLayout.from_global_size(43)
    t = si.distributed.RowLayout.from_global_size(3, comm=r.comm)
    x = np.linspace(-1., 1., r.n)[:, None]
    z = np.array([[-.7], [.1], [.9]])
    y = np.sin(5*x[:, 0])
    options = dict(noise=.12, length_scale=.26, kind="matern52")
    H = getattr(si.kernels, storage)(si.kernels.matrix(x[r.rows], layout=r, **options),
                                     compression_tol=1.e-9, leaf_size=7)
    K = si.kernels.matrix(x, **options)
    for fit, data in [(si.gp.fit_regressor, y), (si.gp.fit_classifier, (y > 0).astype(int))]:
        pred = fit(H, data[r.rows], rank=6, tol=1.e-9).predict(z[t.rows], batch_size=2)
        ref = fit(K, data, tol=1.e-10).predict(z)
        np.testing.assert_allclose(pred.mean, ref.mean[t.rows], atol=3.e-7)
        np.testing.assert_allclose(pred.variance, ref.variance[t.rows], atol=3.e-7)
    if storage == "hss":
        model = si.gp.fit_regressor(H, y[r.rows], preconditioner=lambda A: A.factorize())
        assert model.info["iterations"] == 1
