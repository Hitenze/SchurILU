"""Compressed training with physical rectangular predictions."""
import numpy as np
import pytest

import schurilu as si


@pytest.mark.parametrize("storage,engine", [("hss", "scipy"), ("h2", "scipy"),
                                            ("hss", "torch"), ("h2", "ptss")])
def test_prediction_and_scores(storage, engine):
    if engine == "torch":
        pytest.importorskip("torch")
    if engine == "ptss":
        pytest.importorskip("ptss")
    x = np.linspace(.01, 1., 36)[:, None]
    z = np.linspace(.11, .87, 7)[:, None]
    y = np.sin(7*x[:, 0])
    params = dict(kind="matern32", length_scale=.13, amplitude=.83, noise=.18)
    K = si.kernels.matrix(x, **params)
    H = si.kernels.matrix(x, storage=storage, engine=engine, leaf_size=8,
                          compression_tol=1.e-10, **params)
    for data, fit in [(y, si.gp.fit_regressor), ((y > 0).astype(int), si.gp.fit_classifier)]:
        pred = fit(H, data, tol=1.e-9, rank=6).predict(z, batch_size=2)
        ref = fit(K, data, tol=1.e-9).predict(z)
        assert pred.info["variance_error_bound"] is None
        assert pred.info["training_storage"] == storage
        assert pred.info["cross_storage"] == "blocked"
        np.testing.assert_allclose(pred.mean, ref.mean, atol=1.e-6)
        np.testing.assert_allclose(pred.variance, ref.variance, atol=1.e-6)
    if storage == "hss":
        kwargs = dict(probes="basis", m=len(x), tol=1.e-10)
        score = si.gp.regression_loss(H, y, preconditioner=lambda A: A.factorize(), **kwargs)
        exact = si.gp.regression_loss(K, y, **kwargs)
        np.testing.assert_allclose(score.loss, exact.loss, atol=2.e-7)
        np.testing.assert_allclose(score.gradient, exact.gradient, atol=2.e-6)


def test_compression_as_preconditioner_keeps_original_residual():
    x = np.linspace(-1., 1., 86)[:, None]
    y = np.sin(7*x)
    K = si.kernels.matrix(x, noise=.2, length_scale=.14)
    def prepare(A):
        return si.kernels.hss(A, leaf_size=10, compression_tol=1.e-4).factorize()
    model = si.gp.fit_regressor(K, y, preconditioner=prepare, tol=1.e-9)
    assert np.linalg.norm(K @ model.coefficients - y) <= 1.e-9*np.linalg.norm(y)
    pred = model.predict(x[::5], variance=True)
    assert pred.info["variance_error_bound"] is not None
