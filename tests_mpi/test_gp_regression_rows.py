"""Regression, shared optimizer and prediction on differently partitioned rows."""

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import kernels
from schurilu.distributed import RowLayout
from schurilu.gp._regression import fit_regressor, regression_loss


def test_fit_and_predict_multicolumn():
    rows = RowLayout.from_global_size(12)
    query = RowLayout.from_global_size(5)
    X = np.linspace(-.6, 1., 12)[:, None]
    Z = np.linspace(-.8, 1.1, 5)[:, None]
    Y = np.column_stack([np.sin(3.*X[:, 0]), np.cos(2.*X[:, 0])])
    K = kernels.matrix(rows.local(X), layout=rows, length_scale=.25, noise=.12)
    model = fit_regressor(K, rows.local(Y), rank=4, tol=1.e-10)
    out = model.predict(query.local(Z), batch_size=2, include_noise=True)
    rows.require_same(out.info, "regression prediction")
    A = np.exp(-.5*((X-X.T)/.25)**2) + .12*np.eye(len(X))
    C = np.exp(-.5*((X-Z.T)/.25)**2)
    weights = np.linalg.solve(A, Y)
    variance = 1.12 - np.sum(C*np.linalg.solve(A, C), axis=0)
    np.testing.assert_allclose(model.coefficients, rows.local(weights), atol=1.e-9)
    np.testing.assert_allclose(out.mean, query.local(C.T @ weights), atol=1.e-9)
    np.testing.assert_allclose(out.variance, query.local(variance), atol=1.e-9)
    assert out.info["solves"] == len(Z)
    only_mean = model.predict(query.local(Z), variance=False)
    np.testing.assert_allclose(out.mean, only_mean.mean, atol=1.e-12)


def test_optimizer_and_physical_posterior():
    rows = RowLayout.from_global_size(7)
    X = np.linspace(-1., 1., 7)[:, None]
    y = np.sin(3.*X[:, 0])
    K = kernels.matrix(rows.local(X), layout=rows, length_scale=1., noise=.2)
    training = dict(parameters="length_scale", bounds={"length_scale": (.2, 1.5)},
                    probes="basis", max_steps=2, m=7, control_variate=True)
    fitted = fit_regressor(K, rows.local(y), optimize=training, rank=3, tol=1.e-10)
    report = fitted.training
    rows.require_same(report, "optimizer report")
    assert report.final.loss < report.initial.loss and K.length_scale == 1.
    length = fitted.kernel.length_scale
    A = np.exp(-.5*((X-X.T)/length)**2) + .2*np.eye(7)
    weights = np.linalg.solve(A, y)
    np.testing.assert_allclose(fitted.coefficients, rows.local(weights), atol=1.e-9)
    score = regression_loss(fitted.kernel, rows.local(y), probes="basis", tol=1.e-10,
                            parameters="length_scale")
    np.testing.assert_allclose(report.final.loss, score.loss, atol=1.e-8)
    np.testing.assert_allclose(report.final.gradient, score.gradient, atol=1.e-8)


def test_response_and_prediction_checks():
    comm = MPI.COMM_WORLD
    rows = RowLayout.from_local_size(7 if not comm.rank else 0)
    X = np.arange(rows.start, rows.stop)[:, None]
    K = kernels.matrix(X, layout=rows, noise=.1)
    y = X[:, 0]
    with pytest.raises(ValueError, match="local rows"):
        fit_regressor(K, y[:-1])
    model = fit_regressor(K, y)
    assert model.predict(X[:0]).mean.shape == (0,)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            fit_regressor(K, y if rows.rank else y[:, None])
        with pytest.raises(ValueError, match="same"):
            model.predict(X, variance=bool(rows.rank))
    assert rows.sum(1) == rows.size
