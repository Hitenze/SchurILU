"""Public composition of sparse/landmark factors and the estimator APIs."""
import numpy as np
import pytest

from schurilu import kernels, estimators as est


@pytest.mark.parametrize("kind", ["afn", "fsai"])
def test_control_variates_target_physical_gradients(kind):
    n = 12
    rng = np.random.default_rng(44)
    X = rng.uniform(size=(n, 2))
    y = rng.normal(size=n)
    args = dict(kind="matern32", noise=.31, length_scale=.26)
    A = kernels.matrix(X, **args)
    if kind == "afn":
        P = kernels.afn(A, rank=4, neighbors=3, seed=91)
    else:
        P = kernels.fsai(A, neighbors=3)
    H = A @ np.eye(n)
    alpha = np.linalg.solve(H, y)
    estimate = est.ptss_loss(A, y, P=P, probes="basis", base=3, maxiter=n,
                             control_variate=True, depths=np.arange(4, n+1),
                             probabilities=np.ones(n-3), tol=1.e-11)
    expected = []
    for name in estimate.parameters:
        D = A.derivative(name) @ np.eye(n)
        expected.append(.5*(np.trace(np.linalg.solve(H,D)) - alpha @ D @ alpha))
    np.testing.assert_allclose(estimate.gradient, expected, atol=1.e-7)
    np.testing.assert_allclose(estimate.logdet, np.linalg.slogdet(H)[1], atol=1.e-7)
    np.testing.assert_allclose(estimate.alpha, alpha, atol=1.e-9)
