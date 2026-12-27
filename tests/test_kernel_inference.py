"""Public composition of sparse/landmark factors, PTSS and the estimator APIs."""
import sys
import numpy as np
import pytest

from schurilu import kernels, estimators as est


def test_only_requested_storage_uses_ptss(monkeypatch):
    X = np.eye(2)
    monkeypatch.setitem(sys.modules, "ptss", None)
    for storage in ["h2", "hss"]:
        with pytest.raises(ImportError, match="ptss_cext"):
            kernels.matrix(X, storage=storage, engine="ptss")
        with pytest.raises(ValueError, match="self-covariance"):
            kernels.matrix(X, X, storage=storage, engine="ptss")
    assert kernels.matrix(X).storage == "blocked"


@pytest.mark.parametrize("storage", ["h2", "hss"])
def test_optional_factory(storage):
    pytest.importorskip("ptss")
    X = np.linspace(0., 1., 122)[:, None]
    B = np.column_stack([X, np.cos(X)])
    opt = dict(kind="matern32", length_scale=.11, amplitude=.7, noise=.05)
    K = kernels.matrix(X, storage=storage, engine="ptss", compression_tol=1.e-8, leaf_size=16,
                       nthreads=1, **opt)
    expected = kernels.matrix(X, **opt)
    np.testing.assert_allclose(K @ B, expected @ B, atol=2.e-6, rtol=2.e-6)


@pytest.mark.parametrize("kind", ["afn", "fsai", "native-afn", "native-nystrom"])
def test_control_variates_target_physical_gradients(kind):
    n = 12
    rng = np.random.default_rng(44)
    X = rng.uniform(size=(n, 2))
    y = rng.normal(size=n)
    args = dict(kind="matern32", noise=.31, length_scale=.26)
    A = kernels.matrix(X, **args)
    extra = {}
    if kind.startswith("native"):
        pytest.importorskip("ptss")
        from schurilu.kernels import ptss
        P = ptss.preconditioner(X, rank=4, lfil=3 if kind == "native-afn" else 0,
                                 nthreads=1, **args)
        extra["logdet_P"] = P.dense_logdet(max_bytes=16384)
    elif kind == "afn":
        P = kernels.afn(A, rank=4, neighbors=3, seed=91)
    else:
        P = kernels.fsai(A, neighbors=3)
    H = A @ np.eye(n)
    alpha = np.linalg.solve(H, y)
    estimate = est.ptss_loss(A, y, P=P, probes="basis", base=3, maxiter=n,
                             control_variate=True, depths=np.arange(4, n+1),
                             probabilities=np.ones(n-3), tol=1.e-11, **extra)
    expected = []
    for name in estimate.parameters:
        D = A.derivative(name) @ np.eye(n)
        expected.append(.5*(np.trace(np.linalg.solve(H,D)) - alpha @ D @ alpha))
    np.testing.assert_allclose(estimate.gradient, expected, atol=1.e-7)
    np.testing.assert_allclose(estimate.logdet, np.linalg.slogdet(H)[1], atol=1.e-7)
    np.testing.assert_allclose(estimate.alpha, alpha, atol=1.e-9)
