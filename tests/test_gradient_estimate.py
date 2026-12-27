from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from schurilu import estimators, kernels, krylov


def kernel(n=16):
    X = np.random.default_rng(52).normal(size=(n, 2))
    return kernels.matrix(X, length_scale=[.7, 1.], noise=.35, amplitude=1.3, kind="matern52")


@pytest.mark.parametrize("width", [1, 5, 16])
@pytest.mark.parametrize("cv", [False, True])
def test_analytic_trace(width, cv):
    A = kernel()
    P = kernels.nystrom(A, rank=7)
    estimate = estimators.logdet_gradient(A, probes="basis", P=P, control_variate=cv,
                                          batch_size=width, tol=1.e-11)
    assert estimate.parameters == (("length_scale", 0), ("length_scale", 1), "amplitude", "noise")
    assert estimate.stderr is None
    assert estimate.relative_residuals.max() < 1.1e-11
    E = np.eye(A.shape[0])
    derivatives = [A.derivative("length_scale", axis=0), A.derivative("length_scale", axis=1),
                   A.derivative("amplitude"), A.derivative("noise")]
    target = [np.trace(np.linalg.solve(A @ E, D @ E)) for D in derivatives]
    np.testing.assert_allclose(estimate.value, target, atol=1.e-10)
    if cv:
        assert estimate.offset[-1] == P.gradient_trace("noise")
    else:
        np.testing.assert_array_equal(estimate.offset, 0.)


def test_exact_control_and_legacy_protocol():
    A = kernel(11).with_params(length_scale=.57)
    P = kernels.nystrom(A, rank=11)
    keys = ("length_scale", "amplitude", "noise")

    def actions(X):
        return tuple(P.derivative(k) @ X for k in keys)

    bridge = SimpleNamespace(solve=P.solve, factor=P.factor, derivatives=actions,
                             gradient_traces=lambda: [P.gradient_trace(k) for k in keys])
    for pre in [P, bridge]:
        result = estimators.logdet_gradient(A, probes=13, seed=87, P=pre, batch_size=6,
                                             parameters=["noise", "length_scale"],
                                             control_variate=True, tol=1.e-11)
        ref = np.array([P.gradient_trace("noise"), P.gradient_trace("length_scale")])
        assert result.stderr.max() < 1.e-9
        np.testing.assert_allclose(result.value, ref, atol=1.e-9)
        np.testing.assert_array_equal(result.probe_ids, np.arange(13))


def test_user_operators_and_solve_only():
    rng = np.random.default_rng(19)
    U = rng.normal(size=(9, 9)) + 1j*rng.normal(size=(9, 9))
    H = U @ U.conj().T + 4.*np.eye(len(U))
    R = U + U.conj().T
    M = SimpleNamespace(solve=lambda x: x/H.diagonal())
    result = estimators.logdet_gradient(H, derivatives={"a": R, "b": lambda x: x}, P=M,
                                         probes="basis", tol=1.e-10)
    np.testing.assert_allclose(result.value, [np.trace(np.linalg.solve(H, R)).real,
                                              np.trace(np.linalg.inv(H)).real], atol=1.e-10)
    with pytest.raises(TypeError, match="P.factor"):
        estimators.logdet_gradient(H, P=M, derivatives={"a": R}, control_variate=True)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("sparse", [False, True])
def test_single_precision_residual_and_tight_score(dtype, sparse):
    A = np.array([[3.]], dtype=dtype)
    if sparse:
        A = csr_matrix(A)
    options = dict(derivatives={"scale": A}, probes="basis", maxiter=3)
    loose = estimators.logdet_gradient(A, tol=1.e-6, **options)
    # Iterates use double precision for any tolerance.
    assert loose.relative_residuals[0] <= 1.e-15
    tight = estimators.logdet_gradient(A, tol=1.e-10, **options)
    assert tight.relative_residuals[0] <= 1.e-10
    np.testing.assert_allclose(tight.value, [1.], rtol=1.e-10)


def test_gradient_verifies_returned_solution(monkeypatch):
    def failed(A, B, **options):
        return np.zeros_like(B), 0
    monkeypatch.setattr(krylov, "pcg", failed)
    with pytest.raises(np.linalg.LinAlgError, match="residual"):
        estimators.logdet_gradient(np.eye(2), derivatives={"theta": np.eye(2)}, probes=2)


def test_errors():
    A = kernel()
    for params in [[], ["noise", "noise"], ["x"], ["missing"], [("x", 2)]]:
        with pytest.raises(ValueError):
            estimators.logdet_gradient(A, parameters=params)
    with pytest.raises(ValueError, match="match"):
        estimators.logdet_gradient(A, derivatives={"a": np.eye(2)})
    with pytest.raises(np.linalg.LinAlgError, match="converge"):
        estimators.logdet_gradient(A, maxiter=1)
    with pytest.raises(ValueError):
        estimators.logdet_gradient(A, derivatives={"a": np.full(A.shape, np.nan)})


@pytest.mark.parametrize("tol", [1.e-3, 1.e-5, 1.e-6, 1.e-7, 1.e-9])
@pytest.mark.parametrize("preconditioned", [False, True])
def test_single_precision_kernel_at_any_tolerance(tol, preconditioned):
    from schurilu import kernels

    X = np.random.default_rng(0).random((150, 2))
    options = dict(length_scale=.3, noise=.05)
    K = kernels.matrix(X, dtype=np.float32, **options)
    P = kernels.nystrom(K, rank=30) if preconditioned else None
    g = estimators.logdet_gradient(K, P=P, probes="basis", tol=tol)
    D = kernels.matrix(X, **options)
    dense = np.linalg.inv(D @ np.eye(150))
    exact = [np.trace(dense @ (D.derivative(k) @ np.eye(150))) for k in g.parameters]
    np.testing.assert_allclose(g.value, exact, rtol=max(1.e-4, 100*tol))
