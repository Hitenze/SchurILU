from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from schurilu import estimators, kernels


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
    assert np.isnan(estimate.stderr).all()
    E = np.eye(A.shape[0])
    derivatives = [A.derivative("length_scale", axis=0), A.derivative("length_scale", axis=1),
                   A.derivative("amplitude"), A.derivative("noise")]
    target = [np.trace(np.linalg.solve(A @ E, D @ E)) for D in derivatives]
    np.testing.assert_allclose(estimate.value, target, atol=1.e-10)
    if cv:
        assert estimate.offset[-1] == P.gradient_trace("noise")
    else:
        np.testing.assert_array_equal(estimate.offset, 0.)


@pytest.mark.parametrize("build", [lambda A: kernels.nystrom(A, rank=12),
                                   lambda A: kernels.afn(A, rank=4, neighbors=3, seed=91),
                                   lambda A: kernels.fsai(A, neighbors=3)])
def test_control_variates_keep_the_value(build):
    X = np.random.default_rng(44).uniform(size=(12, 2))
    A = kernels.matrix(X, kind="matern32", noise=.31, length_scale=.26)
    options = dict(P=build(A), parameters=["noise", "length_scale"], tol=1.e-11)
    H = A @ np.eye(12)
    exact = [np.trace(np.linalg.solve(H, A.derivative(k) @ np.eye(12)))
             for k in options["parameters"]]
    basis = estimators.logdet_gradient(A, probes="basis", control_variate=True, **options)
    np.testing.assert_allclose(basis.value, exact, atol=1.e-8)
    plain = estimators.logdet_gradient(A, probes=40, seed=7, **options)
    control = estimators.logdet_gradient(A, probes=40, seed=7, control_variate=True, **options)
    assert np.all(control.stderr < .5*plain.stderr)
    np.testing.assert_array_equal(control.probe_ids, np.arange(40))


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
def test_single_precision_reaches_a_tight_tolerance(dtype, sparse):
    A = np.array([[3.]], dtype=dtype)
    if sparse:
        A = csr_matrix(A)
    options = dict(derivatives={"scale": A}, probes="basis", maxiter=3)
    tight = estimators.logdet_gradient(A, tol=1.e-10, **options)
    np.testing.assert_allclose(tight.value, [1.], rtol=1.e-10)


def test_solves_share_a_block():
    """Block PCG solves a problem that stops separate recurrences."""
    X = np.random.default_rng(3).random((600, 2))
    A = kernels.matrix(X, kind="matern32", length_scale=.3, noise=1e-4)
    result = estimators.logdet_gradient(A, parameters=["noise"], probes=8, maxiter=400)
    exact = np.trace(np.linalg.inv(A @ np.eye(600)))
    assert abs(result.value[0] - exact) < 5*result.stderr[0]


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


def test_parameters_of_a_custom_kernel():
    def values(X, Y, *, length_scale):
        return 2. * np.exp(-((X[:, None] - Y)**2).sum(2) / length_scale**2)

    def gain(X, Y, *, length_scale):
        return values(X, Y, length_scale=length_scale) / 2.

    kind = kernels.CustomKernel(values, name="gain", symmetric=True, derivatives={"gain": gain})
    K = kernels.matrix(np.random.default_rng(0).uniform(size=(12, 2)), kind=kind, noise=.1)
    g = estimators.logdet_gradient(K, probes="basis", tol=1e-11)
    assert g.parameters == ("amplitude", "noise", "gain")
    A, D = (B @ np.eye(12) for B in (K, K.derivative("gain")))
    assert g.value[2] == pytest.approx(np.trace(np.linalg.solve(A, D)))


def test_complex_derivative_of_a_real_matrix():
    D = np.array([[1., 1j], [-1j, 1.]])
    g = estimators.logdet_gradient(np.diag([2., 4.]), derivatives={"a": D}, probes="basis")
    assert g.value == pytest.approx([.75])
