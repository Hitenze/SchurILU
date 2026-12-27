import numpy as np
import pytest

import schurilu as si
from schurilu import kernels, estimators as est


def data(n):
    rng = np.random.default_rng(91)
    X = rng.normal(size=(n, 2))
    return kernels.matrix(X, length_scale=.67, amplitude=1.3, noise=.6), rng.normal(size=n)


@pytest.mark.parametrize("base", [0, 2, 5])
@pytest.mark.parametrize("cv", [False, True])
def test_enumerate_to_dense(base, cv):
    n = 8
    K, y = data(n)
    P = kernels.nystrom(K, rank=4, jitter=1.e-5) if cv else None
    depths = np.arange(base+1, n+1)
    result = est.ptss_loss(K, y, base=base, maxiter=n, P=P, control_variate=cv,
                           probabilities=np.ones(n-base), depths=depths,
                           probes="basis", batch_size=7)
    H = K @ np.eye(n)
    alpha = np.linalg.solve(H, y)
    target = .5*(np.linalg.slogdet(H)[1] + y @ alpha + n*np.log(2.*np.pi))
    ref = []
    for key in result.parameters:
        D = K.derivative(key) @ np.eye(n)
        ref.append(.5*(np.trace(np.linalg.solve(H,D)) - alpha @ D @ alpha))
    np.testing.assert_allclose(result.alpha, alpha, atol=1.e-10)
    np.testing.assert_allclose(result.loss, target, atol=1.e-10)
    np.testing.assert_allclose(result.gradient, ref, atol=1.e-10)
    np.testing.assert_allclose(result.logdet, np.linalg.slogdet(H)[1], atol=1.e-10)
    np.testing.assert_allclose(result.quadratic, y @ alpha, atol=1.e-10)
    assert result.seed is None
    assert result.draws.shape == (len(depths), 4)


def test_expectation_at_incomplete_endpoint():
    n, k = 17, 5
    K, y = data(n)
    Z = np.random.default_rng(0).normal(size=(n, 6))
    result = est.ptss_loss(K, y, base=1, maxiter=k, depths=[2, 3, 4, 5],
                           probes=Z, batch_size=3, tol=0.)
    logdet = est.logdet(K, probes=Z, m=k)
    X, _ = si.pcg(K, Z, method="pseudo", tol=0., maxiter=k)
    a, _ = si.pcg(K, y, tol=0., maxiter=k)
    target = [.5*(logdet.value + y @ a + n*np.log(2.*np.pi))]
    for name in result.parameters:
        D = K.derivative(name)
        target.append(.5*(np.sum(X*(D @ Z))/Z.shape[1] - a @ (D @ a)))
    np.testing.assert_allclose(result.plan.probabilities @ result.draws, target, atol=5.e-11)
    np.testing.assert_allclose(result.data_terms[0, 0], y @ si.pcg(K, y, maxiter=1)[0])


def test_replay_and_zero_y():
    A, y = data(12)
    opts = dict(base=3, maxiter=7, probes=5, seed=57)
    out = est.ptss_loss(A, y*0., gradient=False, nsamples=9, **opts)
    again = est.ptss_loss(A, y*0., gradient=False, depths=out.plan.depths, **opts)
    np.testing.assert_array_equal(out.draws, again.draws)
    np.testing.assert_allclose(out.quadratic, 0.)
    np.testing.assert_allclose(out.logdet, est.ptss_logdet(A, nsamples=9, **opts).value)
    assert out.gradient.size == out.data_steps == out.pcg_steps.sum() == 0


def test_observation_precision_is_independent_of_probe_precision():
    A = np.eye(1, dtype=np.float32)
    y = np.array([1.e-50])
    result = est.ptss_loss(A, y, base=0, maxiter=1, probes="basis", derivatives={"noise": A})
    np.testing.assert_allclose(result.alpha, y, atol=0.)
    np.testing.assert_allclose(result.quadratic, y @ y, atol=0.)
    np.testing.assert_allclose(result.data_terms[1, 1], -(y @ y), atol=0.)


def test_nonfinite_corrected_coefficients_are_rejected():
    # The observation quadratic and logdet corrections both fit in float64.
    with pytest.raises(FloatingPointError, match="correction"):
        est.ptss_loss(np.array([[1.e-200]]), [1.e-180], base=0, maxiter=2,
                      depths=[1], probabilities=[1.e-300, 1.], gradient=False, probes="basis")
    # The mean is representable here even though the unscaled sum overflows.
    out = est.ptss_loss(np.array([[1.e-200]]), [1.e-180], base=0, maxiter=2,
                        depths=[1, 1], probabilities=[1.e-288, 1.], gradient=False, probes="basis")
    np.testing.assert_allclose(out.alpha/1.e308, [1.])


def test_bad_observations_and_loss_options():
    A, y = data(5)
    for obs in [y[:-1], y[:, None], y+1j*y, np.full_like(y, np.inf)]:
        with pytest.raises(ValueError):
            est.ptss_loss(A, obs, base=2, maxiter=3)
    with pytest.raises(ValueError):
        est.ptss_loss(A, y, base=2, maxiter=3, gradient=False, control_variate=True)
    with pytest.raises(TypeError):
        est.ptss_loss(np.eye(5, dtype=complex), y, base=2, maxiter=3, gradient=False)
