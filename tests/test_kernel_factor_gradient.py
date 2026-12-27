import numpy as np
import pytest

from schurilu import kernels


@pytest.mark.parametrize("mode", ["fsai", "afn", "all"])
@pytest.mark.parametrize("name,axis", [("amplitude", None), ("noise", None),
                                      ("length_scale", 0), ("length_scale", 1)])
def test_fixed_support_derivatives(mode, name, axis):
    n = 15
    rng = np.random.default_rng(99)
    X = rng.normal(size=(n, 2))
    X[2] = X[7]
    K = kernels.matrix(X, length_scale=[.5, 1.7], noise=.35, amplitude=1.1, kind="matern32")
    ids = None if mode == "fsai" else rng.permutation(n)[:5 if mode == "afn" else n]
    pattern = kernels.neighbor_pattern(K, 3, landmarks=ids)

    def setup(h):
        key = getattr(K, name)
        if axis is None:
            key = key + h
        else:
            key = key.copy()
            key[axis] += h
        fn = kernels.fsai if mode == "fsai" else kernels.afn
        return fn(K.with_params(**{name:key}), pattern=pattern, jitter=.02, batch_size=3)

    P, h = setup(0.), 1.e-5
    plus, minus = setup(h), setup(-h)
    D = P.derivative(name, axis=axis)
    for x in [X[:, 0], X, X[:, :1], X[:, :0], X*(1.-1j)]:
        expected = ((plus @ x) - (minus @ x))/(2*h)
        np.testing.assert_allclose(D @ x, expected, rtol=2.e-6, atol=1.e-8)
        expected_inverse = (plus.solve(x) - minus.solve(x))/(2*h)
        np.testing.assert_allclose(-P.solve(D @ P.solve(x)), expected_inverse,
                                   rtol=2.e-6, atol=1.e-8)
    ref = (plus.logdet() - minus.logdet())/(2*h)
    np.testing.assert_allclose(D.logdet_derivative(), ref, atol=2.e-8)
    np.testing.assert_allclose(P.gradient_trace(name, axis=axis),
                               np.trace(P.solve(D @ np.eye(n))), atol=1.e-11)
    if mode == "all":
        np.testing.assert_allclose(D @ X, K.derivative(name, axis=axis) @ X, atol=1.e-10)


def test_parameter_rejection():
    A = kernels.matrix(np.arange(8.)[:, None], noise=.3)
    P = kernels.fsai(A)
    for key in ["x", "xy", "missing"]:
        with pytest.raises(ValueError):
            P.derivative(key)


@pytest.mark.parametrize("landmarks", [None, [1], [1, 0]])
def test_fp32_noise_survives_factorization(landmarks):
    # The signal diagonal rounds 1 + noise back to 1 in single precision.
    noise = 1.e-8
    K = kernels.matrix(np.zeros((2, 1), dtype=np.float32), noise=noise)
    P = kernels.fsai(K) if landmarks is None else kernels.afn(K, landmarks=landmarks)
    contrast = np.array([1., -1.])
    np.testing.assert_allclose(P.solve(contrast), contrast / noise, rtol=3.e-8)
    np.testing.assert_allclose(P.logdet(), np.log(noise * (2. + noise)), atol=3.e-8)
    np.testing.assert_allclose(P.gradient_trace("noise"), 1./noise + 1./(2. + noise),
                               rtol=3.e-8)


@pytest.mark.parametrize("amplitude,noise", [(1.e154, .2), (0., np.nextafter(0., 1.))])
def test_representable_extreme_diagonals(amplitude, noise):
    K = kernels.matrix(np.array([[0.], [100.]]), amplitude=amplitude, noise=noise)
    scale = amplitude**2 + noise
    x = np.array([1., -1.])
    with np.errstate(over="raise", invalid="raise"):
        for P in (kernels.fsai(K), kernels.afn(K, landmarks=[0]), kernels.nystrom(K, rank=2)):
            np.testing.assert_allclose(P.solve(scale * x), x, rtol=1.e-13)
            np.testing.assert_allclose(P.logdet(), 2.*np.log(scale), atol=1.e-12)
