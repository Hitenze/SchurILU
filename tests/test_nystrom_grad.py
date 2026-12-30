"""General fixed-rank Nyström differentials, including the discarded subspace."""
import warnings

import numpy as np
import pytest

from schurilu import kernels


@pytest.mark.parametrize("name", ["amplitude", "length_scale", "noise"])
@pytest.mark.parametrize("mode", ["full", "repeated", "cutoff", "zero"])
def test_differentiate_preconditioner(name, mode):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(30, 2))
    ids = np.arange(8)
    if mode == "repeated":
        X[:3] = X[0]
    jitter = .031 if mode == "full" else 0.
    rtol = .23 if mode == "cutoff" else None
    K = kernels.matrix(X, length_scale=1.5, amplitude=0. if mode == "zero" else 1.3, noise=.25)

    def setup(t):
        param = {name: getattr(K, name) + t}
        return kernels.nystrom(K.with_params(**param), landmarks=ids, jitter=jitter, rtol=rtol)

    P = setup(0.)
    if mode == "cutoff":
        assert 0 < P.effective_rank < len(ids)
    if mode == "repeated":
        assert P.effective_rank == 6
    dP = P.derivative(name)
    h = 5.e-6
    if mode == "zero" and name == "amplitude":
        np.testing.assert_allclose(dP @ X, 0.)
        assert dP.logdet_derivative() == 0.
        return
    plus, minus = setup(h), setup(-h)
    assert plus.effective_rank == minus.effective_rank
    for B in [rng.normal(size=len(X)), X, X[:, :1], X + 1j*X[::-1], X[:, :0]]:
        actual = dP @ B
        expected = (plus @ B - minus @ B) / (2*h)
        assert actual.shape == B.shape
        np.testing.assert_allclose(actual, expected, atol=2.e-7, rtol=2.e-6)
    ref = (plus.logdet() - minus.logdet()) / (2*h)
    np.testing.assert_allclose(dP.logdet_derivative(), ref, atol=2.e-7)
    np.testing.assert_allclose(P.gradient_trace(name), np.trace(P.solve(dP @ np.eye(len(X)))),
                               atol=1.e-10)


def test_invalid_derivatives():
    P = kernels.nystrom(kernels.matrix(np.eye(6), noise=.5), rank=3)
    with pytest.raises(ValueError):
        P.derivative("missing")
    with pytest.raises(ValueError):
        P.derivative("noise", axis=0)
    with pytest.raises(ValueError):
        P.derivative("amplitude") @ np.ones(7)


def test_eigenvalue_on_the_cutoff():
    # W has the eigenvalues 0, 1 and 2.
    K = kernels.matrix(np.array([[0.], [0.], [99.], [98.]]), noise=.1)
    P = kernels.nystrom(K, landmarks=[0, 1, 2], rtol=.5)
    assert P.effective_rank == 1
    with pytest.raises(ValueError, match="threshold"):
        P.derivative("length_scale")


def test_landmarks_close_together():
    # Reference values from 60 digits with the same number of eigenvalues.
    X = np.linspace(.05, .95, 12)[:, None]**1.3
    X[1] = X[0] + 3e-8
    K = kernels.matrix(X, length_scale=.2, noise=.1)
    ids = [0, 1, 5, 9]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P = kernels.nystrom(K, landmarks=ids)
        assert P.effective_rank == 3
        np.testing.assert_allclose(P.gradient_trace("length_scale"), 2.6772507854246133,
                                   rtol=1e-10)
    P = kernels.nystrom(K, landmarks=ids, rtol=0.)
    assert P.effective_rank == 4
    with pytest.warns(RuntimeWarning, match="correct digit"):
        P.derivative("length_scale")    # -3.47 exactly, about -4.2 here


def test_noise_derivative_on_its_cutoff():
    x = np.array([[0.], [1e-6], [2.]])
    small = np.linalg.eigvalsh(kernels.matrix(x[:2]).block([0, 1], [0, 1]))[0]
    k = kernels.matrix(x, noise=small / 1e-9)
    p = kernels.nystrom(k, landmarks=[0, 1])
    if abs(small - 1e-9 * k.noise) <= 4 * np.spacing(small):
        for name in ("noise", "length_scale"):
            with pytest.raises(ValueError, match="threshold"):
                p.derivative(name)
    # A cutoff of the user does not move with the noise.
    p = kernels.nystrom(k, landmarks=[0, 1], rtol=small / 2.)
    assert np.isfinite(p.derivative("noise").logdet_derivative())
