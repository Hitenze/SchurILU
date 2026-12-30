"""General fixed-rank Nyström differentials, including the discarded subspace."""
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
