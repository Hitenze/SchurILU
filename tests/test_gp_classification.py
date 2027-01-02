"""Dense moment and independent probability integrals for GP classification."""

import pickle

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit, ndtr, softmax

from schurilu import kernels
from schurilu.gp._classification import ClassPrediction, GPClassifier, _binary, fit_classifier


def reference(X, y, Z, length, amplitude, noise, alpha):
    def cov(T):
        distance = ((X[:, None] - T[None, :])/length)**2
        return amplitude**2*np.exp(-.5*distance.sum(axis=2))

    C = cov(Z)
    means, variances, weights = [], [], []
    for label in np.unique(y):
        shape = (y == label).astype(float) + alpha
        diag = np.log1p(1./shape)
        target = np.log(shape) - .5*diag
        A = cov(X) + np.diag(noise + diag)
        w = np.linalg.solve(A, target)
        means.append(C.T @ w)
        variances.append(amplitude**2 - np.sum(C * np.linalg.solve(A, C), axis=0))
        weights.append(w)
    return np.column_stack(means), np.column_stack(variances), np.column_stack(weights)


@pytest.mark.parametrize("rank", [None, 6])
def test_binary_dirichlet_moments_and_probability(rank):
    X = np.linspace(-1., 1., 16)[:, None]
    X[0] = X[1]
    y = np.where(X[:, 0] > 0., 20, -3)
    Z = np.linspace(-1.1, 1.1, 7)[:, None]
    K = kernels.matrix(X, length_scale=.42, amplitude=1.2, noise=.05, block_size=3)
    model = fit_classifier(K, y, alpha=.03, rank=rank, seed=18, tol=1.e-11)
    assert isinstance(model, GPClassifier) and not model.coefficients.flags.writeable
    np.testing.assert_array_equal(model.classes, [-3, 20])
    out = model.predict(Z, batch_size=3)
    assert isinstance(out, ClassPrediction) and out.info["integration"] == "gauss_legendre"
    mean, var, weights = reference(X, y, Z, .42, 1.2, .05, .03)
    np.testing.assert_allclose(model.coefficients, weights, atol=1.e-9)
    np.testing.assert_allclose(out.mean, mean, atol=1.e-9)
    np.testing.assert_allclose(out.variance, var, atol=1.e-9)
    ref = []
    for mu, sd in zip(mean[:, 1]-mean[:, 0], np.sqrt(var.sum(axis=1))):
        integral = quad(lambda t: expit(mu+sd*t)*np.exp(-.5*t*t)/np.sqrt(2.*np.pi), -12., 12.)
        ref.append(integral[0])
    np.testing.assert_allclose(out.probabilities[:, 1], ref, atol=1.e-9)
    np.testing.assert_allclose(out.probabilities.sum(axis=1), 1.)
    np.testing.assert_array_equal(out.labels[[0, -1]], [-3, 20])


def test_binary_small_tail_is_independent_of_class_order():
    X = np.array([[0.], [1.]])
    K = kernels.matrix(X, length_scale=.01, amplitude=10., noise=.1)
    model = fit_classifier(K, [0, 1], alpha=1.e-80)
    pred = model.predict(X)
    # Reversing the two nearly deterministic logits must preserve both tails.
    assert 0. < pred.probabilities[0, 1] < np.finfo(float).eps
    np.testing.assert_allclose(pred.probabilities[0], pred.probabilities[1, ::-1],
                               rtol=1.e-12, atol=0.)


def test_multiclass_probabilities_against_tensor_quadrature():
    rng = np.random.default_rng(612)
    X = rng.normal(size=(18, 2))
    Z = rng.normal(size=(4, 2))
    y = np.repeat(["red", "blue", "gold"], 6)
    length = np.array([.55, .95])
    K = kernels.matrix(X, length_scale=length, amplitude=.8)
    model = fit_classifier(K, y, rank=7, seed=5, tol=1.e-10)
    np.testing.assert_array_equal(model.classes, ["blue", "gold", "red"])
    mean, var, _ = reference(X, y, Z, length, .8, 0., .01)
    out = model.predict(Z, samples=2048, batch_size=1)
    np.testing.assert_allclose(out.mean, mean, atol=1.e-9)
    np.testing.assert_allclose(out.variance, var, atol=1.e-9)

    z, w = np.polynomial.hermite_e.hermegauss(16)
    grid = np.stack(np.meshgrid(z, z, z, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = np.einsum("i,j,k->ijk", w, w, w).ravel()
    weights /= weights.sum()
    ref = np.array([weights @ softmax(mu + grid*np.sqrt(v), axis=1) for mu, v in zip(mean, var)])
    assert np.all(np.abs(out.probabilities-ref) < 6*out.probability_error + 1.e-6)
    np.testing.assert_allclose(out.probabilities.sum(axis=1), 1., atol=1.e-14)
    again = model.predict(Z, samples=2048, batch_size=3).probabilities
    np.testing.assert_allclose(again, out.probabilities, atol=1.e-10)
    assert not np.allclose(model.predict(Z, samples=2048, seed=99).probabilities, again)
    np.testing.assert_array_equal(out.labels, model.classes[out.probabilities.argmax(axis=1)])


def test_zero_signal_and_common_preconditioner_noise():
    x = np.linspace(0., 1., 9)[:, None]
    K = kernels.matrix(x, amplitude=0.)
    seen = []

    def factory(A):
        seen.append(A.noise)
        return kernels.nystrom(A, rank=3)

    model = fit_classifier(K, np.arange(9)%3, alpha=1.e-300, preconditioner=factory)
    np.testing.assert_allclose(seen, [np.log(2.)])
    pred = model.predict(x, samples=37)
    np.testing.assert_array_equal(pred.variance, 0.)
    np.testing.assert_array_equal(pred.mean, 0.)
    np.testing.assert_allclose(pred.probabilities, 1./3.)
    np.testing.assert_array_equal(pred.probability_error, 0.)
    assert model.predict(x[:0]).labels.size == 0


def test_bounded_prediction_batches(monkeypatch):
    n = 21
    X = np.arange(n)[:, None]/n
    K = kernels.matrix(X, kind="matern32", block_size=4, length_scale=.2)
    block = kernels.KernelOperator.block
    widths = []

    def tracked(self, rows, cols, **kw):
        value = block(self, rows, cols, **kw)
        widths.append(value.shape[1])
        return value

    monkeypatch.setattr(kernels.KernelOperator, "block", tracked)
    model = fit_classifier(K, X[:, 0] > .5, rank=0)
    model.predict(X, batch_size=5)
    assert widths == [5, 5, 5, 5, 1]


@pytest.mark.parametrize("labels", [np.ones(6), np.arange(4), np.arange(6)[:, None],
                                    np.full(6, np.nan), np.arange(6)+.1, np.arange(6)+1.j,
                                    np.full(6, 2**63, dtype=np.uint64),
                                    np.array(["a", "b", None]*2, dtype=object),
                                    np.array(["a", 1]*3, dtype=object),
                                    np.array([1, 2**70]*3, dtype=object),
                                    ["a", float("nan")]*3, [1, "1", "a"]*2, ["a", None]*3])
def test_bad_labels(labels):
    K = kernels.matrix(np.arange(6.)[:, None])
    with pytest.raises(ValueError):
        fit_classifier(K, labels)


def test_failed_solve_and_invalid_prediction():
    X = np.linspace(-1., 1., 11)[:, None]
    y = np.arange(11)%2
    K = kernels.matrix(X)
    with pytest.raises(np.linalg.LinAlgError, match="GP PCG"):
        fit_classifier(K, y, maxiter=1)
    with pytest.raises(ValueError, match="alpha"):
        fit_classifier(K, y, alpha=0.)
    model = fit_classifier(K, y)
    for key in ("samples", "quadrature", "batch_size"):
        with pytest.raises(ValueError, match=key):
            model.predict(X, **{key: 0})
    with pytest.raises(ValueError, match="coordinates"):
        model.predict(np.ones((2, 3)))


def test_shared_physical_kernel_training():
    from schurilu.gp._classification import classification_loss

    X = np.linspace(-1., 1., 8)[:, None]
    y = np.where(X[:, 0] > 0., "B", "A")
    K = kernels.matrix(X, length_scale=.28, noise=.1, amplitude=.7)
    settings = dict(probes="basis", m=8, control_variate=True)
    score = classification_loss(K, y, rank=3, tol=1.e-10, **settings)

    def value(theta):
        ell, amplitude, noise = theta
        A = amplitude**2*np.exp(-.5*((X-X.T)/ell)**2) + noise*np.eye(len(X))
        loss = 0.
        for label in np.unique(y):
            a = .01+(y == label)
            d = np.log1p(1./a)
            rhs = np.log(a)-.5*d
            system = A + np.diag(d)
            loss += .5*(len(X)*np.log(2.*np.pi) + np.linalg.slogdet(system)[1]
                        + rhs @ np.linalg.solve(system, rhs))
        return loss

    start = np.array([.28, .7, .1])
    np.testing.assert_allclose(score.loss, value(start), atol=1.e-8)
    grad = [(value(start+h)-value(start-h))/2.e-5 for h in 1.e-5*np.eye(3)]
    np.testing.assert_allclose(score.gradient, grad, atol=1.e-7, rtol=1.e-7)
    config = dict(parameters="amplitude", max_steps=3, bounds={"amplitude": (.5, 4.)}, **settings)
    model = fit_classifier(K, y, rank=3, tol=1.e-10, optimize=config)
    history = model.training
    assert history.final.loss < history.initial.loss and K.amplitude == .7
    final = model.kernel.amplitude
    np.testing.assert_allclose(history.final.loss, value([.28, final, .1]), atol=1.e-8)
    _, _, weights = reference(X, y, X, .28, final, .1, .01)
    np.testing.assert_allclose(model.coefficients, weights, atol=1.e-8)
    np.testing.assert_array_equal(model.predict(X).labels, y)


@pytest.mark.parametrize("values", [["cat", "dog"], [3, -2], [True, False]])
def test_object_labels(values):
    X = np.arange(6.)[:, None]
    K = kernels.matrix(X, noise=.1)
    labels = np.array(values*3, dtype=object)
    model = fit_classifier(K, labels)
    expected = fit_classifier(K, values*3)
    np.testing.assert_array_equal(model.classes, expected.classes)
    assert model.classes.dtype == expected.classes.dtype
    np.testing.assert_array_equal(model.predict(X).labels, expected.predict(X).labels)


def test_binary_probability_with_any_latent_scale():
    mu = np.array([0., -.3, 2., -40., -300.])
    sd = np.array([0., 1.e-9, .2, 1., 4., 12., 60., 1.e3, 1.e7])
    M, S = (a.ravel() for a in np.meshgrid(mu, sd))
    mean = np.column_stack((np.zeros_like(M), M))
    prob, error = _binary(mean, np.column_stack((S*S, 0*S)), 16, 7)
    exact = np.empty(len(M))
    for i, (m, s) in enumerate(zip(-abs(M), S)):
        if s < 100.:
            # The trapezoidal rule converges geometrically at this spacing.
            z = np.linspace(-10., 70., 400001)
            exact[i] = np.exp(-np.logaddexp(0., -(m + s*z)) - .5*z*z).sum()*(z[1] - z[0])
            exact[i] /= np.sqrt(2.*np.pi)
        else:
            # Two terms of the expansion around a step function.
            density = np.exp(-.5*(m/s)**2)/np.sqrt(2.*np.pi)
            exact[i] = ndtr(m/s) - np.pi**2/6.*m*density/s**3
    smaller = np.where(M > 0., prob[:, 0], prob[:, 1])
    np.testing.assert_allclose(smaller, exact, rtol=1.e-11)
    assert np.all(error <= 1.e-10)
    np.testing.assert_allclose(prob.sum(axis=1), 1.)


@pytest.mark.parametrize("classes", [2, 3])
def test_pickle(classes):
    X = np.random.default_rng(0).random((30, 1))
    model = fit_classifier(kernels.matrix(X, length_scale=.2, noise=.1),
                           (classes*X[:, 0]).astype(int))
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(again.predict(X).probabilities, model.predict(X).probabilities)


def test_batch_size_of_a_small_integer_type():
    X = np.linspace(0., 1., 40)[:, None]
    K = kernels.matrix(X, length_scale=.2, noise=.05)
    points = np.linspace(0., 1., 130)[:, None]
    for labels in (X[:, 0] > .5, np.digitize(X[:, 0], [.3, .6])):
        model = fit_classifier(K, labels)
        np.testing.assert_allclose(model.predict(points, batch_size=np.int8(64)).probabilities,
                                   model.predict(points).probabilities, atol=1e-12)
