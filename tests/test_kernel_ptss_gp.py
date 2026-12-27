"""PTSS regression, classification, randomized training and optimizer checks."""

import sys

import numpy as np
import pytest

from schurilu.kernels import matrix, ptss


@pytest.fixture(scope="module")
def backend():
    return pytest.importorskip("ptss")


@pytest.mark.parametrize("options,match", [
    (dict(exact=1), "exact"),
    (dict(exact=True, rank=2), "exact"),
    (dict(matvec="gpu"), "matvec"),
    (dict(lfil=1), "rank"),
    (dict(niter=0), "niter"),
    (dict(nvec=-2), "nvec"),
    (dict(seed=2**33), "seed"),
    (dict(sampling=(1, 2)), "Sampling"),
    (dict(sampling=ptss.Sampling(5, 4)), "maxits"),
    (dict(sampling=ptss.Sampling(0, 4, nsamples=0)), "nsamples"),
    (dict(sampling=ptss.Sampling(1, 4, reorth=-1)), "reorth"),
    (dict(sampling=ptss.Sampling(2, 4, pdf=[1., 2., 3.])), "pdf"),
    (dict(sampling=ptss.Sampling(1, 4, pdf=[0., 0., 2., 1.])), "pdf"),
])
def test_training_validation(options, match):
    with pytest.raises((TypeError, ValueError, OverflowError), match=match):
        ptss.gpr(np.ones((10, 1)), np.zeros(10), **options)


def test_validation_and_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "ptss", None)
    x = np.arange(24.).reshape(6, 4)
    with pytest.raises(ImportError, match="ptss_cext"):
        ptss.gpr(x, x[:, 0])
    with pytest.raises(ValueError, match="dimension|coordinate"):
        ptss.gpr(x, x[:, 0], matvec="h2")
    with pytest.raises(ValueError, match="finite"):
        ptss.gpr(x, np.full(6, np.nan))
    with pytest.raises(ValueError, match="labels"):
        ptss.gpc(x, x[:, 0])
    with pytest.raises(ValueError, match="two classes"):
        ptss.gpc(x, ["cat"] * 6)


def test_exact_regression_against_dense_covariance(backend):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(23, 2))
    y = np.sin(2 * x[:, 0]) + .15 * x[:, 1]
    z = rng.normal(size=(3, 2))
    model = ptss.gpr(x, y, kind="matern32", exact=True)
    raw = np.array([.26, -.1, -1.4])
    loss, grad = model.loss_grad(raw)
    ell, f, noise = np.logaddexp(0., raw)
    np.testing.assert_allclose(model.physical_params(raw), [ell, f, noise])
    opts = dict(kind="matern32", length_scale=ell, amplitude=f)
    k = matrix(x, noise=noise, **opts).block(slice(None), slice(None))
    cross = matrix(z, x, **opts).block(slice(None), slice(None))
    alpha = np.linalg.solve(k, y)
    loglike = .5 * (y @ alpha + np.linalg.slogdet(k)[1] + len(y) * np.log(2. * np.pi))
    np.testing.assert_allclose(loss, loglike, atol=1.e-11)
    for j, h in enumerate(np.eye(3) * 1.e-5):
        central = (model.loss_grad(raw + h)[0] - model.loss_grad(raw - h)[0]) / 2.e-5
        np.testing.assert_allclose(grad[j], central, atol=1.e-8)
    x.fill(0.)
    y.fill(1.)
    assert not model.X.flags.writeable
    with pytest.raises(AttributeError):
        model.kind = "gaussian"
    prediction = model.predict(z, raw)
    expected_variance = f*f + noise - np.diag(cross @ np.linalg.solve(k, cross.T))
    np.testing.assert_allclose(prediction.mean, cross @ alpha, atol=1.e-11)
    np.testing.assert_allclose(prediction.variance, expected_variance, atol=1.e-11)


def training(task, dtype):
    rng = np.random.default_rng(26)
    x = rng.normal(size=(32, 2)).astype(dtype)
    z = rng.normal(size=(5, 2)).astype(dtype)
    if task == "gpr":
        labels = np.sin(x[:, 0])
        y = labels
    else:
        labels = rng.integers(0, 3, size=len(x), dtype=np.int64)
        y = np.array(["amber", "blue", "green"])[labels]
    return x, y, z, labels


@pytest.mark.parametrize("task", ["gpr", "gpc"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["exact", "slq", "ptss"])
def test_training_and_prediction_match_ptss(backend, task, dtype, mode):
    x, y, z, labels = training(task, dtype)
    extra, native_extra = {}, {}
    if mode == "ptss":
        pdf = np.arange(1, 8, dtype=dtype)
        extra = dict(sampling=ptss.Sampling(2, 7, nsamples=4, seed=51, reorth=3, pdf=pdf))
        native_extra = dict(ptss_minits=2, ptss_maxits=7, ptss_nsamples=4, ptss_seed=51,
                            ptss_reorth=3, ptss_pdf=pdf)
    rank = 0 if mode == "exact" else 6
    lfil = 4 if mode == "ptss" else 0
    model = getattr(ptss, task)(x, y, kind="matern52", exact=mode == "exact", rank=rank,
                                lfil=lfil, niter=7, nvec=4, seed=47, **extra)
    assert model.method == mode
    config = dict(kernel_type=3, exact_gp=int(mode == "exact"), afn_rank=rank,
                  afn_lfil=lfil, mvtype=2)
    data = np.ascontiguousarray(x.T)
    direct = getattr(backend, task + "problem").setup(
        data=data, label=labels, niter=7, nvec=4, seed=47, **native_extra, **config)
    raw = np.linspace(-.35, .12, model.nparams).astype(dtype)
    expected, expected_grad = direct.grad(raw)
    loss, grad = model.loss_grad(raw)
    np.testing.assert_allclose(loss, expected)
    np.testing.assert_allclose(grad, expected_grad)
    assert grad.shape == raw.shape and grad.dtype == dtype
    kw = dict(nsample=128) if task == "gpc" else {}
    ref = getattr(backend, task + "_prediction")(
        data_train=data, label_train=labels, data_prediction=np.ascontiguousarray(z.T),
        gp_params=raw, seed=25, niter=50, tol=1.e-6, **kw, **config)
    actual = model.predict(z, raw, seed=25, **kw)
    if task == "gpr":
        np.testing.assert_allclose(actual.mean, ref.prediction_mean)
        np.testing.assert_allclose(actual.stddev, ref.prediction_stddev)
    else:
        assert actual.mean.shape == actual.probabilities.shape == (len(z), 3)
        np.testing.assert_array_equal(actual.classes, np.unique(y))
        np.testing.assert_array_equal(actual.labels, actual.classes[ref.prediction_label])
        np.testing.assert_allclose(actual.mean, ref.prediction_mean.T)
        np.testing.assert_allclose(actual.probabilities, ref.prediction_probability.T)
        np.testing.assert_allclose(actual.probabilities.sum(axis=1), 1., atol=2.e-6)


@pytest.mark.parametrize("task", ["gpr", "gpc"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scipy_and_torch_optimizers(backend, task, dtype):
    torch = pytest.importorskip("torch")
    x, y, _, labels = training(task, dtype)
    problem = getattr(ptss, task)(x, y, exact=True)
    direct = getattr(backend, task + "problem").setup(
        data=np.ascontiguousarray(x.T), label=labels, kernel_type=1, exact_gp=1)
    initial = (.125, .25, -.5)
    bounds = [(-2., 2.)] * 3
    kw = dict(l=initial[0], f=initial[1], s=initial[2])
    if task == "gpc":
        kw["num_classes"] = 3
    result = problem.minimize(initial, maxiter=3, bounds=bounds)
    reference = getattr(backend, task + "_scipy_minimize")(
        direct, **kw, maxiter=3, bounds=bounds, disp=False)
    np.testing.assert_allclose(result.x, reference.x)
    np.testing.assert_allclose(result.fun, reference.fun)
    assert result.x.dtype == dtype
    assert result.success == reference.success and result.nit == reference.nit
    history = problem.minimize_torch(initial, maxiter=2, lr=.018)
    native_model = getattr(backend, task.upper() + "Model")(direct, **kw)
    optimizer = torch.optim.Adam(native_model.parameters(), lr=.018)
    losses, raw = getattr(backend, task + "_torch_minimize")(native_model, optimizer, maxits=2)
    np.testing.assert_allclose(history.losses, losses)
    np.testing.assert_allclose(history.raw_params, raw)
    np.testing.assert_allclose(history.x, raw[-1])


def test_invalid_raw_params_and_prediction(backend):
    x, y, z, _ = training("gpr", np.float32)
    model = ptss.gpr(x, y, exact=True, kind="matern", nu=2.5)
    raw = np.zeros(3)
    np.testing.assert_allclose(model.loss_grad(raw)[0],
                               ptss.gpr(x, y, exact=True, kind="matern52").loss_grad(raw)[0],
                               rtol=1.e-5)
    for bad in (raw[:2], raw + 1j, raw - 1.e4, raw * np.nan):
        with pytest.raises(ValueError):
            model.loss_grad(bad)
    for options in (dict(nsample=2), dict(niter=0), dict(seed=-1), dict(tol=0.)):
        with pytest.raises(ValueError):
            model.predict(z, raw, **options)
    with pytest.raises(ValueError, match="dimension"):
        model.predict(z[:, :1], raw)
    with pytest.raises(ValueError, match="bounds"):
        model.minimize(bounds=[(1, 3)])
    with pytest.raises(ValueError, match="lr"):
        model.minimize_torch(lr=0.)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_rounding_of_tiny_positive_parameters(backend, dtype):
    x = np.array([[0.], [2.]], dtype=dtype)
    z = np.array([[12.]], dtype=dtype)
    model = ptss.gpr(x, [1.e-9, 2.e-9], exact=True)
    raw = np.array([0., -20., -36.], dtype=dtype)
    physical = model.physical_params(raw)
    assert physical.dtype == dtype
    # A distant observation has negligible cross-covariance. Its variance
    # directly measures the rounded native signal and noise terms.
    _, amplitude, noise = physical
    prediction = model.predict(z, raw)
    np.testing.assert_allclose(prediction.variance, amplitude**2 + noise,
                               rtol=5.e-7 if dtype == np.float32 else 1.e-13, atol=0.)
    np.testing.assert_array_equal(model.physical_params([20., 21., 22.]), [20., 21., 22.])
    for i in range(3):
        bad = raw.copy()
        bad[i] = -37.
        with pytest.raises(ValueError, match="underflow"):
            model.physical_params(bad)
        with pytest.raises(ValueError, match="underflow"):
            model.loss_grad(bad)
        with pytest.raises(ValueError, match="underflow"):
            model.predict(z, bad)
    classifier = ptss.gpc(x, [-1, 2], exact=True)
    with pytest.raises(ValueError, match="underflow"):
        classifier.loss_grad([0., 0., 0., 0., 0., -37.])


@pytest.mark.parametrize("mode", ["h2", "fixed", "ptss"])
def test_seeded_resampling_streams(backend, mode):
    x, y, _, _ = training("gpr", np.float64)
    weights = np.ones(7)
    sampling = None if mode == "h2" else ptss.Sampling(
        3, 7, nsamples=0 if mode == "fixed" else 3, reorth=3, pdf=weights)

    def stream():
        p = ptss.gpr(x, y, matvec="h2" if mode == "h2" else "otf", rank=6,
                     nvec=3, niter=5, sampling=sampling, seed=13, resample=True)
        assert p.setup_stats()["snapshot_bytes"] == x.nbytes + y.nbytes
        if p.sampling is not None:
            assert not np.shares_memory(p.sampling.pdf, weights)
        return np.array([p.loss_grad(np.zeros(3))[0] for _ in range(3)])

    first = stream()
    assert np.ptp(first) > 1.e-8
    np.testing.assert_allclose(stream(), first, atol=1.e-11)


@pytest.mark.parametrize("task", ["gpr", "gpc"])
@pytest.mark.parametrize("dtype, offset", [(np.float32, 1.e4), (np.float64, 1.e9)])
def test_gp_translation_with_shared_prediction_origin(backend, task, dtype, offset):
    rng = np.random.default_rng(324)
    x = rng.normal(size=(12, 4)).astype(dtype) + dtype(offset)
    z = rng.normal(size=(5, 4)).astype(dtype) + dtype(offset)
    y = rng.normal(size=len(x)) if task == "gpr" else np.arange(len(x)) % 2
    make = getattr(ptss, task)
    model = make(x, y, exact=True, kind="matern32")
    centered = make(x - dtype(offset), y, exact=True, kind="matern32")
    raw = np.linspace(-.2, .3, model.nparams)
    np.testing.assert_array_equal(model.X, x)
    tol = 1.e-5 if dtype == np.float32 else 1.e-12
    for a, b in zip(model.loss_grad(raw), centered.loss_grad(raw)):
        np.testing.assert_allclose(a, b, atol=tol)
    actual = model.predict(z, raw)
    expected = centered.predict(z - dtype(offset), raw)
    np.testing.assert_allclose(actual.mean, expected.mean, atol=tol)
    if task == "gpr":
        np.testing.assert_allclose(actual.variance, expected.variance, atol=tol)
    else:
        np.testing.assert_allclose(actual.probabilities, expected.probabilities, atol=tol)
    raw[-3] = -25.
    with pytest.raises(ValueError, match="dot products"):
        model.loss_grad(raw)


@pytest.mark.parametrize("dtype, length", [(np.float32, 1.e14), (np.float64, 1.e110)])
def test_gp_unsafe_length_gradient_preserves_physical_conversion(backend, dtype, length):
    x = np.arange(8, dtype=dtype)[:, None]
    y = np.sin(x[:, 0])
    model = ptss.gpr(x * length, y, exact=True)
    raw = np.array([length, .5, -.8], dtype=dtype)
    assert model.physical_params(raw)[0] == dtype(length)
    with pytest.raises(ValueError, match="rescale.*gradients"):
        model.loss_grad(raw)
    with pytest.raises(ValueError, match="rescale.*gradients"):
        model.minimize(raw, maxiter=1)
    # Prediction uses just the covariance, which is still well scaled.
    small = raw.copy()
    small[0] = np.log(np.expm1(1.))
    expected = ptss.gpr(x, y, exact=True).predict(x, small)
    actual = model.predict(x * length, raw)
    tol = 1.e-5 if dtype == np.float32 else 1.e-12
    np.testing.assert_allclose(actual.mean, expected.mean, atol=tol)
    np.testing.assert_allclose(actual.variance, expected.variance, atol=tol)


@pytest.mark.parametrize("exact", [True, False])
def test_gpr_large_prediction_uses_only_marginal_variances(backend, monkeypatch, exact):
    monkeypatch.setenv("PTSS_PRED_BLOCK_SIZE", "113")
    x = np.array([[0.], [1.]])
    y = np.array([.25, .95])
    raw = np.zeros(3)
    # There are more than INT_MAX entries in a full test covariance.
    z = np.linspace(-1., 2., 46341)[:, None]
    model = ptss.gpr(x, y, exact=exact)
    result = model.predict(z, raw)
    ell, f, noise = model.physical_params(raw)
    k = f**2 * np.exp(-.5 * ((x - x.T) / ell) ** 2) + noise * np.eye(len(x))
    cross = f**2 * np.exp(-.5 * ((z - x.T) / ell) ** 2)
    variance = f**2 + noise - (cross * np.linalg.solve(k, cross.T).T).sum(axis=1)
    np.testing.assert_allclose(result.mean, cross @ np.linalg.solve(k, y), atol=1.e-12)
    np.testing.assert_allclose(result.variance, variance, atol=1.e-12)
    classifier = ptss.gpc(x, [0, 1], exact=exact)
    with pytest.raises(OverflowError, match="prediction covariance"):
        classifier.predict(z, np.zeros(6))


def test_sampling_uses_relative_tail_weights_before_float32_cast(backend):
    x = np.linspace(-1., 1., 16, dtype=np.float32)[:, None]
    y = np.sin(6 * x[:, 0])
    weights = np.array([0., 1., .5, .25, .125, .0625, .03125])

    def evaluate(pdf):
        plan = ptss.Sampling(1, 7, nsamples=4, seed=47, pdf=pdf)
        model = ptss.gpr(x, y, nvec=3, niter=7, sampling=plan, seed=47)
        np.testing.assert_array_equal(model.sampling.pdf, pdf)
        assert not model.sampling.pdf.flags.writeable
        return model.loss_grad([-.6, .4, -1.1])

    expected = evaluate(weights)
    for scale in (1.e-100, 1.e100):
        scaled = weights * scale
        scaled[0] = 1.e300  # ignored depth
        for actual, ref in zip(evaluate(scaled), expected):
            np.testing.assert_allclose(actual, ref, rtol=2.e-6)
    weights[-1] = 1.e-100
    with pytest.raises(ValueError, match="relative pdf weights"):
        evaluate(weights)


def test_afn_training_and_prediction_with_large_offsets(backend):
    x = np.random.default_rng(154).normal(size=(24, 2)) + 1.e9
    y = np.sin(x[:, 0] - 1.e9)
    opts = dict(rank=4, lfil=3, niter=4, nvec=4, seed=123)
    model = ptss.gpr(x, y, **opts)
    centered = ptss.gpr(x - 1.e9, y, **opts)
    raw = [-.6, .3, -1.3]
    for a, b in zip(model.loss_grad(raw), centered.loss_grad(raw)):
        np.testing.assert_allclose(a, b, atol=1.e-12)
    np.testing.assert_allclose(model.predict(x[:4], raw).mean,
                               centered.predict(x[:4] - 1.e9, raw).mean, atol=1.e-12)
    _, f, noise = model.physical_params(raw)
    far = model.predict([[0., 0.]], raw)
    np.testing.assert_allclose(far.mean, 0.)
    np.testing.assert_allclose(far.variance, f * f + noise, atol=1.e-12)
