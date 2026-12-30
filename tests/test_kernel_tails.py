import numpy as np
import pytest
import scipy

from schurilu import kernels


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture(params=["scipy", "torch"])
def engine(request):
    if request.param == "torch":
        pytest.importorskip("torch")
    return request.param


def test_mixed_derivative_with_a_large_coefficient(engine):
    x, y = np.array([[0.]], dtype=np.float32), np.array([[1.5e-14]], dtype=np.float32)
    k = kernels.matrix(x, y, length_scale=1e-15, amplitude=1e10, engine=engine)
    d = k.derivative("xy", axis=(0, 0))
    r2 = (float(y[0, 0]) / float(np.float32(1e-15)))**2
    exact = 1e20 / 1e-30 * (1. - r2) * np.exp(-.5 * r2)
    for value in (d.block([0], [0])[0, 0], (d @ np.ones(1, np.float32))[0], d.diag()[0]):
        assert value == pytest.approx(exact, rel=1e-4)


@pytest.mark.parametrize("kind, nu", [("gaussian", None), ("matern32", None), ("matern52", None),
                                      ("matern", .5), ("matern", .8), ("matern", 1.),
                                      ("matern", 1.7), ("matern", 3.), ("matern", 60.)])
def test_tails_follow_the_amplitude(engine, kind, nu):
    if engine == "torch" and kind == "matern":
        pytest.skip("SciPy only")
    # exp(-t) alone is zero here, the kernel is not.
    r = {"gaussian": 39., "matern32": 460., "matern52": 360.}.get(kind) or 760. / np.sqrt(2.*nu)
    x, y = np.zeros((1, 1)), np.array([[r]])
    for name, axis in ((None, None), ("length_scale", None), ("x", 0), ("xy", (0, 0))):
        if nu is not None and (name == "x" and nu <= .5 or name == "xy" and nu <= 1.):
            continue

        def entry(amplitude, at):
            k = kernels.matrix(x, at, kind=kind, nu=nu, amplitude=amplitude, engine=engine)
            k = k if name is None else k.derivative(name, axis=axis)
            return k.block([0], [0])[0, 0]

        far = entry(1e150, y)
        assert np.isfinite(far) and far != 0.
        # The logarithm continues smoothly from arguments without underflow.
        s = np.array([.8, .82, .84, .86, .88])
        logs = [np.log(abs(entry(1., c * y))) for c in s]
        fit = np.polyval(np.polyfit(s - 1., logs, 3), 0.)
        assert np.log(abs(far)) - 300.*np.log(10.) == pytest.approx(fit, abs=.05)


@pytest.mark.parametrize("nu, expected", [(1.2, 6.), (1.7, 17./7.), (2., 2.), (3., 1.5),
                                          (60., 60./59.)])
@pytest.mark.parametrize("r, length, factor", [(1e-225, 1e-50, 1.), (1e-210, 1e-40, 1.),
                                               (1e-205, 1e-40, 1e10)])
def test_general_matern_length_partial_at_tiny_distances(nu, expected, r, length, factor):
    k = kernels.matrix(np.zeros((1, 1)), np.array([[r]]), kind="matern", nu=nu,
                       length_scale=length, amplitude=1e150)
    np.testing.assert_allclose(k.derivative("length_scale").block([0], [0]), factor * expected,
                               rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_length_partial_far_apart(engine, dtype):
    # exp(-112.5) underflows in float32 and exp(-800) in float64.
    r, length, amplitude = (15., 1e-15, 1e16) if dtype == np.float32 else (40., 1., 1e150)
    y = np.array([[r * length]], dtype=dtype)
    k = kernels.matrix(np.zeros((1, 1), dtype), y, length_scale=length, amplitude=amplitude,
                       engine=engine)
    r = float(y[0, 0]) / float(dtype(length))
    exact = np.exp(2.*np.log(amplitude) - np.log(length) + 2.*np.log(r) - .5*r*r)
    d = k.derivative("length_scale")
    for value in (d.block([0], [0])[0, 0], (d @ np.ones(1, dtype))[0], d.diag()[0],
                  k.block_with_derivative([0], [0])[1][0, 0]):
        assert value == pytest.approx(exact, rel=1e-3 if dtype == np.float32 else 1e-10)


def test_diagonal_rounds_like_the_tiles(engine):
    x = np.zeros((2, 1), dtype=np.float32)
    k = kernels.matrix(x, amplitude=1.6, noise=1e-7, engine=engine)
    np.testing.assert_array_equal(k.diag(), k.block([0, 1], [0, 1]).diagonal())
    np.testing.assert_array_equal(k.diag(), k.cached(max_bytes=16).diag())


@pytest.mark.skipif(np.lib.NumpyVersion(scipy.__version__) < "1.18.0",
                    reason="SciPy has no batches")
def test_batches_of_vectors_and_matrices(engine):
    rng = np.random.default_rng(0)
    k = kernels.matrix(rng.random((4, 2)), rng.random((3, 2)), engine=engine)
    for op in (k, k.cached(max_bytes=10**4), k.derivative("x", axis=1)):
        a = op.block(slice(None), slice(None))
        for shape in ((3,), (3, 3), (2, 3), (2, 5, 3), (0, 3)):
            b = rng.random(shape)
            np.testing.assert_allclose(op.matvec(b), b @ a.T, atol=1e-13)
        for shape in ((4,), (4, 4), (2, 4)):
            b = rng.random(shape)
            np.testing.assert_allclose(op.rmatvec(b), b @ a, atol=1e-13)
        for shape in ((3, 2), (3, 3), (2, 3, 4), (2, 1, 3, 4)):
            b = rng.random(shape)
            np.testing.assert_allclose(op.matmat(b), a @ b, atol=1e-13)
        b = rng.random((2, 4, 5))
        np.testing.assert_allclose(op.rmatmat(b), a.T @ b, atol=1e-13)


def test_curvature_beyond_the_working_precision():
    k = kernels.matrix(np.array([[0.], [1.]], dtype=np.float32), kind="matern", nu=1.01,
                       amplitude=3e18)
    with pytest.raises(FloatingPointError, match="working precision"):
        k.derivative("xy", axis=(0, 0)).diag()


@pytest.mark.parametrize("kind", ["gaussian", "matern32"])
def test_torch_distances_in_many_dimensions(torch, kind):
    x = np.full(4096, 61.51236, dtype=np.float32)
    k = kernels.matrix(np.stack([x, -x]), kind=kind, engine="torch")
    assert k.block([0], [0])[0, 0] == 1.
    # The bound of the default grows with the dimension.
    x = np.random.default_rng(0).normal(size=(6, 400)) / 20.
    assert not kernels.matrix(x[:, :8], engine="torch").direct
    assert kernels.matrix(3. * x, engine="torch").direct


def test_torch_neighborhoods_bound_the_coordinates(torch, monkeypatch):
    from schurilu.kernels import _torch
    x = np.random.default_rng(0).random((30, 200))
    seen = []
    evaluate = _torch.TorchEvaluator.local_blocks

    def record(self, ids, *args):
        seen.append(ids.size * x.shape[1])
        return evaluate(self, ids, *args)

    monkeypatch.setattr(_torch.TorchEvaluator, "local_blocks", record)
    k = kernels.matrix(x, engine="torch", block_size=16)
    ids = np.random.default_rng(1).integers(30, size=(100, 4))
    got = k.local_blocks(ids)
    assert max(seen) <= 16 * 16**2
    np.testing.assert_allclose(got[-1], k.block(ids[-1], ids[-1]), rtol=1e-12)


@pytest.mark.parametrize("name", ["bfloat16", "float16"])
def test_torch_products_ignore_autocast(torch, name):
    rng = np.random.default_rng(0)
    k = kernels.matrix(rng.random((40, 5)).astype(np.float32), engine="torch", direct=False)
    b = rng.random((40, 2)).astype(np.float32)
    expected, block, cached = k @ b, k.block(slice(0, 9), slice(9, 20)), k.cached(max_bytes=10**6)
    with torch.autocast("cpu", dtype=getattr(torch, name)):
        for got, want in ((k @ b, expected), (cached @ b, expected),
                          (k.block(slice(0, 9), slice(9, 20)), block)):
            assert got.dtype == np.float32
            np.testing.assert_allclose(got, want, rtol=1e-5)


@pytest.mark.parametrize("columns", [0, 1])
def test_torch_accepts_negative_strides(torch, columns):
    x = np.random.default_rng(0).random((5, 2))
    k = kernels.matrix(x, engine="torch")
    b = np.arange(5. * columns).reshape(5, columns)
    np.testing.assert_allclose(k @ b[:, ::-1], k @ b)
