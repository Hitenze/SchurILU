"""Independent covariance references and the public solver boundary."""

import pickle
from copy import deepcopy

import numpy as np
import pytest
import scipy
from scipy.sparse.linalg import LinearOperator

import schurilu as si
from schurilu import kernels


KINDS = ("gaussian", "matern32", "matern52")


def dense(x, y=None, kind="gaussian", length_scale=.73, amplitude=1.6, noise=0.):
    x = x.astype(float)
    other = x if y is None else y.astype(float)
    r = np.linalg.norm(x[:, None, :] - other, axis=2) / length_scale
    if kind == "gaussian":
        k = np.exp(-r ** 2 / 2)
    elif kind == "matern32":
        t = np.sqrt(3) * r
        k = (1. + t) * np.exp(-t)
    else:
        t = np.sqrt(5) * r
        k = (1. + t + t**2 / 3.) * np.exp(-t)
    ans = amplitude**2 * k
    if y is None:
        ans += noise * np.eye(len(x))
    return ans


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_kernel_operator_and_partials(kind, cross, dtype):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(13, 3)).astype(dtype)
    x[0] = x[5]
    y = rng.normal(size=(9, 3)).astype(dtype) if cross else None
    values = dict(kind=kind, length_scale=.73, amplitude=1.6, noise=0. if cross else .15)
    op = kernels.matrix(x, y, block_size=4, **values)
    assert isinstance(op, LinearOperator) and isinstance(op, kernels.KernelOperator)
    assert op.dtype == dtype and op.is_self == op.is_symmetric == (not cross)
    assert op.engine == "scipy" and op.storage == "blocked" and op.cache_bytes == 0
    b = rng.normal(size=(op.shape[1], 3)).astype(dtype)
    c = rng.normal(size=(op.shape[0], 3)).astype(dtype)
    b.setflags(write=False)
    ref = dense(x, y, **values)
    for name in (None, "length_scale", "amplitude", "noise"):
        if name is None:
            a, expected = op, ref
        else:
            a = op.derivative(name)
            h = 1e-5
            plus = dense(x, y, **dict(values, **{name: values[name] + h}))
            minus = dense(x, y, **dict(values, **{name: values[name] - h}))
            expected = (plus - minus) / (2*h)
        assert a.derivative_name == name
        assert a.shape == expected.shape
        assert a.diag().dtype == dtype
        tol = 1e-5 if dtype == np.float32 else (2e-9 if name else 2e-13)
        np.testing.assert_allclose(a.diag(), expected.diagonal(), rtol=tol, atol=tol)
        r, s = [1, -1, 0, 0, 2, 5], [0, -1, 0, 4, 5]
        np.testing.assert_allclose(a.block(r, s), expected[np.ix_(r, s)], atol=tol, rtol=tol)
        nbytes = expected.size * np.dtype(dtype).itemsize
        for test in (a, a.cached(max_bytes=nbytes)):
            for rhs in (b, b[:, :1], b[:, :0], b[:, 0]):
                out = test @ rhs
                assert out.shape == (len(x),) + rhs.shape[1:] and out.dtype == dtype
                np.testing.assert_allclose(out, expected @ rhs, atol=tol, rtol=tol)
            np.testing.assert_allclose(test.T @ c, expected.T @ c, rtol=tol, atol=tol)
            np.testing.assert_allclose(test.rmatvec(c[:, 0]), expected.T @ c[:, 0],
                                       rtol=tol, atol=tol)
            np.testing.assert_allclose(test @ (b * 1j), expected @ (b * 1j), atol=tol, rtol=tol)


def test_sample_ids_control_observation_noise():
    x = np.ones((4, 1))
    a = kernels.matrix(x, noise=.5, block_size=2)
    rows = [0, 1, 0, -1]
    cols = np.array([True, False, True, True])
    exact = 1. + .5 * np.eye(4)
    for k in (a, a.cached(max_bytes=128)):
        np.testing.assert_array_equal(k.block(rows, cols), exact[rows][:, cols])
        np.testing.assert_array_equal(k.block(rows, cols, include_noise=False), 1.)
        np.testing.assert_array_equal(k.block(0, slice(None, None, -1)), exact[:1, ::-1])
        np.testing.assert_array_equal(k.block([0, 2], np.array([0, 1], dtype=np.uint64)),
                                      exact[[0, 2], :2])
        assert k.block([], 0).shape == (0, 1)
    b = kernels.matrix(x, x)
    np.testing.assert_array_equal(b @ np.eye(4), 1.)
    np.testing.assert_array_equal(b.derivative("noise") @ np.eye(4), 0.)
    with pytest.raises(ValueError, match="noise"):
        kernels.matrix(x, x, noise=.5)
    for bad in (4, -5, [.2], [[1]], [True, False], np.uint64(2**64-1)):
        with pytest.raises(IndexError):
            a.block(bad, 0)


def test_bounded_cache_and_snapshot():
    x = np.arange(14.).reshape(7, 2)
    k = kernels.matrix(x, amplitude=2., block_size=3).cached(max_bytes=392)
    expected = dense(x, length_scale=1., amplitude=2.)
    assert k.cache_bytes == 392 and k.cached(max_bytes=392) is k
    x[1] = 0.
    k.diag().fill(0.)
    k.block([1], [0]).fill(0.)
    np.testing.assert_allclose(k @ np.eye(7), expected)
    for limit in (0, 391):
        with pytest.raises(MemoryError, match="392"):
            k.cached(max_bytes=limit)
    with pytest.raises(ValueError):
        k.X.setflags(write=True)
    with pytest.raises(AttributeError):
        k.noise = 1.
    p = k.with_params(amplitude=3., noise=.3)
    assert p.cache_bytes == 0 and p.storage == "blocked"
    np.testing.assert_allclose(p @ np.eye(7), 2.25 * expected + .3 * np.eye(7))
    q = k.derivative("amplitude").with_params(amplitude=3.).cached(max_bytes=392)
    np.testing.assert_allclose(q @ np.eye(7), 1.5 * expected)
    np.testing.assert_allclose(k @ np.eye(7), expected)
    with pytest.raises(TypeError):
        p.with_params(max_bytes=392)
    for other in (pickle.loads(pickle.dumps(k)), deepcopy(k)):
        assert other.is_self
        for a in (other.X, other._cache):
            with pytest.raises(ValueError):
                a[0] = 0.
        np.testing.assert_array_equal(other @ np.eye(7), k @ np.eye(7))
    ard = pickle.loads(pickle.dumps(kernels.matrix(np.eye(3), length_scale=[1., 2., 3.])))
    with pytest.raises(ValueError):
        ard.length_scale[0] = 9.


@pytest.mark.parametrize("engine", ["scipy", "torch"])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
def test_single_tile_is_an_independent_output(monkeypatch, engine, kind):
    if engine == "torch":
        pytest.importorskip("torch")
    x = np.arange(30.).reshape(6, 5)/17.
    k = kernels.matrix(x, engine=engine, kind=kind, block_size=4, noise=.25)
    rows, cols = [1, -1, 1, 0], [5, 1, 1]
    for op in (k, k.derivative("amplitude"), k.derivative("length_scale"),
               k.derivative("xy", axis=(0, 3)), k.derivative("noise")):
        evaluate = op._signal
        tiles = []

        def record(i, j):
            tile = evaluate(i, j)
            tiles.append(tile)
            return tile

        monkeypatch.setattr(op, "_signal", record)
        a = op.block(rows, cols)
        assert len(tiles) == 1 and a is tiles[0]
        b = op.block(rows, cols)
        assert not np.shares_memory(a, b)
        a.fill(np.nan)
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(b, op.block(rows, cols))
        assert op.block([], cols).shape == (0, 3)
        assert len(tiles) == 3
        # An extra row triggers the multi-tile assembly path.
        wide = op.block(rows + [2], cols)
        np.testing.assert_allclose(wide[:4], b, atol=1e-13, rtol=1e-13)


def test_single_tile_never_exposes_shared_callback_storage():
    source = np.ones((3, 3))
    source.flags.writeable = False
    custom = kernels.CustomKernel(lambda x, y, **kw: source, symmetric=True)
    k = kernels.matrix(np.ones((3, 1)), kind=custom, block_size=3, noise=.5)
    a = k.block(slice(None), slice(None))
    np.testing.assert_array_equal(a, source + .5*np.eye(3))
    a.fill(0.)
    np.testing.assert_array_equal(source, 1.)
    np.testing.assert_array_equal(k.block([2, 0, 2], [0, 2, 0], include_noise=False), 1.)


def test_blocked_product_limits_tiles_and_shares_off_diagonal(monkeypatch):
    a = kernels.matrix(np.ones((10, 1)), block_size=3)
    calls = []
    source = a._signal

    def track(i, j):
        values = source(i, j)
        assert max(values.shape) <= 3
        calls.append(values.shape)
        return values

    monkeypatch.setattr(a, "_signal", track)
    b = np.ones((10, 2))
    with pytest.raises(MemoryError):
        a.cached(max_bytes=799)
    assert not calls
    np.testing.assert_array_equal(a @ b, 10.)
    assert len(calls) == 10
    assert calls[-1] == (1, 1)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (4, 0)])
def test_empty_partitions(shape):
    n, m = shape
    k = kernels.matrix(np.zeros((n, 2)), np.zeros((m, 2)))
    assert k.shape == shape and k.diag().shape == (0,)
    np.testing.assert_array_equal(k @ np.ones((m, 2)), np.zeros((n, 2)))
    np.testing.assert_array_equal(k.T @ np.ones(n), np.zeros(m))
    assert k.cached(max_bytes=0).shape == shape


@pytest.mark.parametrize("kind", KINDS)
def test_distance_extremes_and_zero_amplitude(kind):
    x = np.array([[-1.], [0.], [1.]])
    expected = dense(x, kind=kind, length_scale=1., amplitude=1.)
    for scale in (1e-260, 1e260, 1e308):
        k = kernels.matrix(x * scale, length_scale=scale, kind=kind)
        np.testing.assert_allclose(k @ np.eye(3), expected, atol=2e-15)
    k = kernels.matrix(np.array([[0.], [1e300]]), kind=kind)
    np.testing.assert_array_equal(k @ np.eye(2), np.eye(2))
    np.testing.assert_array_equal(k.derivative("length_scale") @ np.ones(2), 0.)
    z = k.with_params(amplitude=0., noise=.23)
    np.testing.assert_array_equal(z @ np.eye(2), .23 * np.eye(2))
    np.testing.assert_array_equal(z.derivative("amplitude") @ np.ones(2), 0.)


@pytest.mark.parametrize("opts", [
    dict(length_scale=0.), dict(length_scale=np.inf), dict(length_scale=1e-60, dtype="f"),
    dict(noise=-1.), dict(amplitude=np.nan), dict(amplitude=-1.), dict(kind="foo"),
    dict(amplitude=1e30, dtype="f"), dict(block_size=0), dict(block_size=True),
    dict(compile=True), dict(dtype=np.int32),
])
def test_reject_invalid_options(opts):
    with pytest.raises((ValueError, TypeError)):
        kernels.matrix([[1.]], **opts)


def test_bad_inputs():
    for x in ([[np.nan]], [[1 + 2j]], [1], np.zeros((1, 0)), [["x"]]):
        with pytest.raises((ValueError, TypeError)):
            kernels.matrix(x)
    with pytest.raises(ValueError):
        kernels.matrix([[0., 1.]], [[0.]])
    k = kernels.matrix([[0.]])
    with pytest.raises(ValueError):
        k.derivative("length_scale").derivative("amplitude")
    with pytest.raises(ValueError):
        k.derivative("bad")
    with pytest.raises(ValueError):
        k @ np.array([np.nan])


def test_public_krylov_and_eigen_drivers():
    rng = np.random.default_rng(73)
    x = rng.random((80, 2))
    a = kernels.matrix(x, length_scale=.23, noise=.2, block_size=17)
    ref = dense(x, length_scale=.23, noise=.2, amplitude=1.)
    b = rng.normal(size=(len(x), 3))
    sol, info = si.pcg(a, b, method="pseudo", tol=1e-9, maxiter=150)
    np.testing.assert_array_equal(info, 0)
    np.testing.assert_allclose(ref @ sol, b, atol=1e-8)
    w = np.linalg.eigvalsh(ref)
    result = si.eigen.trlan(a.matvec, len(x), 3, which="LA", m=16, tol=1e-9)
    assert result.converged
    np.testing.assert_allclose(result.eigenvalues, w[:-4:-1], atol=1e-9)


def test_local_neighborhoods():
    x = np.arange(30.).reshape(10, 3)
    k = kernels.matrix(x, noise=.25, amplitude=2., block_size=3)
    ids = np.array([[1, 2, 3, 4], [-1, 4, -1, 1]])
    for op in (k, k.derivative("length_scale"), k.derivative("noise"), k.cached(max_bytes=800)):
        for include in (False, True):
            expected = np.stack([op.block(row, row, include_noise=include) for row in ids])
            np.testing.assert_allclose(op.local_blocks(ids, include_noise=include), expected)
        assert op.local_blocks(ids[:0]).shape == (0, 4, 4)
        assert op.local_blocks(ids[:, :0]).shape == (2, 0, 0)
    for bad in ([[1., 2.]], [[10]], [1], [[True]]):
        with pytest.raises(IndexError):
            k.local_blocks(bad)
    with pytest.raises(ValueError):
        kernels.matrix(x, x).local_blocks(ids)


def test_curvature_beyond_the_working_precision():
    k = kernels.matrix(np.array([[0.], [1.]], dtype=np.float32), kind="matern", nu=1.01,
                       amplitude=3e18)
    with pytest.raises(FloatingPointError, match="working precision"):
        k.derivative("xy", axis=(0, 0)).diag()


@pytest.mark.skipif(np.lib.NumpyVersion(scipy.__version__) < "1.18.0",
                    reason="SciPy has no batches")
@pytest.mark.parametrize("engine", ["scipy", "torch"])
def test_batches_of_vectors_and_matrices(engine):
    if engine == "torch":
        pytest.importorskip("torch")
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
        assert op.matmat(np.zeros((2, 3, 0))).shape == (2, 4, 0)
        b = rng.random((2, 4, 5))
        np.testing.assert_allclose(op.rmatmat(b), a.T @ b, atol=1e-13)
    empty = kernels.matrix(rng.random((4, 2)), np.zeros((0, 2)), engine=engine)
    for op in (empty, empty.cached(max_bytes=100)):
        np.testing.assert_array_equal(op.matmat(np.zeros((2, 0, 3))), np.zeros((2, 4, 3)))
        np.testing.assert_array_equal(op.matvec(np.zeros((2, 0))), np.zeros((2, 4)))
        assert op.rmatmat(np.zeros((2, 4, 3))).shape == (2, 0, 3)
        assert op.rmatvec(np.zeros((2, 4))).shape == (2, 0)
