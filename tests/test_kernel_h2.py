"""Strong admissibility, original ordering, derivatives and approximation diagnostics."""
import copy
import pickle

import numpy as np
import pytest
import scipy
import schurilu as si
from schurilu import kernels


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nested_h2_products(dim, kind, dtype):
    rng = np.random.default_rng(34)
    n = 141
    X = rng.normal(size=(n, dim)).astype(dtype)
    X[-1] = X[2]
    K = kernels.matrix(X, noise=.12, length_scale=1.2, kind=kind)
    H = kernels.h2(K, leaf_size=13, compression_tol=1.e-7)
    assert H.source is K and H.storage == "h2"
    assert H.storage_stats()["total_coupling_blocks"] > 0
    tol = 1.e-5 if dtype == np.float32 else 1.e-6
    assert H.check_error(4) < tol
    B = rng.normal(size=(n, 3)).astype(dtype)
    for v in [B, B[:, :1], B[:, :0], B[:, 0], B + 1j*B[::-1]]:
        y = H @ v
        assert y.shape == v.shape and y.dtype == v.dtype
        np.testing.assert_allclose(y, K @ v, atol=8*tol, rtol=5*tol)
        np.testing.assert_allclose(H.T @ v, y, atol=tol)
    i, j = [1, 2, 0, -1], [0, 2, -1, -1]
    for noise in [True, False]:
        out = H.block(i, j, include_noise=noise)
        np.testing.assert_allclose(out, K.block(i, j, include_noise=noise), atol=tol)
    np.testing.assert_allclose(H.diag(), K.diag())
    assert H.storage_stats()["last_received_bytes"] == 0


def test_derivative_transpose_and_updates():
    rng = np.random.default_rng(123)
    X = rng.uniform(size=(211, 2))
    K = kernels.matrix(X, kind="matern52", noise=.25, length_scale=[.3, .4])
    H = kernels.h2(K, compression_tol=1.e-7, leaf_size=19)
    B = rng.normal(size=(len(X), 3))
    for name, axis in [("x", 1), ("xy", (1, 0)), ("length_scale", 0), ("noise", None)]:
        D = H.derivative(name, axis=axis)
        A = K.derivative(name, axis=axis)
        np.testing.assert_allclose(D @ B, A @ B, rtol=3.e-6, atol=5.e-6)
        np.testing.assert_allclose(D.T @ B, A.T @ B, rtol=3.e-6, atol=5.e-6)
        np.testing.assert_allclose(B.T @ (D @ B), (D.T @ B).T @ B, atol=1.e-10)
    shifted = H.with_params(noise=.35, leaf_size=21)
    np.testing.assert_allclose(shifted @ B - H @ B, .1*B, atol=5.e-6)


def test_control_rank_and_error():
    rng = np.random.default_rng(8)
    X = rng.random((512, 1))
    K = kernels.matrix(X, noise=.3, length_scale=.14)
    H = kernels.h2(K, leaf_size=16, compression_tol=1.e-9)
    info = H.storage_stats()
    assert info["max_proxy_error"] < 1.e-9
    assert info["total_bytes"] < .5*info["dense_bytes"]
    low = H.with_params(max_rank=1)
    assert low.storage_stats()["capped_nodes"] > 0
    assert H.check_error() < low.check_error()
    with pytest.raises(MemoryError):
        H.with_params(max_bytes=info["local_bytes"]-1)
    b = rng.normal(size=512)
    x, info = si.pcg(H, b, tol=1.e-10)
    assert info == 0
    assert np.linalg.norm(K @ x-b) < 1.e-6*np.linalg.norm(b)


def test_one_leaf_and_unsupported_cross():
    X = np.ones((1, 2))
    H = kernels.h2(kernels.matrix(X, noise=.25))
    np.testing.assert_allclose(H @ np.ones(1), [1.25])
    with pytest.raises(ValueError, match="self-covariance"):
        kernels.h2(kernels.matrix(X, X))


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
@pytest.mark.parametrize("dtype,amp", [(np.float32, 1.e-5), (np.float64, 1.e-10)])
def test_small_signal_survives_noise_exclusion(compress, dtype, amp):
    X = np.array([0., 1., 2., 1.], dtype=dtype)[:, None]
    K = kernels.matrix(X, amplitude=amp, noise=1.)
    H = compress(K, leaf_size=2)
    rows, cols = [3, 1, 1], [1, -1, 3]
    np.testing.assert_allclose(H.block(rows, cols, include_noise=False),
                               K.block(rows, cols, include_noise=False), atol=0.)
    D = H.derivative("noise")
    np.testing.assert_array_equal(D.block(rows, cols, include_noise=False), 0.)
    np.testing.assert_array_equal(D.block(rows, cols), K.derivative("noise").block(rows, cols))
    if compress is kernels.hss:
        np.testing.assert_allclose(D.factorize(shift=.25).solve(X), X/1.25)


@pytest.mark.parametrize("dtype,amp", [(np.float32, 1.e-13), (np.float32, 1.e11),
                                       (np.float64, 1.e-90), (np.float64, 1.e90)])
def test_probe_error_uses_scaled_norms(dtype, amp):
    X = np.linspace(0., 1., 16, dtype=dtype)[:, None]
    K = kernels.matrix(X, amplitude=amp, length_scale=.15)
    H = kernels.hss(K, leaf_size=4, max_rank=1)
    B = np.where(np.random.default_rng(0).random((16, 3)) > .5, -1., 1.).astype(dtype)
    exact = (K @ B).astype(float)/amp**2
    approx = (H @ B).astype(float)/amp**2
    expected = np.linalg.norm(approx-exact)/np.linalg.norm(exact)
    assert expected > .1
    np.testing.assert_allclose(H.check_error(3, seed=0), expected, rtol=1.e-12)


@pytest.mark.skipif(np.lib.NumpyVersion(scipy.__version__) < "1.18.0",
                    reason="SciPy has no batches")
def test_batches_of_scipy():
    k = kernels.matrix(np.random.default_rng(0).random((64, 2)), noise=.1)
    a, rng = kernels.h2(k, leaf_size=16), np.random.default_rng(1)
    dense = a @ np.eye(64)
    for shape in ((64, 64), (2, 64), (2, 3, 64)):
        b = rng.random(shape)
        np.testing.assert_allclose(a.matvec(b), b @ dense.T, atol=1e-10)
        np.testing.assert_allclose(a.rmatvec(b), b @ dense, atol=1e-10)
    b = rng.random((2, 64, 3))
    np.testing.assert_allclose(a.matmat(b), dense @ b, atol=1e-10)


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
def test_a_single_point_away_from_the_others(compress):
    # It is between the evenly spaced samples of its cluster.
    places = [[0., 0.], [0., .2], [.55, 0.], [.55, .2], [1., 0.]]
    X = np.repeat(places, [64, 65, 65, 1, 63], axis=0)
    K = kernels.matrix(X, length_scale=.3, noise=.1)
    eye = np.eye(len(X))
    np.testing.assert_allclose(compress(K) @ eye, K @ eye, atol=1e-6)


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
def test_coincident_points_are_compressed(compress):
    evaluated = [0]

    def one(X, Y, *, length_scale):
        evaluated[0] += len(X)*len(Y)
        return np.ones((len(X), len(Y)))
    n = 1024
    K = kernels.matrix(np.zeros((n, 1)), kind=kernels.CustomKernel(one, symmetric=True), noise=.1)
    H = compress(K, leaf_size=8, sample_size=8)
    assert evaluated[0] < n*n/2 and H.storage_stats()["total_near_blocks"] <= 128
    b = np.random.default_rng(0).standard_normal(n)
    np.testing.assert_allclose(H @ b, b.sum() + .1*b)


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
def test_few_rows_take_few_products(compress, monkeypatch):
    K = kernels.matrix(np.linspace(0., 1., 300)[:, None], length_scale=.03, noise=.05)
    H = compress(K, leaf_size=16)
    D = H.derivative("amplitude")
    whole, columns = H @ np.eye(300), []
    product = type(H._rep).product

    def count(self, B, *args):
        columns.append(B.shape[1])
        return product(self, B, *args)
    monkeypatch.setattr(type(H._rep), "product", count)
    np.testing.assert_allclose(H.block([7, 2, 7], slice(None)), whole[[7, 2, 7]], atol=1e-14)
    assert sum(columns) == 2
    np.testing.assert_allclose(D.block(3, slice(None)), D.block(slice(None), 3).T, atol=1e-14)


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
@pytest.mark.parametrize("duplicate", [copy.deepcopy, lambda H: pickle.loads(pickle.dumps(H))])
def test_copies_keep_the_points_read_only(compress, duplicate):
    H = duplicate(compress(kernels.matrix([[0.], [1.]])))
    with pytest.raises(ValueError, match="read-only"):
        H.X[1] = 0.
    assert H.X is H.source.X


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
def test_kernel_function_with_a_state(compress):
    gain = [1.]
    kind = kernels.CustomKernel(lambda X, Y, *, length_scale: gain[0]*(X @ Y.T), True)
    K = kernels.matrix([[1.]], kind=kind)
    H, C = compress(K), K.cached(max_bytes=8)
    compress(C)
    gain[0] = 2.
    np.testing.assert_array_equal(H.diag(), H @ np.ones(1))
    with pytest.raises(ValueError, match="cached entries"):
        compress(C)


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
def test_diagonal_of_torch_products(compress):
    pytest.importorskip("torch")
    for x in ([0., .1, 1.1, 2.1], [.1, .4, .1, .2]):
        K = kernels.matrix([[0.]*4, x], engine="torch", direct=False, length_scale=2e-8)
        H = compress(K)
        np.testing.assert_array_equal(H @ np.eye(2), np.eye(2))
        np.testing.assert_array_equal(H.diag(), [1., 1.])


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
def test_nystrom_gradient_of_a_compressed_kernel(compress):
    def factor(length):
        X = .001*np.arange(4.)[:, None]
        K = kernels.matrix(X, length_scale=length, noise=1e-5)
        return kernels.nystrom(compress(K, leaf_size=2), landmarks=[1, 2])
    h = 1e-4
    slope = (factor(1. + h).logdet() - factor(1. - h).logdet())/(2*h)
    np.testing.assert_allclose(factor(1.).gradient_trace("length_scale"), slope, rtol=1e-4)
