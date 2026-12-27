"""Direct PTSS products, including the public kernel and GP interfaces."""

import sys

import numpy as np
import pytest

from schurilu import gp, kernels
from schurilu.kernels import ptss


@pytest.fixture(scope="module")
def backend():
    return pytest.importorskip("ptss")


def test_validate_before_native_setup(monkeypatch):
    monkeypatch.setitem(sys.modules, "ptss", None)
    x = np.eye(4)
    with pytest.raises(ImportError, match="ptss_cext"):
        kernels.matrix(x, engine="ptss")
    with pytest.raises(ValueError, match="storage"):
        kernels.matrix(x, engine="ptss", storage="cached")
    with pytest.raises(ValueError, match="noise"):
        ptss.direct(x, x, noise=.1)
    with pytest.raises(ValueError, match="nonempty"):
        ptss.direct(x, x[:0])
    with pytest.raises(ValueError, match="coordinates"):
        ptss.direct(x, x[:, :2])
    with pytest.raises(ValueError, match="scalar"):
        ptss.direct(x, length_scale=np.ones(4))
    with pytest.raises(ValueError, match="dot products"):
        ptss.direct(x, length_scale=1.e-15)
    with pytest.raises(ValueError, match="rescale"):
        ptss.direct(x, x * 1.e170)
    with pytest.raises(OverflowError, match="index"):
        ptss.direct(np.broadcast_to(0., (2**31, 1)))
    for nu in (1., 128.):
        with pytest.raises(ValueError, match="nu"):
            ptss.direct(x, kind="matern", nu=nu)


@pytest.mark.parametrize("m", [None, 3, 2])
def test_joint_blocks_use_only_the_indexed_reference(monkeypatch, m):
    # Exercise the indexed API even on installations without PTSS.
    monkeypatch.setattr(ptss.DirectOperator, "_plan", lambda self, reverse: None)
    x = np.array([[0.], [0.], [1.]])
    k = ptss.direct(x, None if m is None else x[:m], noise=.2 if m is None else 0.,
                    kind="matern32", amplitude=1.3, block_size=2)
    assert "block_with_derivative" in k.capabilities
    i, j = [1, 0, -1, 1], [-1, 0, 1]
    for name in ("length_scale", "amplitude", "noise"):
        d = k.derivative(name)
        assert "block_with_derivative" not in d.capabilities
        for noise in (False, True):
            v, g = k.block_with_derivative(i, j, name, include_noise=noise)
            np.testing.assert_allclose(v, k.block(i, j, include_noise=noise))
            np.testing.assert_allclose(g, d.block(i, j, include_noise=noise))
        with pytest.raises(ValueError, match="second"):
            d.block_with_derivative(i, j)
    for name, axis in (("x", 0), ("noise", 0), ("unknown", None)):
        with pytest.raises(ValueError, match="scalar"):
            k.block_with_derivative(i, j, name, axis=axis)
    assert k.storage_stats()["native_apply_calls"] == 0


@pytest.mark.parametrize("kind,nu", [("gaussian", None), ("matern32", None),
                                     ("matern52", None), ("matern", 1.8)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n,m,d", [(17, None, 2), (6, 6, 5), (8, 11, 3), (1, 7, 1), (7, 1, 4)])
def test_products_and_derivatives(backend, kind, nu, dtype, n, m, d):
    rng = np.random.default_rng(32)
    x = rng.normal(size=(n, d)).astype(dtype)
    x[-1] = x[0]
    y = None if m is None else (x.copy() if n == m else rng.normal(size=(m, d)).astype(dtype))
    options = dict(kind=kind, nu=nu, amplitude=1.47, noise=.21 if y is None else 0.,
                   length_scale=np.sqrt(d), block_size=3)
    k = kernels.matrix(x, y, engine="ptss", storage="blocked", nthreads=1, **options)
    a = kernels.matrix(x, y, **options)
    assert isinstance(k, ptss.DirectOperator) and k.engine == "ptss"
    assert k.storage == "blocked" and k.cache_bytes == 0
    assert k.is_self == k.is_symmetric == (m is None)
    assert k.shape == a.shape and k.dtype == dtype
    assert k.storage_stats()["native_plans"] == 1
    x.fill(0.)
    if y is not None:
        y.fill(0.)
    b = rng.normal(size=(m or n, 4))[::-1]
    v = rng.normal(size=(n, 2))
    tol = 1.e-5 if dtype == np.float32 else 2.e-11
    values = k.with_grad(b)
    assert k.storage_stats()["native_apply_calls"] == (4 if m == 1 else 1)
    for name, output in zip((None, "length_scale", "amplitude", "noise"), values):
        op = k if name is None else k.derivative(name)
        ref = a if name is None else a.derivative(name)
        assert output.shape == (n, 4) and output.dtype == dtype
        np.testing.assert_allclose(output, ref @ b, atol=tol, rtol=tol)
        for rhs in (b[:, 0], b[:, :1], b, b[:, :0]):
            np.testing.assert_allclose(op @ rhs, ref @ rhs, atol=tol, rtol=tol)
        for lhs in (v[:, 0], v[:, :1], v, v[:, :0]):
            np.testing.assert_allclose(op.T @ lhs, ref.T @ lhs, atol=tol, rtol=tol)
        np.testing.assert_allclose(op.diag(), ref.diag())
        ids = np.array([0, -1, 0])
        for include in [True, False]:
            np.testing.assert_allclose(op.block(ids, ids, include_noise=include),
                                       ref.block(ids, ids, include_noise=include))
            if m is None:
                np.testing.assert_allclose(op.local_blocks(ids[None], include_noise=include),
                                           ref.local_blocks(ids[None], include_noise=include))
    assert k.storage_stats()["native_plans"] == (1 if m is None else 2)
    assert len(k.with_grad(b[:, :0])) == 4


def test_rebuild_and_native_limits(backend):
    x = np.arange(20., dtype=float).reshape(10, 2)
    k = ptss.direct(x, kind="matern", nu=1.7, length_scale=1., noise=.1)
    with pytest.raises(AttributeError):
        k.noise = 1.
    with pytest.raises(ValueError, match="scalar"):
        k.derivative("x", axis=0)
    with pytest.raises(ValueError, match="second"):
        k.derivative("amplitude").with_grad(x)
    for bad in [x * 1.j, x * np.nan]:
        with pytest.raises(ValueError):
            k @ bad
    updated = k.with_params(kind="gaussian", noise=.4, amplitude=0.)
    np.testing.assert_allclose(updated @ x, .4*x)
    np.testing.assert_allclose(updated.derivative("amplitude") @ x, np.zeros_like(x))
    partial = k.derivative("length_scale").with_params(length_scale=2.)
    ref = k.with_params(engine="scipy", length_scale=2.).derivative("length_scale")
    np.testing.assert_allclose(partial @ x, ref @ x, atol=1.e-11)
    assert k.length_scale == 1. and k.noise == .1 and k.nu == 1.7


@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("scale", [1.e-115, 1.e110])
def test_scaled_length_gradient(backend, kind, scale):
    x = np.linspace(-1., 1., 7)[:, None] * scale
    k = ptss.direct(x, kind=kind, length_scale=scale)
    b = np.ones(len(x))
    ref = k.with_params(engine="scipy")
    actual, partial, _, _ = k.with_grad(b)
    np.testing.assert_allclose(actual, ref @ b, rtol=1.e-12)
    np.testing.assert_allclose(partial, ref.derivative("length_scale") @ b, rtol=1.e-12)


def test_partial_native_tiles_and_large_translation(backend):
    rng = np.random.default_rng(370)
    x = rng.normal(size=(519, 7)) + 1.e9
    y = rng.normal(size=(513, 7)) + 1.e9
    b = rng.normal(size=(len(y), 3))
    k = ptss.direct(x, y, kind="matern52", length_scale=2.)
    ref = k.with_params(engine="scipy")
    np.testing.assert_allclose(k @ b, ref @ b, atol=2.e-11)
    np.testing.assert_allclose(k.with_grad(b)[1], ref.derivative("length_scale") @ b, atol=2.e-11)


def test_direct_gp_and_preconditioning(backend):
    x = np.linspace(-1., 1., 14)[:, None]
    z = x[::3]
    y = np.cos(x[:, 0] * 4.)
    k = ptss.direct(x, kind="matern32", length_scale=.25, noise=.18)
    ref = k.with_params(engine="scipy")
    def check_fit(data, fit):
        pred = fit(k, data, rank=4, tol=1.e-10).predict(z, batch_size=2)
        target = fit(ref, data, tol=1.e-10).predict(z)
        np.testing.assert_allclose(pred.mean, target.mean, atol=1.e-9)
        np.testing.assert_allclose(pred.variance, target.variance, atol=1.e-9)

    check_fit(y, gp.fit_regressor)
    check_fit((y > 0).astype(int), gp.fit_classifier)
    a = gp.regression_loss(k, y, probes="basis", m=len(x), tol=1.e-10)
    b = gp.regression_loss(ref, y, probes="basis", m=len(x), tol=1.e-10)
    np.testing.assert_allclose(a.loss, b.loss, atol=1.e-9)
    np.testing.assert_allclose(a.gradient, b.gradient, atol=1.e-9)
    np.testing.assert_allclose(kernels.fsai(k, neighbors=3).solve(y),
                               kernels.fsai(ref, neighbors=3).solve(y))


@pytest.mark.parametrize("kind,d,nu", [("gaussian", 1, None), ("matern", 4, 2.5)])
def test_direct_differences_keep_close_pair_next_to_outlier(backend, kind, d, nu):
    x = np.zeros((3, d))
    x[:, 0] = [0., 1.e-100, 1.]
    k = ptss.direct(x, kind=kind, nu=nu, length_scale=1.e-100)
    ref = k.with_params(engine="scipy")
    np.testing.assert_allclose(k @ np.eye(3), ref @ np.eye(3), atol=1.e-12)


def test_huge_shared_offset_before_rescaling(backend):
    x = np.full((2, 1), 1.e100)
    k = ptss.direct(x, x[:1], length_scale=1.e-100)
    np.testing.assert_array_equal(k @ np.ones(1), np.ones(2))
    np.testing.assert_array_equal(k.T @ np.ones(2), [2.])
