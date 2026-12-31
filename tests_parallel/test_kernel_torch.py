"""CPU Torch covariance evaluation and interchange with the solver API."""

import os
import shutil
import sys
from typing import Any

import numpy as np
import pytest
import torch

import schurilu as si
from schurilu import kernels
from schurilu.kernels import _torch


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("d", [1, 2, 3, 7, 18])
def test_torch_tiles_and_neighborhoods(dtype, kind, d):
    rng = np.random.default_rng(91)
    x = rng.normal(size=(23, d)).astype(dtype)
    x[7] = x[2]
    b = rng.normal(size=(len(x), 3)).astype(dtype)
    b.setflags(write=False)
    ids = rng.integers(0, len(x), (4, 7))
    ids[:, 2] = ids[:, 0]
    tol = 2e-5 if dtype == np.float32 else 1e-12
    a = kernels.matrix(x, kind=kind, length_scale=np.sqrt(d), amplitude=1.62,
                       noise=.15, block_size=7)
    before = torch.get_num_threads()
    op = a.with_params(engine="torch")
    assert op.engine == "torch"
    assert op.is_symmetric
    for k0, k in [(a, op)] + [(a.derivative(p), op.derivative(p))
                              for p in ("length_scale", "amplitude", "noise")]:
        np.testing.assert_allclose(k.local_blocks(ids), k0.local_blocks(ids), rtol=tol, atol=tol)
        np.testing.assert_allclose(k.local_blocks(ids, include_noise=True),
                                   k0.local_blocks(ids, include_noise=True), rtol=tol, atol=tol)
        np.testing.assert_allclose(k.block(ids[0], ids[1]), k0.block(ids[0], ids[1]),
                                   atol=tol, rtol=tol)
        c = k.cached(max_bytes=len(x)**2 * x.dtype.itemsize)
        for p in (k, c):
            for rhs in (b, b[:, 0], b[:, :1], b[:, :0], b[::-1].astype(np.float64), b * 1j):
                out = p @ rhs
                assert out.dtype == np.result_type(k.dtype, rhs.dtype)
                np.testing.assert_allclose(out, k0 @ rhs, atol=tol, rtol=tol)
            np.testing.assert_allclose(p.T @ b, k0.T @ b, atol=tol, rtol=tol)
            np.testing.assert_allclose(p.diag(), k0.diag(), atol=tol, rtol=tol)
    assert torch.get_num_threads() == before


@pytest.mark.parametrize("direct", [True, False, None])
def test_rectangular_and_empty(direct):
    rng = np.random.default_rng(97)
    x, y = rng.normal(size=(29, 12)), rng.normal(size=(17, 12))
    x += 1.e8
    y += 1.e8
    y[6] = x[7]
    k = kernels.matrix(x, y, kind="matern52", length_scale=2.45, direct=direct,
                       block_size=8, engine="torch")
    ref = k.with_params(engine="scipy")
    assert k.direct == (direct is True)
    b = rng.normal(size=(len(y), 3))
    a = rng.normal(size=(len(x), 3))
    np.testing.assert_allclose(k @ b, ref @ b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(k.T @ a, ref.T @ a, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(k.rmatvec(a[:, 0]), ref.T @ a[:, 0], rtol=1e-12, atol=1e-12)
    z = kernels.matrix(x, y[:0], engine="torch")
    np.testing.assert_array_equal(z @ b[:0], np.zeros_like(a))
    assert (z.T @ a).shape == (0, 3)


def test_large_offsets_and_extreme_scales():
    rng = np.random.default_rng(101)
    x: np.ndarray = rng.uniform(size=(9, 16)).astype(np.float32)
    x[1] = x[0] + 1.e-4
    k = kernels.matrix(x, engine="torch", length_scale=4.e-4)
    np.testing.assert_allclose(k @ np.eye(9), k.with_params(engine="scipy") @ np.eye(9),
                               atol=1.e-6)
    for scale in [1.e-260, 1.e260, 1.e308]:
        x = np.array([[-1.], [0.], [1.]]) * scale
        k = kernels.matrix(x, engine="torch", length_scale=scale)
        np.testing.assert_allclose(k @ np.eye(3), k.with_params(engine="scipy") @ np.eye(3),
                                   atol=1.e-14)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("d", [2, 7, 17])
def test_normalize_before_squaring_large_separations(dtype, kind, d):
    # A separation of ten lengths has a nonzero profile and derivative.
    # Both endpoints and the squared length fit, but the squared separation
    # is larger than the largest number of the working type.
    length = .875 * 2. ** (np.finfo(dtype).maxexp // 2 - 3)
    x = np.zeros((2, d), dtype=dtype)
    x[:, 0] = [-5. * length, 5. * length]
    k = kernels.matrix(x, kind=kind, length_scale=length, amplitude=np.sqrt(length),
                       block_size=2, engine="torch", direct=False)
    tol = 1.e-5 if dtype == np.float32 else 2.e-13
    ids = np.array([[0, 1]])
    for op in (k, k.derivative("length_scale"), k.derivative("x", axis=0)):
        ref = op.with_params(engine="scipy")
        expected = ref.block([0], [1])[0, 0]
        assert np.isfinite(expected) and expected != 0.
        np.testing.assert_allclose(op.block([0], [1])[0, 0], expected, atol=0., rtol=tol)
        np.testing.assert_allclose(op.local_blocks(ids)[0, 0, 1], expected, atol=0., rtol=tol)
        np.testing.assert_allclose((op @ np.array([0., 1.], dtype=dtype))[0],
                                   expected, atol=0., rtol=tol)


def test_inference_and_engine_validation():
    x = torch.rand((15, 2), dtype=torch.float64)
    k = kernels.matrix(x, engine="torch")
    b = torch.rand((len(x), 2), dtype=x.dtype)
    expected = k @ b.numpy()
    x.zero_()
    np.testing.assert_array_equal(k @ b, expected)
    with pytest.raises(ValueError, match="autograd"):
        kernels.matrix(x.requires_grad_(), engine="torch")
    with pytest.raises(ValueError, match="engine"):
        kernels.matrix([[0.]], engine="unavailable")
    with pytest.raises(TypeError):
        kernels.matrix([[0.]], engine="torch", direct="yes")  # type: ignore[call-overload]
    with pytest.raises(ValueError):
        kernels.matrix([[0.]], engine="scipy", direct=True)


def test_compile_only_full_tiles_and_reuse_scalar_inputs(monkeypatch):
    # A portable test for the compilation boundary, independent of installed
    # compiler and CPU. test_real_compiler uses the real one.
    from schurilu.kernels import _torch
    calls = []

    def compile_stub(fn, **opts):
        assert opts == {"fullgraph": True, "dynamic": False}

        def wrapped(x, y, length, factor):
            calls.append((x.shape[-1], y.shape[-1]))
            return fn(x, y, length, factor)
        return wrapped

    _torch._evaluator.cache_clear()
    monkeypatch.setattr(torch, "compile", compile_stub)
    try:
        x = np.arange(34.).reshape(17, 2)
        a = kernels.matrix(x, engine="torch", block_size=8, compile=True, length_scale=2.)
        for k in (a, a.with_params(length_scale=5., amplitude=2.)):
            out = k @ np.ones(len(x))
            np.testing.assert_allclose(out, k.with_params(engine="scipy") @ np.ones(len(x)))
        assert calls == [(8, 8)] * 6
        ids = np.array([[0, 1, 1], [5, 0, 9]])
        np.testing.assert_allclose(a.local_blocks(ids),
                                   a.with_params(engine="scipy").local_blocks(ids))
        assert len(calls) == 7
    finally:
        _torch._evaluator.cache_clear()


@pytest.mark.parametrize("threads", [1, 4])
def test_threads_and_solvers(threads):
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        rng = np.random.default_rng(17)
        x, b = rng.uniform(size=(129, 2)), rng.normal(size=(129, 2))
        a = kernels.matrix(x, engine="torch", length_scale=.19, block_size=64, noise=.2)
        reference = a.with_params(engine="scipy").block(slice(None), slice(None))
        y, info = si.pcg(a, b, method="pseudo", tol=1e-9)
        np.testing.assert_array_equal(info, 0)
        np.testing.assert_allclose(reference @ y, b, atol=1e-8)
        r = si.eigen.trlan(a.matvec, len(x), 3, which="LA", tol=1e-9)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, np.linalg.eigvalsh(reference)[:-4:-1], atol=1e-9)
        assert torch.get_num_threads() == threads
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize("ard", [True, False])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ard_and_coordinate_actions(ard, kind, dtype):
    rng = np.random.default_rng(229)
    x = rng.normal(size=(26, 5)).astype(dtype)
    x[0] = x[4]
    b = rng.normal(size=(len(x), 3)).astype(dtype)
    ids = rng.integers(0, len(x), (4, 6))
    ell = [.91, 1.3, .5, .81, 1.] if ard else .92
    a = kernels.matrix(x, kind=kind, amplitude=1.75, length_scale=ell, block_size=8)
    op = a.with_params(engine="torch")
    tol = 5.e-5 if dtype == np.float32 else 1.e-12
    for name, axis in [(None, None), ("length_scale", 0 if ard else None),
                       ("x", 1), ("y", 3), ("xy", (2, 2)), ("xy", (1, 4))]:
        ref = a if name is None else a.derivative(name, axis=axis)
        k = op if name is None else op.derivative(name, axis=axis)
        np.testing.assert_allclose(k @ b, ref @ b, rtol=tol, atol=tol)
        np.testing.assert_allclose(k.T @ b, ref.T @ b, rtol=tol, atol=tol)
        np.testing.assert_allclose(k.diag(), ref.diag(), rtol=tol, atol=tol)
        np.testing.assert_allclose(k.local_blocks(ids), ref.local_blocks(ids), rtol=tol, atol=tol)


def test_custom_torch_callback():
    def evaluate(x, y, *, length_scale):
        assert not torch.is_grad_enabled()
        assert x.device.type == y.device.type == length_scale.device.type == "cpu"
        return (x / length_scale) @ (y / length_scale).T

    spec = kernels.CustomKernel(evaluate, symmetric=True, engine="torch",
                                dtypes=(np.float32, np.float64))
    rng = np.random.default_rng(21)
    x = rng.normal(size=(27, 3))
    scales = [1., .5, .75]
    k = kernels.matrix(x, kind=spec, engine="torch", length_scale=scales, block_size=8)
    dense = (x / scales) @ (x / scales).T
    np.testing.assert_allclose(k @ np.eye(len(x)), dense, atol=1.e-13)
    np.testing.assert_allclose(k.diag(), dense.diagonal())
    idx = np.array([[1, 15], [22, 7]])
    np.testing.assert_allclose(k.local_blocks(idx), dense[idx[:, :, None], idx[:, None, :]])

    def invalid(x, y, *, length_scale):
        return np.ones((len(x), len(y)))

    bad = kernels.CustomKernel(invalid, symmetric=True, engine="torch")
    with pytest.raises(TypeError, match="CPU tensor"):
        k.with_params(kind=bad) @ np.ones(len(x))


@pytest.mark.parametrize("dim", [1, 2, 16])
def test_compiled_graphs_ignore_source_partition_sizes(monkeypatch, dim):
    """Graphs depend on the tile, not on the number of points in the whole set."""
    from schurilu.kernels import _torch

    graphs = []

    def record(fn, **options):
        graphs.append(fn)
        return fn

    _torch._evaluator.cache_clear()
    monkeypatch.setattr(torch, "compile", record)
    try:
        rng = np.random.default_rng(316)
        scales = np.linspace(.9, 1.4, dim) * np.sqrt(dim)
        for n in (17, 21, 25):
            x, y = rng.normal(size=(n, dim)), rng.normal(size=(n + 3, dim))
            values = rng.normal(size=(n, 2))
            ids = rng.integers(0, n, size=(5, 4))
            params: Any = dict(engine="torch", compile=True, block_size=8,
                               kind="matern52", length_scale=scales, noise=.2)
            k = kernels.matrix(x, **params)
            params["noise"] = 0.
            cross = kernels.matrix(y, x, **params)
            for op in (k, cross):
                np.testing.assert_allclose(op @ values, op.with_params(engine="scipy") @ values,
                                           atol=3.e-12)
            np.testing.assert_allclose(k.local_blocks(ids),
                                       k.with_params(engine="scipy").local_blocks(ids),
                                       atol=3.e-12)
            assert len(graphs) == 2  # one full tile, one neighborhood batch
    finally:
        _torch._evaluator.cache_clear()


@pytest.mark.parametrize("dtype,ell,delta,unit", [
    (np.float64, 1.e-112, 1.e-168, 1.e-170),
    (np.float32, 1.e-16, 1.e-24, 1.e-25),
])
@pytest.mark.parametrize("kind,curvature", [
    ("gaussian", 1.), ("matern32", 3.), ("matern52", 5./3.),
])
@pytest.mark.parametrize("dim", [1, 6])
def test_torch_partials_at_small_distances(dtype, ell, delta, unit, kind, curvature, dim):
    x = np.zeros((2, dim), dtype=dtype)
    x[1, 0] = delta
    k = kernels.matrix(x, engine="torch", kind=kind, length_scale=ell)
    expected = np.array([[0., curvature], [curvature, 0.]])
    d = k.derivative("length_scale")
    np.testing.assert_allclose(d @ np.eye(2, dtype=dtype), expected, rtol=2.e-6)
    np.testing.assert_allclose(d.local_blocks([[0, 1]])[0], expected, rtol=2.e-6)
    x[1, 0] = unit
    h = kernels.matrix(x, engine="torch", kind=kind, length_scale=unit, amplitude=unit)
    dxy = h.derivative("xy", axis=(0, 0))
    np.testing.assert_allclose(dxy.diag(), curvature, rtol=2.e-6)
    reference = kernels.matrix((x / unit).astype(float), kind=kind)
    g = reference.derivative("xy", axis=(0, 0)) @ np.eye(2)
    np.testing.assert_allclose(dxy @ np.eye(2), g, atol=2.e-6)


def test_torch_large_partial_scale_preserves_exact_zeros():
    x = np.array([[0.], [1.e-200]])
    k = kernels.matrix(x, engine="torch", amplitude=1.e100, length_scale=1.e-150)
    d = k.derivative("x", axis=0)
    np.testing.assert_allclose(d @ np.eye(2), [[0., 1.e300], [-1.e300, 0.]], rtol=1.e-12)
    with pytest.raises(FloatingPointError, match="kernel derivative"):
        k.derivative("xy", axis=(0, 0)).diag()


@pytest.mark.parametrize("dtype,delta", [(np.float32, 1.e-7), (np.float64, 1.e-15)])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("ard", [False, True])
def test_partials_preserve_nearby_points_before_centering(dtype, delta, kind, ard):
    x = np.zeros((3, 4), dtype=dtype)
    x[1, :2] = delta
    x[2, :2] = 10.
    # Shifting these samples by the middle of the bounding box maps
    # the first two points to exactly the same stored coordinates.
    kw = dict(kind=kind, length_scale=[10.]*4 if ard else 10., amplitude=10./np.sqrt(delta))
    tol = 2.e-6 if dtype == np.float32 else 1.e-13
    for y in (None, x[1:]):
        reference = kernels.matrix(x, y, **kw)
        parent = reference.with_params(engine="torch")
        assert not parent.direct
        j = int(y is None)
        for name, axis in [("x", 0), ("y", 1), ("xy", (0, 1)),
                           ("length_scale", 0 if ard else None)]:
            expected = reference.derivative(name, axis=axis).block([0], [j])[0, 0]
            assert expected != 0.
            op = parent.derivative(name, axis=axis)
            assert op.direct
            np.testing.assert_allclose(op.block([0], [j]), expected, atol=0., rtol=tol)
            np.testing.assert_allclose((op @ np.eye(op.shape[1]))[0, j], expected,
                                       atol=0., rtol=tol)
            if y is None:
                np.testing.assert_allclose(op.local_blocks([[0, 1]])[0, 0, 1], expected,
                                           atol=0., rtol=tol)
        assert not parent.direct


@pytest.mark.parametrize("dtype,scale", [(np.float32, 500.), (np.float64, 1.)])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
def test_gram_covariance_at_repeated_points(dtype, scale, kind):
    x = (scale * np.random.default_rng(8102).normal(size=(64, 4))).astype(dtype)
    copies = np.concatenate((x, x))
    rtol = 128 * float(np.finfo(float).eps)
    args = dict(kind=kind, amplitude=1.5, engine="torch", block_size=32)
    for op in (kernels.matrix(x, noise=.5, **args),
               kernels.matrix(copies, noise=.5, **args),
               kernels.matrix(x, x[::-1], **args)):
        assert not op.direct
        i = np.arange(64)
        diagonal = op.is_self and len(op.X) == 64
        j = i if diagonal else (i+64 if op.is_self else i[::-1])
        for k, value, noise in [(op, 2.25, .5), (op.derivative("amplitude"), 3., 0.),
                                (op.derivative("noise"), 0., 1.)]:
            expected = value + (noise if diagonal else 0.)
            np.testing.assert_allclose(k.block(i, j).diagonal(), expected, rtol=rtol)
            np.testing.assert_allclose((k @ np.eye(k.shape[1], dtype=dtype))[i, j], expected,
                                       rtol=rtol)
            if k.is_self:
                batches = k.local_blocks(np.column_stack((i, j, i)))
                np.testing.assert_allclose(batches[:, 0, :], value, rtol=rtol)
                np.testing.assert_allclose(k.block(i, j, include_noise=False).diagonal(), value,
                                           rtol=rtol)


@pytest.mark.parametrize("dense", [True, False])
@pytest.mark.parametrize("rectangular", [True, False])
def test_gram_ties_with_signed_zeros_and_partial_tiles(dense, rectangular):
    rng = np.random.default_rng(982)
    x = (rng.normal(size=(39, 6))*4.).astype(np.float32)
    x[2, 0] = 0.
    x[5] = x[2]
    x[5, 0] = -0.
    x[37] = x[5]
    if dense:
        x[:36] = x[2].copy()
        x[0, 0] = -0.
    y = x[::-1].copy()[:31] if rectangular else None
    k = kernels.matrix(x, y, amplitude=1.5, length_scale=4.,
                       block_size=8, engine="torch")
    assert not k.direct
    ties = (k.X[:, None] == k.Y).all(axis=-1)
    expected = k.with_params(engine="scipy") @ np.eye(k.shape[1])
    for a in (k, k.cached(max_bytes=k.shape[0]*k.shape[1]*4)):
        out = a @ np.eye(a.shape[1])
        np.testing.assert_allclose(out[ties], 2.25, rtol=1e-6)
        np.testing.assert_allclose(out, expected, atol=3.e-6)
        adjoint = a.T @ np.eye(a.shape[0])
        np.testing.assert_allclose(adjoint[ties.T], 2.25, rtol=1e-6)


@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("ard", [False, True])
def test_gram_product_loses_no_digits(kind, ard):
    # Clusters of close points in domains of growing width. The default has to
    # leave the dot products before their cancellation shows.
    rng = np.random.default_rng(5)
    used = set()
    for dtype, tol in ((np.float32, 4e-7), (np.float64, 4e-14)):
        for width in (1., 3., 5., 8., 20., 2e3):
            centers = rng.uniform(-width, width, size=(12, 1, 5))
            x: Any = (centers + rng.normal(size=(12, 5, 5))).reshape(60, 5).astype(dtype)
            K: Any = kernels.matrix(x, kind=kind, length_scale=np.full(5, 1.5) if ard else 1.5,
                                    engine="torch", block_size=16)
            used.add((dtype, K.direct))
            exact: Any = K.with_params(engine="scipy").block(slice(None), slice(None))
            np.testing.assert_allclose(K @ np.eye(60).astype(dtype), exact, atol=tol, rtol=0)
            np.testing.assert_allclose(K.local_blocks([np.arange(60)])[0], exact, atol=tol, rtol=0)
    assert used == {(np.float32, False), (np.float64, False), (np.float64, True)}


def test_wide_domain_keeps_float32_matrices_definite():
    rng = np.random.default_rng(1)
    points = rng.uniform(-10, 10, size=(20, 1, 5)) + .3 * rng.normal(size=(20, 15, 5))
    x = points.reshape(300, 5).astype(np.float32)
    K = kernels.matrix(x, noise=3e-4, engine="torch")
    w = np.linalg.eigvalsh(K.block(slice(None), slice(None)).astype(float))
    assert w[0] > 2.9e-4
    b = rng.normal(size=300).astype(np.float32)
    y, info = si.pcg(K, b, tol=1e-2, maxiter=3000)
    exact = kernels.matrix(x.astype(float), noise=3e-4)
    assert info == 0 and np.linalg.norm(exact @ y - b) < 2e-2 * np.linalg.norm(b)


@pytest.mark.skipif(sys.platform != "linux" or not torch._dynamo.is_dynamo_supported()
                    or not shutil.which(os.environ.get("CXX", "g++")),
                    reason="needs torch.compile and a C++ compiler")
@pytest.mark.filterwarnings("ignore")
def test_real_compiler():
    x = np.random.default_rng(3).normal(size=(40, 5))
    for dtype in (np.float32, np.float64):
        K: Any = kernels.matrix(x.astype(dtype), kind="matern52", length_scale=2.,
                                engine="torch", compile=True, block_size=16)
        assert K.direct == (dtype == np.float32)
        for op in (K, K.with_params(length_scale=3.)):
            eye = np.eye(40).astype(dtype)
            np.testing.assert_allclose(op @ eye, op.with_params(engine="scipy") @ eye,
                                       atol=20 * np.finfo(dtype).eps)


def test_length_scale_with_gradient():
    with pytest.raises(ValueError, match="length_scale must be detached"):
        kernels.matrix(np.ones((2, 2)), length_scale=torch.ones(2, requires_grad=True))


def test_large_batches_go_in_parts():
    x = np.random.default_rng(8).normal(size=(50, 6))
    ids = np.random.default_rng(9).integers(0, 50, size=(37, 9))
    K = kernels.matrix(x, noise=.1, engine="torch", block_size=6)    # 7 rows at a time
    for op in (K, K.derivative("x", axis=2)):
        np.testing.assert_allclose(op.local_blocks(ids, include_noise=True),
                                   op.with_params(engine="scipy").local_blocks(
                                       ids, include_noise=True), atol=1e-13)


@pytest.mark.parametrize("name", ["bfloat16", "float16"])
def test_torch_products_ignore_autocast(name):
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
def test_torch_accepts_negative_strides(columns):
    x = np.random.default_rng(0).random((5, 2))
    k = kernels.matrix(x, engine="torch")
    b = np.arange(5. * columns).reshape(5, columns)
    np.testing.assert_allclose(k @ b[:, ::-1], k @ b)


def test_torch_neighborhoods_bound_the_coordinates(monkeypatch):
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


@pytest.mark.parametrize("d", [4, 60, 784, 5000])
def test_error_of_the_dot_product_identity(d):
    """The bound that the default uses, also on other processors."""
    rng = np.random.default_rng(d)
    # Equal coordinates round in the same direction, and the errors add up.
    # Up to 64 of them the BLAS may add every product to the sum of the norms.
    for x, bound in ((rng.normal(size=(30, d)), max(8, min(d, 16 + d/32))),
                     (np.repeat(rng.normal(size=(30, 1)), d, axis=1), d if d <= 64 else d/2)):
        x = x / np.linalg.norm(x, axis=1).max()
        exact = ((x[:, None].astype(np.longdouble) - x[None])**2).sum(axis=2)
        k = kernels.matrix(x, engine="torch", direct=False)
        assert not k.direct
        t = k._torch.x
        r2 = _torch._distance2(t, t, torch.tensor(1., dtype=torch.float64), False, 0).numpy()
        radius2 = float((k._torch.x**2).sum(dim=0).max())
        assert np.abs(r2 - exact).max() <= max(8, bound) * 2.3e-16 * radius2


def test_scaled_data_in_many_dimensions_takes_the_matrix_product():
    x = np.random.default_rng(0).normal(size=(50, 784))
    assert not kernels.matrix(x, length_scale=28., engine="torch").direct
    assert kernels.matrix(x, length_scale=10., engine="torch").direct


@pytest.mark.parametrize("ard", [False, True])
def test_small_terms_next_to_a_large_one_in_float32(ard):
    d = 4096
    x = np.zeros((3, d), dtype=np.float32)
    x[1] = 2e-4
    x[1, 0], x[2, 0] = 1., 500.
    length = np.ones(d) if ard else 1.
    exact = kernels.matrix(x.astype(float), length_scale=length).block([0], [1])
    for direct in (None, True, False):
        k = kernels.matrix(x, length_scale=length, engine="torch", direct=direct)
        # Up to 31 coordinates are added to the large one in float32.
        np.testing.assert_allclose(k.block([0], [1]), exact, rtol=2e-6 if ard else 3e-7)


@pytest.mark.parametrize("d", [16, 65])
@pytest.mark.parametrize("ard", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_float32_matrix_stays_definite(d, ard, compiled, monkeypatch):
    # Each small square alone is half a rounding error of the large one.
    x = np.zeros((4, d), dtype=np.float32)
    x[2:, 0] = 1.
    x[:, 1:32] = np.array([0., 2.**-20, 2.**-12, 2.**-12 + 2.**-20])[:, None]
    x = np.repeat(x, 32, axis=0)
    k = kernels.matrix(x, length_scale=np.ones(d) if ard else 1., noise=1e-5, engine="torch",
                       direct=True, block_size=64)
    # Run the graph of a compiled tile without the compiler.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiled)
    a = k @ np.eye(len(x), dtype=np.float32)
    assert np.linalg.eigvalsh(a.astype(float))[0] > 5e-6


@pytest.mark.parametrize("engine", ["scipy", "torch"])
def test_curvature_of_the_gaussian_vanishes_at_one_length_scale(engine):
    x = np.array([[0.], [2.**-50]], dtype=np.float32)
    k = kernels.matrix(x, length_scale=2.**-50, amplitude=1e13, engine=engine)
    assert k.derivative("xy", axis=(0, 0)).block([0], [1]) == 0.
    points = np.random.default_rng(0).random((40, 2))
    K = kernels.matrix(points, length_scale=.4, engine=engine)
    curvature = K.derivative("xy", axis=(0, 0)).block(range(40), range(40))
    np.testing.assert_array_equal(curvature, curvature.T)


def test_partials_do_not_depend_on_the_rest_of_the_block():
    # The coefficient (amplitude / length)² exceeds float32, the partial does not.
    x, y = np.zeros((1, 1), "f"), np.array([[1.5e-14], [1e-34]], "f")
    k = kernels.matrix(x, y, length_scale=1e-15, amplitude=1e10, engine="torch")
    d = k.derivative("xy", axis=(0, 0))
    np.testing.assert_allclose(d.block([0], [0]), [[-3105.42]], rtol=1e-3)
    k = kernels.matrix(x, y[:1], length_scale=1e-15, amplitude=1e10, engine="torch")
    np.testing.assert_allclose(k.derivative("xy", axis=(0, 0)) @ np.ones(1, "f"), [-3105.42],
                               rtol=1e-3)


def test_custom_kernel_inside_autocast():
    def fn(x, y, length_scale):
        return torch.exp(-(x @ y.mT) / length_scale)
    kernel = kernels.CustomKernel(fn, symmetric=True, dtypes=(np.float32,), engine="torch")
    x = np.random.default_rng(0).random((20, 3)).astype(np.float32)
    k = kernels.matrix(x, kind=kernel, dtype=np.float32, engine="torch")
    calls = [lambda: k.block([0, 1], [2]), k.diag, lambda: k.local_blocks([[0, 3]]),
             lambda: k.cached(max_bytes=10**4) @ x]
    expected = [f() for f in calls]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for f, want in zip(calls, expected):
            np.testing.assert_allclose(f(), want, rtol=1e-5)
