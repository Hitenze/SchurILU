"""CPU Torch covariance evaluation and interchange with the solver API."""

import numpy as np
import pytest
import torch

import schurilu as si
from schurilu import kernels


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
    assert op.is_symmetric and "local_blocks" in op.capabilities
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
    assert k.direct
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
        kernels.matrix([[0.]], engine="torch", direct="yes")
    with pytest.raises(ValueError):
        kernels.matrix([[0.]], engine="scipy", direct=True)


def test_compile_only_full_tiles_and_reuse_scalar_inputs(monkeypatch):
    # A portable test for the compilation boundary, independent of installed
    # compiler and CPU. benchmarks/kernels.py exercises the real compiler.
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
            params = dict(engine="torch", compile=True, block_size=8,
                          kind="matern52", length_scale=scales, noise=.2)
            k = kernels.matrix(x, **params)
            cross = kernels.matrix(y, x, **dict(params, noise=0.))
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
    x[2, :2] = 100.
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


@pytest.mark.parametrize("dtype,scale", [(np.float32, 5.), (np.float64, 500.)])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
def test_gram_covariance_retains_exact_ties_across_tiles(dtype, scale, kind):
    x = (scale * np.random.default_rng(8102).normal(size=(64, 4))).astype(dtype)
    copies = np.concatenate((x, x))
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
            np.testing.assert_array_equal(k.block(i, j).diagonal(), expected)
            np.testing.assert_array_equal((k @ np.eye(k.shape[1], dtype=dtype))[i, j], expected)
            if k.is_self:
                batches = k.local_blocks(np.column_stack((i, j, i)))
                np.testing.assert_array_equal(batches[:, 0, :], value)
                np.testing.assert_array_equal(k.block(i, j, include_noise=False).diagonal(), value)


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
        np.testing.assert_array_equal(out[ties], 2.25)
        np.testing.assert_allclose(out, expected, atol=3.e-6)
        adjoint = a.T @ np.eye(a.shape[0])
        np.testing.assert_array_equal(adjoint[ties.T], 2.25)
