"""Public PTSS boundaries and checks against independent covariance matrices."""

import sys

import numpy as np
import pytest

from schurilu.kernels import matrix, ptss
from schurilu.kernels._ptss import hierarchical_matrix

X = np.arange(24.).reshape(8, 3) / 5


@pytest.fixture(scope="module")
def backend():
    return pytest.importorskip("ptss")


def test_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "ptss", None)
    with pytest.raises(ImportError, match="ptss_cext"):
        ptss.hss(X)
    np.testing.assert_equal(matrix(X).diag(), np.ones(len(X)))


@pytest.mark.parametrize("options,match", [
    (dict(leaf_size=0), "leaf_size"),
    (dict(leaf_size=2**33), "index limit"),
    (dict(nthreads=0), "nthreads"),
    (dict(dtype=np.float16), "dtype"),
    (dict(kind="unknown"), "kind"),
    (dict(nu=2.5), "nu"),
    (dict(kind="matern", nu=1.), "nu"),
    (dict(kind="matern"), "nu"),
    (dict(noise=-1.), "noise"),
    (dict(amplitude=1e150, dtype=np.float32), "amplitude"),
    (dict(amplitude=1e-25, dtype=np.float32), "underflows"),
    (dict(length_scale=1e-200), "length_scale"),
    (dict(length_scale=[1., 2., 3.]), "length_scale"),
    (dict(compression_tol=0.), "compression_tol"),
    (dict(compression_tol=np.nan), "compression_tol"),
    (dict(impl="omp_v1"), "impl"),
    (dict(engine="torch"), "engine"),
])
def test_invalid_options_precede_native_import(options, match):
    with pytest.raises((TypeError, ValueError, OverflowError), match=match):
        ptss.h2(X, **options)


def test_invalid_shapes_and_schur_parameters():
    with pytest.raises(ValueError, match="self-covariance"):
        hierarchical_matrix(X, X, storage="hss")
    with pytest.raises(ValueError, match="storage"):
        hierarchical_matrix(X, storage="auto")
    with pytest.raises(ValueError, match="nonempty"):
        ptss.hss(X[:0])
    with pytest.raises(ValueError, match="finite"):
        ptss.hss(X + np.inf)
    with pytest.raises(ValueError, match="rescale"):
        ptss.hss(X * 1.e180)
    with pytest.raises(ValueError, match="coordinates"):
        ptss.h2(np.ones((2, 4)))
    with pytest.raises(ValueError, match="axis"):
        ptss.schur_hss(X, axis=3)
    with pytest.raises(ValueError, match="noise"):
        ptss.schur_hss(X, noise=.02)


@pytest.mark.parametrize("storage", ["hss", "h2"])
@pytest.mark.parametrize("n", [1, 8])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dtype_shape_copies_and_noise(backend, storage, n, dtype):
    points = X[:n].astype(dtype)
    params = dict(kind="gaussian", length_scale=1.7, amplitude=1.25, noise=.13)
    k = hierarchical_matrix(points, storage=storage, **params)
    ref = matrix(points, **params)
    points[:] = 17.
    assert k.dtype == dtype
    assert not k.X.flags.writeable and k.X is k.Y
    with pytest.raises(AttributeError):
        k.amplitude = .8
    assert k.storage_stats()["point_layout_copy_bytes"] == (0 if n == 1 else k.X.nbytes)
    b = np.random.default_rng(37).normal(size=(n, 6)).astype(dtype)
    for z in (b[:, 0], b[:, :1], b[:, ::2], b[:, :0], np.asfortranarray(b)):
        y = k @ z
        assert y.dtype == dtype and y.shape == z.shape
        np.testing.assert_allclose(y, ref @ z, atol=2.e-6)
        np.testing.assert_allclose(k.T @ z, y, atol=2.e-6)
    stats = k.storage_stats()
    assert stats["native_apply_calls"] > 0 and stats["native_setup_seconds"] >= 0.
    assert n == 1 or stats["rhs_copy_bytes"] > 0
    if storage == "hss":
        assert stats["total_representation_bytes"] > 0
        assert stats["result_copy_bytes"] > 0
        assert "solve" not in k.capabilities
        with pytest.raises(NotImplementedError, match="shift"):
            k.solve(b)
    rows, cols = [-1, 0, 0], [0, -1]
    for sig in (True, False):
        np.testing.assert_allclose(k.block(rows, cols, include_noise=sig),
                                   ref.block(rows, cols, include_noise=sig), atol=2e-6)
    for name in ("noise", "amplitude"):
        a, r = k.derivative(name), ref.derivative(name)
        np.testing.assert_allclose(a @ b, r @ b, atol=3.e-6)
        np.testing.assert_allclose(a.diag(), r.diag())
        with pytest.raises(ValueError):
            a.derivative(name)
    np.testing.assert_allclose(k.diag(), ref.diag())
    np.testing.assert_allclose(k.with_params(noise=.2).diag(), ref.with_params(noise=.2).diag())
    for bad in (1j * b, np.full_like(b, np.nan)):
        with pytest.raises(ValueError):
            k @ bad


@pytest.mark.parametrize("kind,nu", [("gaussian", None), ("matern32", None),
                                     ("matern52", None), ("matern", 2.5)])
def test_h2_physical_derivatives(backend, kind, nu):
    # One leaf exercises the native derivative interface without proxy-point setup.
    points = np.vstack((X, X[-1]))
    k = ptss.h2(points, kind=kind, nu=nu, length_scale=.92, amplitude=1.3, noise=.12)
    ref = matrix(points, kind="matern52" if nu else kind, length_scale=.92,
                 amplitude=1.3, noise=.12)
    z = np.random.default_rng(18).normal(size=(len(points), 4))
    for b in (z[:, 0], z[:, :1], z[:, ::2], z[:, :0]):
        y, *partials = k.with_grad(b)
        np.testing.assert_allclose(y, ref @ b, atol=1e-10)
        assert len(partials) == 3
        for name, action in zip(k.derivative_names, partials):
            np.testing.assert_allclose(action, ref.derivative(name) @ b, atol=1e-10)
            np.testing.assert_allclose(k.derivative(name) @ b, action, atol=1e-10)
    with pytest.raises(ValueError, match="scalar"):
        k.derivative("length_scale", axis=0)


def test_h2_compressed(backend):
    points = np.linspace(0., 1., 145)[:, None]
    k = ptss.h2(points, compression_tol=1e-6, length_scale=.2, leaf_size=24)
    ref = matrix(points, length_scale=.2)
    b = np.random.default_rng(37).normal(size=(len(points), 2))
    for actual, target in zip(k.with_grad(b),
                              [ref] + [ref.derivative(p) for p in k.derivative_names]):
        expected = target @ b
        assert np.linalg.norm(actual - expected) < 1e-5 * np.linalg.norm(expected)


@pytest.mark.parametrize("kind,nu", [("gaussian", None), ("matern32", None),
                                     ("matern52", None), ("matern", 2.5)])
def test_hss_derivatives_and_transpose(backend, kind, nu):
    rng = np.random.default_rng(415)
    x = rng.normal(size=(48, 4))
    k = ptss.hss(x, kind=kind, nu=nu, length_scale=1.3, amplitude=1.4, noise=.08,
                 leaf_size=12, compression_tol=1.e-10)
    kwargs = dict(kind="matern52" if nu else kind, length_scale=1.3, amplitude=1.4)
    e = np.eye(x.shape[1]) * 1.e-4

    def dense(dx, dy):
        return matrix(x + dx, x + dy, **kwargs).block(slice(None), slice(None))

    dx = (dense(e[2], 0) - dense(-e[2], 0)) / 2.e-4
    dxy = (dense(e[2], e[1]) - dense(e[2], -e[1])
           - dense(-e[2], e[1]) + dense(-e[2], -e[1])) / 4.e-8
    b = rng.normal(size=(len(x), 3))
    for name, axis, ref in [("x", 2, dx), ("y", 2, -dx), ("xy", (2, 1), dxy)]:
        d = k.derivative(name, axis=axis)
        np.testing.assert_allclose(d @ b, ref @ b, atol=2.e-6)
        np.testing.assert_allclose(d.T @ b, ref.T @ b, atol=2.e-6)
        np.testing.assert_allclose(d.diag(), ref.diagonal(), atol=2.e-6)
    with pytest.raises(ValueError, match="axis"):
        k.derivative("xy", axis=2)
    with pytest.raises(ValueError, match="axis"):
        k.derivative("x", axis=-1)
    with pytest.raises(ValueError, match="derivatives"):
        k.derivative("length_scale")


@pytest.mark.parametrize("impl", ["serial", "omp_v1"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_schur_and_ulv(backend, impl, dtype):
    rng = np.random.default_rng(35)
    x = (.47 * np.arange(85) + rng.uniform(-.04, .04, 85)).astype(dtype)
    amp, ell = 1.23, .51
    r = x.astype(float)[:, None] - x
    u = np.sqrt(5.) * np.abs(r) / ell
    v = np.exp(-u) * amp ** 2
    b = v * (1. + u + u ** 2 / 3.)
    e = -v * 5. * r * (1 + u) / (3. * ell ** 2)
    c = v * 5. * (1 + u - 5. * (r / ell) ** 2) / (3. * ell ** 2)
    s = c - e @ np.linalg.solve(b, e.T)
    tol = 1e-5 if dtype == np.float32 else 1e-9
    B, S = ptss.schur_hss(x[:, None], kind="matern52", length_scale=ell, amplitude=amp,
                          compression_tol=tol, impl=impl, leaf_size=16)
    rhs = rng.normal(size=(len(x), 3)).astype(dtype)
    for k, dense_ref in [(B, b), (S, s)]:
        assert "solve" in k.capabilities and k.accepts_blocks
        np.testing.assert_allclose(k.diag(), np.diag(dense_ref), atol=10 * tol, rtol=10 * tol)
        for z in (rhs[:, 0], rhs[:, 1:2], rhs[:, :0], rhs):
            answer = k.solve(z)
            assert answer.shape == z.shape and answer.dtype == dtype
            np.testing.assert_allclose(k @ answer, z, atol=10 * tol)
            np.testing.assert_allclose(dense_ref @ answer, z, atol=50 * tol)
        with pytest.raises(ValueError):
            k.solve(rhs[:-1])
    assert S.role == "schur" and "derivative" not in S.capabilities


def test_zero_scale_and_singular(backend):
    k = ptss.hss(X, amplitude=0., noise=.2)
    b = np.arange(len(X), dtype=float)
    np.testing.assert_allclose(k.solve(b), 5 * b)
    with pytest.raises(np.linalg.LinAlgError):
        k.with_params(noise=0.).solve(b)


@pytest.mark.parametrize("dtype, offset", [(np.float32, 1.e4), (np.float64, 1.e9)])
def test_translated_hss_and_schur(backend, dtype, offset):
    x = np.random.default_rng(324).normal(size=(12, 4)).astype(dtype) + dtype(offset)
    options = dict(length_scale=1.5, amplitude=1.3)
    ref = matrix(x.astype(float), **options)
    eye = np.eye(len(x), dtype=dtype)
    b = ref @ eye
    e = ref.derivative("x", axis=2) @ eye
    c = ref.derivative("xy", axis=(2, 2)) @ eye
    s = c - e @ np.linalg.solve(b, e.T)
    B, S = ptss.schur_hss(x, kind="gaussian", axis=2, **options)
    h = ptss.hss(x, noise=.2, **options)
    tol = 1.e-5 if dtype == np.float32 else 2.e-12
    for op, dense in [(B, b), (S, s), (h, b + .2 * eye)]:
        np.testing.assert_array_equal(op.X, x)
        np.testing.assert_allclose(op @ eye, dense, atol=tol)
    np.testing.assert_allclose(B.solve(eye) @ b, eye, atol=tol)
    with pytest.raises(ValueError, match="dot products"):
        h.with_params(length_scale=1.e-10)


@pytest.mark.parametrize("kind, nu", [("gaussian", None), ("matern32", None),
                                      ("matern52", None), ("matern", 2.1)])
@pytest.mark.parametrize("dtype, power", [(np.float32, 45), (np.float32, -45),
                                           (np.float64, 370), (np.float64, -370)])
def test_hierarchical_derivatives_in_extreme_units(backend, kind, nu, dtype, power):
    unit = 2. ** power
    # Use a well-conditioned Schur complement even for the Gaussian.
    x = 1.5 * np.arange(4.)[:, None]
    scaled = (x * unit).astype(dtype)
    eye = np.eye(len(x), dtype=dtype)
    opts = dict(kind=kind, nu=nu, amplitude=1.3)
    ref = matrix(x, **opts)
    b = ref @ eye
    e = ref.derivative("x", axis=0) @ eye
    c = ref.derivative("xy", axis=(0, 0)) @ eye
    s = c - e @ np.linalg.solve(b, e.T)
    tol = 2.e-5 if dtype == np.float32 else 1.e-11
    k = ptss.h2(scaled, length_scale=unit, noise=.17, **opts)
    y, dl, df, ds = k.with_grad(eye)
    np.testing.assert_allclose(y, b + .17 * eye, atol=tol)
    np.testing.assert_allclose(dl.astype(float) * unit, ref.derivative("length_scale") @ eye,
                               atol=tol)
    np.testing.assert_array_equal(k.derivative("length_scale") @ eye, dl)
    np.testing.assert_allclose(df, ref.derivative("amplitude") @ eye, atol=tol)
    np.testing.assert_array_equal(ds, eye)

    B, S = ptss.schur_hss(scaled, length_scale=unit, **opts)
    np.testing.assert_allclose(B @ eye, b, atol=tol)
    np.testing.assert_array_equal(B.X, scaled)
    for name, axis, expected, scale in [("x", 0, e, unit), ("y", 0, -e, unit),
                                       ("xy", (0, 0), c, unit ** 2)]:
        d = B.derivative(name, axis=axis)
        np.testing.assert_allclose((d @ eye).astype(float) * scale, expected, atol=tol)
        np.testing.assert_allclose((d.T @ eye).astype(float) * scale, expected.T, atol=tol)
    np.testing.assert_allclose((S @ eye).astype(float) * unit ** 2, s, atol=tol)
    np.testing.assert_allclose(s @ (S.solve(eye).astype(float) / unit ** 2), eye, atol=tol)


def test_pure_shift_solve_overflow(backend):
    op = ptss.hss([[1.]], amplitude=0., noise=1.e-310)
    with pytest.raises(FloatingPointError):
        op.solve([1.])


@pytest.mark.parametrize("build", [ptss.h2, ptss.hss])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unshifted_selectors_preserve_signal_under_large_noise(backend, build, dtype):
    x = np.array([[0.], [1.], [1.]], dtype=dtype)
    op = build(x, amplitude=1.3, noise=1.e30)
    ref = matrix(x, amplitude=1.3)
    rows, cols = [0, -1, -1, 1], [1, 0, 1, 2] * 9
    np.testing.assert_allclose(op.block(rows, cols, include_noise=False),
                               ref.block(rows, cols), rtol=3.e-7)
    np.testing.assert_array_equal(op.derivative("noise").block(rows, cols, include_noise=False), 0.)


@pytest.mark.parametrize("build", [
    lambda opts: ptss.h2(X, **opts),
    lambda opts: ptss.hss(X, **opts),
    lambda opts: ptss.schur_hss(X, **opts),
    lambda opts: ptss.preconditioner(X, rank=2, noise=.2, **opts),
    lambda opts: ptss.gpr(X, X[:, 0], **opts),
    lambda opts: ptss.gpc(X, np.arange(len(X)) % 2, **opts),
])
def test_native_general_matern_order_limit(build, monkeypatch):
    monkeypatch.setitem(sys.modules, "ptss", None)
    # A large native Bessel order can silently map a near-coincident pair
    # to zero. Also check a double that rounds to the boundary in float32.
    for nu, dtype in [(1000., np.float64), (128. - 1.e-7, np.float32)]:
        with pytest.raises(ValueError, match="nu"):
            build(dict(kind="matern", nu=nu, dtype=dtype))


@pytest.mark.parametrize("build", [ptss.direct, ptss.h2])
def test_near_coincident_general_matern_length_partial(backend, build):
    x = np.array([[0.], [1.e-7]])
    k = build(x, kind="matern", nu=np.nextafter(1., 2.))
    b = np.eye(2)
    # The native length derivative loses accuracy for nearly coincident points.
    with pytest.raises(ValueError, match="too close"):
        k.with_grad(b)
    with pytest.raises(ValueError, match="too close"):
        k.derivative("length_scale") @ b
    np.testing.assert_allclose(k.derivative("amplitude") @ b, 2. * (k @ b))
    np.testing.assert_array_equal(k.derivative("noise") @ b, b)


def test_matern_cutoff_distinguishes_duplicates_from_nearby_points(backend):
    opts = dict(kind="matern", nu=1.00001)
    x = np.array([[0.], [1.e-7]])
    y = np.zeros((3, 1))
    duplicate = ptss.direct(y, **opts)
    np.testing.assert_array_equal(duplicate.with_grad(np.ones(3))[1], 0.)
    cross = ptss.direct(x, y, **opts)
    with pytest.raises(ValueError, match="too close"):
        cross.derivative("length_scale").T @ np.ones(2)
    distant = ptss.direct(x, y + 1., **opts)
    assert np.isfinite(distant.with_grad(np.ones(3))[1]).all()
    with pytest.raises(ValueError, match="too close"):
        ptss.hss(x, **opts).derivative("xy", axis=(0, 0))
    with pytest.raises(ValueError, match="too close"):
        ptss.schur_hss(x, **opts)
    p = ptss.preconditioner(x, rank=1, lfil=1, noise=.2, **opts)
    with pytest.raises(ValueError, match="too close"):
        p.gradient_traces()
    with pytest.raises(ValueError, match="too close"):
        p.derivatives(np.ones(2))
    gp = ptss.gpr(x, [.5, .3], exact=True, **opts)
    with pytest.raises(ValueError, match="too close"):
        gp.loss_grad([0., 0., 0.])
    assert np.isfinite(gp.loss_grad([-5., 0., 0.])[0])
