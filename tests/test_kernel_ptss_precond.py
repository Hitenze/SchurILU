"""Inverse, factor and parameter derivative semantics of the PTSS bridge."""

import sys

import numpy as np
import pytest

import schurilu as si
from schurilu.kernels import matrix, ptss


@pytest.fixture(scope="module")
def backend():
    return pytest.importorskip("ptss")


def test_require_ptss_and_valid_sizes(monkeypatch):
    monkeypatch.setitem(sys.modules, "ptss", None)
    x = np.arange(8.)[:, None]
    with pytest.raises(ImportError, match="ptss_cext"):
        ptss.preconditioner(x, rank=2, noise=.1)
    for rank, lfil in ((0, 2), (9, 0), (8, 1), (1, 8), (1, -1), (2, .5), (True, 2)):
        with pytest.raises((ValueError, TypeError), match="rank|lfil"):
            ptss.preconditioner(x, rank=rank, lfil=lfil, noise=.1)
    with pytest.raises(ValueError, match="noise"):
        ptss.preconditioner(x, rank=2, noise=0.)
    with pytest.raises(ValueError, match="amplitude"):
        ptss.preconditioner(x, rank=2, noise=.2, amplitude=0.)


@pytest.mark.parametrize("lfil", [0, 6])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_factors_blocks_and_traces(backend, dtype, lfil):
    rng = np.random.default_rng(94)
    x = rng.uniform(size=(47, 2)).astype(dtype)
    m = ptss.preconditioner(x, kind="matern32", length_scale=.23, amplitude=1.3,
                            noise=.19, rank=8, lfil=lfil)
    assert m.method == ("afn" if lfil else "nystrom")
    assert m.accepts_blocks and m.shape == (len(x), len(x)) and m.dtype == dtype
    assert m.derivative_names == ("length_scale", "amplitude", "noise")
    with pytest.raises(AttributeError):
        m.noise = .3
    b = rng.normal(size=(len(x), 6)).astype(dtype)
    eye = np.eye(len(x), dtype=dtype)
    f = m.factor(eye)
    p = f @ f.T
    tol = 3e-4 if dtype == np.float32 else 1.e-9
    np.testing.assert_allclose(m.solve(eye) @ p, eye, atol=tol)
    for z in (b[:, 0], b[:, :1], b[:, ::2], b[:, :0]):
        inverse_f = m.factor(z, inverse_transpose=True)
        assert inverse_f.dtype == dtype and inverse_f.shape == z.shape
        np.testing.assert_allclose(f.T @ inverse_f, z, atol=tol)
        np.testing.assert_allclose(m.solve(m.factor(z)), inverse_f, atol=tol)
        gradients = m.derivatives(z)
        assert len(gradients) == 3
        for d in gradients:
            assert d.shape == z.shape and d.dtype == dtype
    assert m.storage_stats()["rhs_copy_bytes"] > 0
    assert m.gradient_traces().dtype == np.float64
    expected = [np.trace(np.linalg.solve(p, d)) for d in m.derivatives(eye)]
    np.testing.assert_allclose(m.gradient_traces(), expected, atol=tol, rtol=tol)
    minimum = (len(x) + 2) * len(x) * x.itemsize
    calls = m.storage_stats()["native_apply_calls"]
    with pytest.raises(MemoryError):
        m.dense_logdet(max_bytes=minimum - 1)
    assert m.storage_stats()["native_apply_calls"] == calls
    for budget in (minimum, 2**18):
        np.testing.assert_allclose(m.dense_logdet(max_bytes=budget), np.linalg.slogdet(p)[1],
                                   atol=tol, rtol=tol)
    with pytest.raises(TypeError):
        m.factor(b, inverse_transpose=1)
    with pytest.raises(ValueError):
        m.solve(b.T)


@pytest.mark.parametrize("lfil", [0, 4])
def test_derivative_order_by_finite_difference(backend, lfil):
    rng = np.random.default_rng(272)
    x = rng.normal(size=(25, 2))
    p = ptss.preconditioner(x, kind="matern52", rank=7, noise=.31, amplitude=1.1,
                            length_scale=.63, lfil=lfil)
    eye = np.eye(len(x))
    eps = 1.e-5

    def dense(name, step):
        new = p.with_params(**{name: getattr(p, name) + step})
        factor = new.factor(eye)
        return factor @ factor.T

    for name, actual in zip(p.derivative_names, p.derivatives(eye)):
        central = (dense(name, eps) - dense(name, -eps)) / (2. * eps)
        np.testing.assert_allclose(actual, central, rtol=1e-5, atol=2e-8)


@pytest.mark.parametrize("lfil", [0, 7])
def test_block_preconditioning_pcg(backend, lfil):
    rng = np.random.default_rng(451)
    x = rng.uniform(size=(85, 2))
    kwargs = dict(kind="gaussian", length_scale=.14, noise=.09)
    m = ptss.preconditioner(x, rank=11, lfil=lfil, **kwargs)
    k = matrix(x, **kwargs)
    b = rng.normal(size=(len(x), 3))
    answer, info = si.pcg(k, b, M=m, method="pseudo", maxiter=200, tol=1.e-9)
    assert np.all(np.asarray(info) == 0)
    assert np.max(np.linalg.norm(k @ answer - b, axis=0) / np.linalg.norm(b, axis=0)) < 1.01e-9


def test_general_matern_single_point(backend):
    p = ptss.preconditioner([[2.]], rank=1, kind="matern", nu=2.1, noise=.25)
    rhs = np.arange(3.)[None, :]
    np.testing.assert_allclose(p.solve(rhs), rhs / 1.25)
    np.testing.assert_allclose(p.dense_logdet(max_bytes=24), np.log(1.25))


@pytest.mark.parametrize("rank", [4, 12])
@pytest.mark.parametrize("dtype, offset", [(np.float32, 1.e4), (np.float64, 1.e9)])
def test_translated_full_factor(backend, rank, dtype, offset):
    x = np.random.default_rng(324).normal(size=(12, 4)).astype(dtype) + dtype(offset)
    options = dict(length_scale=1.5, amplitude=1.3, noise=.2, kind="matern52")
    p = ptss.preconditioner(x, rank=rank, lfil=len(x) - rank, **options)
    eye = np.eye(len(x), dtype=dtype)
    f = p.factor(eye)
    np.testing.assert_array_equal(p.X, x)
    tol = 3.e-5 if dtype == np.float32 else 2.e-12
    np.testing.assert_allclose(f @ f.T, matrix(x, **options) @ eye, atol=tol)


@pytest.mark.parametrize("lfil", [0, 3])
@pytest.mark.parametrize("dtype, power", [(np.float32, 45), (np.float32, -45),
                                           (np.float64, 370), (np.float64, -370)])
def test_preconditioner_derivatives_in_extreme_units(backend, lfil, dtype, power):
    unit = 2. ** power
    x = np.arange(8, dtype=dtype)[:, None]
    opts = dict(noise=.2, amplitude=1.3, rank=3, lfil=lfil)
    ref = ptss.preconditioner(x, **opts)
    p = ptss.preconditioner(x * unit, length_scale=unit, **opts)
    eye = np.eye(len(x), dtype=dtype)
    tol = 3.e-5 if dtype == np.float32 else 1.e-11
    np.testing.assert_allclose(p.solve(eye), ref.solve(eye), atol=tol)
    for scale, actual, expected in zip([unit, 1., 1.], p.derivatives(eye), ref.derivatives(eye)):
        np.testing.assert_allclose(actual.astype(float) * scale, expected, atol=tol)
    np.testing.assert_allclose(p.gradient_traces() * [unit, 1., 1.], ref.gradient_traces(), atol=tol)


@pytest.mark.parametrize("kind, nu", [("gaussian", None), ("matern", 2.1)])
@pytest.mark.parametrize("dtype, offset", [(np.float32, 1.e4), (np.float64, 1.e9)])
def test_afn_neighbor_search_with_large_coordinate_offsets(backend, kind, nu, dtype, offset):
    delta = np.array([offset, -offset], dtype=dtype)
    x = np.random.default_rng(154).normal(size=(24, 2)).astype(dtype) + delta
    opts = dict(kind=kind, nu=nu, rank=4, lfil=3, length_scale=.4, noise=.2)
    p = ptss.preconditioner(x, **opts)
    centered = ptss.preconditioner(x - delta, **opts)
    eye = np.eye(len(x), dtype=dtype)
    np.testing.assert_allclose(p.solve(eye), centered.solve(eye), atol=1.e-6)


@pytest.mark.parametrize("dtype, offset", [(np.float32, 1.e4), (np.float64, 1.e9)])
def test_afn_offset_preserves_direct_distances_at_short_lengths(backend, dtype, offset):
    x = np.arange(6, dtype=dtype)[:, None] + dtype(offset)
    p = ptss.preconditioner(x, rank=1, lfil=2, noise=.2, length_scale=1.e-8)
    eye = np.eye(len(x), dtype=dtype)
    np.testing.assert_allclose(p.solve(eye), eye / 1.2, atol=1.e-6)
