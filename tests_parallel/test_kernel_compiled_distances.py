"""Exercise static graph choices without requiring a platform compiler in pytest."""
import numpy as np
import pytest
import torch

from schurilu import kernels
from schurilu.kernels import _torch


@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("direct", [True, False])
def test_compiled_distances_preserve_ties_and_original_partials(monkeypatch, kind, dtype, direct):
    rng = np.random.default_rng(130)
    x = rng.normal(size=(18, 16)).astype(dtype)
    x[9] = x[0]
    x[17] = x[1]
    x[12] = x[5]
    x[12, 0] = np.nextafter(x[5, 0], dtype(np.inf))
    idx = np.array([0, 9, 17, 0, 12, 5, 6, 11])
    tol = 8.e-6 if dtype == np.float32 else 1.e-13
    _torch._evaluator.cache_clear()

    def compile_stub(fn, **options):
        def evaluate(*args):
            with monkeypatch.context() as m:
                m.setattr(torch.compiler, "is_compiling", lambda: True)
                return fn(*args)
        return evaluate

    monkeypatch.setattr(torch, "compile", compile_stub)
    try:
        for scale in (3., np.linspace(2., 4., 16, dtype=dtype)):
            for y in (None, x[::-1].copy()):
                a = kernels.matrix(x, y, kind=kind, amplitude=1.5, length_scale=scale,
                                   noise=.25 if y is None else 0., block_size=8,
                                   engine="torch", compile=True, direct=direct)
                j = idx if y is None else len(x)-1-idx
                assert a.direct == direct
                signal = a.block(idx, j, include_noise=False)
                np.testing.assert_allclose(signal.diagonal(), 2.25, rtol=tol)
                np.testing.assert_allclose(signal[0, 1], 2.25, rtol=tol)
                g = a.derivative("length_scale", axis=0 if np.ndim(scale) else None)
                # Partial evaluation must still use uncentered point differences.
                assert g.direct
                for op in (a, a.derivative("amplitude"), g, a.derivative("x", axis=0)):
                    b = op.with_params(engine="scipy")
                    np.testing.assert_allclose(op.block(idx, j), b.block(idx, j),
                                               rtol=tol, atol=tol)
                rhs = rng.normal(size=(18, 3)).astype(dtype)
                np.testing.assert_allclose(a @ rhs, a.with_params(engine="scipy") @ rhs,
                                           rtol=tol, atol=tol)
    finally:
        _torch._evaluator.cache_clear()


def test_direct_unroll_has_dimension_and_batch_bounds(monkeypatch):
    calls = []
    cdist = torch.cdist

    def watch(*args, **kw):
        calls.append(tuple(args[0].shape))
        return cdist(*args, **kw)

    monkeypatch.setattr(torch, "cdist", watch)
    x = torch.arange(17*8, dtype=torch.float64).view(17, 8)/7.
    length = x.new_tensor(2.)
    for compiling in (False, True):
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
        for a in (x[:16], x, x[None, :16]):
            d2 = _torch._distance2(a, a, length, True, 0)
            ref = (a[..., :, :, None] - a[..., :, None, :]).square().sum(-3) / 4.
            torch.testing.assert_close(d2, ref)
    assert calls == [(8, 16), (8, 17), (1, 8, 16), (8, 17), (1, 8, 16)]
