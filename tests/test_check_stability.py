"""check_stability=False skips the trial solve after factoring and changes no factor."""
import importlib
import warnings

import numpy as np
import pytest
from scipy import sparse

import schurilu
from schurilu import backend as _backend
from schurilu.utils import fd3d

FACTORS = [
    (schurilu.ilu0, {}), (schurilu.iluk, dict(lfil=1)), (schurilu.ilut, dict(droptol=0.0)),
    (schurilu.iluc, dict(droptol=0.0)), (schurilu.ilutp, dict(droptol=0.0, permtol=0.0)),
]


def _growth(n=40, factor=1e10):
    return (sparse.eye(n) - factor * sparse.eye(n, k=-1)).tocsr()


def _run(func, A, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(A, **kw)
    return result, [str(w.message) for w in caught]


def _same(a, b):
    for x, y in ((a.L.data, b.L.data), (np.asarray(a.D), np.asarray(b.D)), (a.U.data, b.U.data)):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)


BACKENDS = ["python"] + (["cpp"] if _backend.compiled_available() else [])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("func, kw", FACTORS)
def test_switch_off_skips_warning_and_keeps_factors(func, kw, backend):
    on, messages = _run(func, _growth(), backend=backend, **kw)
    assert any("triangular solves overflow" in m for m in messages)
    off, messages = _run(func, _growth(), backend=backend, check_stability=False, **kw)
    assert not any("triangular solves overflow" in m for m in messages)
    _same(on, off)


@pytest.fixture
def trial_solves(monkeypatch):
    calls = []
    for name in ("ilu0", "iluk", "ilut", "iluc", "ilutp"):
        module = importlib.import_module(f"schurilu.preconditioners.{name}")
        real = module._warn_unstable_solve
        monkeypatch.setattr(module, "_warn_unstable_solve",
                            lambda result, name, real=real: (calls.append(name), real(result, name)))
    return calls


@pytest.mark.parametrize("build", [
    lambda A, **kw: schurilu.GeMSLR(A, nlev=2, rank_k=2, **kw),
    lambda A, **kw: schurilu.GeMSLR(A, nlev=2, rank_k=2, ilu_type="iluk", **kw),
    lambda A, **kw: schurilu.arms(A, nlev=2, variant="armsc", last="ilut", **kw),
], ids=["gemslr-ilut", "gemslr-iluk", "armsc"])
def test_multilevel_methods_pass_the_switch_on(build, trial_solves):
    A = fd3d(12, 12, 4)
    on = build(A)
    assert trial_solves
    trial_solves.clear()
    off = build(A, check_stability=False)
    assert trial_solves == []
    b = np.ones(A.shape[0])
    np.testing.assert_array_equal(on.solve(b), off.solve(b))


@pytest.mark.parametrize("dtype, scales", [(np.float32, (1e-30, 1e-20, 1, 1e20)),
                                           (np.float64, (1e-300, 1e-160, 1, 1e160, 1e290)),
                                           (np.complex128, (1e-160j, 1e290))])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("func, kw", FACTORS)
def test_warning_does_not_depend_on_the_scale_of_the_matrix(func, kw, backend, dtype, scales):
    for scale in scales:
        for A in (np.eye(1), fd3d(6, 6), sparse.diags(np.logspace(-8, 8, 36)) @ fd3d(6, 6)):
            _, messages = _run(func, sparse.csr_matrix(A * scale).astype(dtype), backend=backend,
                               **kw)
            assert not messages
        _, messages = _run(func, (_growth() * scale).astype(dtype), backend=backend, **kw)
        assert any("triangular solves overflow" in m for m in messages)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype, large, small, step, n", [
    (np.float32, 120, -32, 16, 8),  # the probe and its limit must scale together
    (np.float32, 120, -120, 16, 8),  # a common shift would erase the small block
    (np.float64, 1000, -900, 32, 18),
])
def test_growth_next_to_a_large_pivot(backend, dtype, large, small, step, n):
    # The final component of a solve with ones overflows for both scales.
    for shift in (0, max(-64, np.finfo(dtype).minexp - small)):
        A = sparse.block_diag(([2.**(large + shift)],
                               _growth(n, 2.**step) * 2.**(small + shift))).astype(dtype)
        result, messages = _run(schurilu.ilu0, A, backend=backend)
        assert any("triangular solves overflow" in m for m in messages)
        with np.errstate(over="ignore", invalid="ignore"):
            assert np.isinf(result.solve(np.ones(n + 1, dtype=dtype))[-1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed_scales_without_growth(backend):
    # The first block needs room for a sum, the last pivot must remain visible.
    A = sparse.block_diag((_growth(2, 1.) * 2.**127, [2.**-126])).astype(np.float32)
    _, messages = _run(schurilu.ilu0, A, backend=backend)
    assert not messages


@pytest.mark.parametrize("backend", BACKENDS)
def test_partial_factors_are_checked_on_the_leading_block(backend):
    for scale in (1e-300, 1, 1e290):
        _, messages = _run(schurilu.ilu0, fd3d(6, 6) * scale, nB=20, backend=backend)
        assert not messages
        _, messages = _run(schurilu.ilu0, _growth(80) * scale, nB=40, backend=backend)
        assert any("triangular solves overflow" in m for m in messages)
