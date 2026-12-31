"""Physical length and mixed derivatives can survive a squared-distance underflow."""

import numpy as np
import pytest

from schurilu import kernels


@pytest.mark.parametrize("engine", ["scipy", "torch"])
@pytest.mark.parametrize("kind,h", [("gaussian", 1.), ("matern32", 3.), ("matern52", 5./3.)])
@pytest.mark.parametrize("dtype,amplitude,ell,delta", [
    (np.float32, 1.e17, .001, 1.e-23),   # raw distance squared underflows
    (np.float32, 1.e17, 1., 1.e-24),     # normalized distance squared underflows
    (np.float64, 1.e150, 1.e-7, 1.e-162),
    (np.float64, 1.e150, 1., 1.e-168),
])
def test_physical_partial_survives_squared_distance_underflow(engine, kind, h, dtype,
                                                           amplitude, ell, delta):
    if engine == "torch":
        pytest.importorskip("torch")
    ell = float(dtype(ell))
    x = np.array([[0., 0.], [delta, delta]], dtype=dtype)
    # At these radii each profile agrees with its limit to working precision.
    # Combine the amplitude and one normalized component before squaring.
    v = amplitude * (float(x[1, 0]) / ell)
    slope = h * v**2 / ell
    cross = (-(v / ell)**2 if kind == "gaussian" else
             -(25./3.) * (v / ell)**2 if kind == "matern52" else
             -3.*np.sqrt(1.5) * (amplitude / ell) * (v / ell))
    tol = 3.e-6 if dtype == np.float32 else 2.e-13
    for length, axis in [(ell, None), ([ell, ell], 0)]:
        k = kernels.matrix(x, kind=kind, length_scale=length, amplitude=amplitude,
                           engine=engine, block_size=2)
        for name, axes, expected in [
                ("length_scale", axis, slope * (2 if axis is None else 1)),
                ("xy", (0, 1), cross)]:
            assert expected != 0. and np.isfinite(expected)
            ref = np.array([[0., expected], [expected, 0.]])
            op = k.derivative(name, axis=axes)
            _, joint = k.block_with_derivative([0, 1], [0, 1], name, axis=axes)
            for actual in (joint, op.local_blocks([[0, 1]])[0], op @ np.eye(2, dtype=dtype)):
                assert actual.dtype == dtype
                np.testing.assert_allclose(actual, ref, atol=0., rtol=tol)


def test_sensitive_tile_also_contains_ordinary_and_distant_pairs():
    x = np.array([[0., 0.], [1.e-169, 0.], [1., 2.], [-1.e308, 1.e308]])
    for kind in ("gaussian", "matern32", "matern52"):
        k = kernels.matrix(x, kind=kind)
        ref = kernels.matrix(x[[0, 2, 3]], kind=kind)
        for name, axis in [("length_scale", None), ("xy", (0, 1))]:
            rows = [0, 2, 3]
            actual = k.derivative(name, axis=axis).block([0, 1, 2, 3], [0, 1, 2, 3])
            assert np.isfinite(actual).all()
            expected = ref.derivative(name, axis=axis) @ np.eye(3)
            np.testing.assert_allclose(actual[np.ix_(rows, rows)], expected, atol=0., rtol=1.e-14)


def test_torch_limits_reference_work_to_affected_tiles(monkeypatch):
    pytest.importorskip("torch")
    from schurilu.kernels import _torch

    seen = []
    reference = _torch.signal

    def count(*args, **kw):
        seen.append(args[5])
        return reference(*args, **kw)

    monkeypatch.setattr(_torch, "signal", count)
    x = np.array([[1.e-168], [0.], [1.], [3.]])
    k = kernels.matrix(x, amplitude=1.e150, engine="torch", block_size=2)
    k.block_with_derivative([2, 3], [2, 3])
    assert not seen
    _, grad = k.block_with_derivative([0, 1], [1, 1])
    assert seen == ["length_scale"]
    np.testing.assert_allclose(grad[0], 1.e-36, rtol=1.e-13, atol=0.)
    k.derivative("length_scale").block([2, 3], [2, 3])
    assert seen == ["length_scale"]
