"""Collective derivative selection and reuse of remote coordinates."""

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from schurilu import kernels
from schurilu.distributed import RowLayout
from schurilu.kernels import _distributed


@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("engine", ["scipy", "torch"])
def test_joint_block_fetches_once_per_point_set(monkeypatch, cross, cached, engine):
    if engine == "torch":
        pytest.importorskip("torch")
    rows = RowLayout.from_global_size(3)
    cols = RowLayout.from_global_size(7) if cross else rows
    X = np.array([[0., 1.], [0., 1.], [1., 2.]])
    Y = np.arange(14.).reshape(7, 2) if cross else None
    layout = (rows, cols) if cross else rows
    options = dict(kind="matern52", length_scale=.9, noise=0. if cross else .2, block_size=2)
    K = kernels.matrix(X[rows.rows], Y[cols.rows] if Y is not None else None, layout=layout,
                       engine=engine, **options)
    reference = kernels.matrix(X, Y, **options)
    if cached:
        K = K.cached(max_bytes=rows.nloc*cols.n*K.dtype.itemsize)
    assert "block_with_derivative" in K.capabilities
    i = [0, -1, 1, 0] if rows.rank % 2 == 0 else []
    j = [-1, 0, 1, 1, rows.rank % cols.n]
    fetch = _distributed._fetch
    requests = []

    def measured(layout, points, idx):
        requests.append(idx.copy())
        return fetch(layout, points, idx)

    for name, axis, noise in [("length_scale", None, True), ("xy", (1, 0), False),
                              ("noise", None, True), ("noise", None, False)]:
        D = K.derivative(name, axis=axis)
        assert "block_with_derivative" not in D.capabilities
        requests.clear()
        with monkeypatch.context() as m:
            m.setattr(_distributed, "_fetch", measured)
            v, d = K.block_with_derivative(i, j, name, axis=axis, include_noise=noise)
        assert len(requests) == (2 if cross else 1)
        assert all(len(ids) == len(np.unique(ids)) for ids in requests)
        np.testing.assert_allclose(v, K.block(i, j, include_noise=noise), atol=1.e-13)
        np.testing.assert_allclose(d, D.block(i, j, include_noise=noise), atol=1.e-13)
        np.testing.assert_allclose(v, reference.block(i, j, include_noise=noise), atol=1.e-13)
        exact = reference.derivative(name, axis=axis).block(i, j, include_noise=noise)
        np.testing.assert_allclose(d, exact, atol=1.e-13)


def test_joint_block_checks_options_before_exchanging_points():
    rows = RowLayout.from_global_size(3)
    K = kernels.matrix(rows.random(9, 2), layout=rows, length_scale=[.2, .5])
    with pytest.raises(IndexError, match="rank 0"):
        K.block_with_derivative(3 if not rows.rank else 1, 0, axis=1)
    with pytest.raises(ValueError, match="rank 0"):
        K.block_with_derivative(0, 1, axis=2 if not rows.rank else 1)
    flag = np.array([False, True]) if not rows.rank else True
    with pytest.raises(ValueError, match="rank 0"):
        K.block_with_derivative(0, 1, axis=0, include_noise=flag)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            K.block_with_derivative(0, 1, "noise" if rows.rank else "amplitude")
        with pytest.raises(ValueError, match="same"):
            K.block_with_derivative(0, 1, axis=rows.rank % 2)
        with pytest.raises(ValueError, match="same"):
            K.block_with_derivative(0, 1, axis=1, include_noise=rows.rank == 0)
    # Equivalent axis representations normalize to the same pair.
    K.block_with_derivative(0, 1, "xy", axis=[0, 1] if rows.rank else (0, 1))


@pytest.mark.parametrize("engine", ["scipy", "torch"])
def test_tiny_separation_across_ranks(engine):
    if engine == "torch":
        pytest.importorskip("torch")
    rows = RowLayout.from_global_size(2)
    x = np.array([[0.], [1.e-168]])
    k = kernels.matrix(x[rows.rows], layout=rows, engine=engine, amplitude=1.e150)
    # The two nonempty owners can see a zero or a tiny coordinate locally.
    # Both need the same derivative for the off-rank covariance entry.
    i = rows.rank % 2
    _, pair = k.block_with_derivative([i, i], [1-i, i])
    action = k.derivative("length_scale") @ np.ones(rows.nloc)
    np.testing.assert_allclose(pair, [[1.e-36, 0.]] * 2, rtol=1.e-13, atol=0.)
    np.testing.assert_allclose(action, np.full(rows.nloc, 1.e-36), rtol=1.e-13, atol=0.)


def test_joint_custom_failure_is_collective():
    rows = RowLayout.from_global_size(2)

    def value(x, y, **kwargs):
        return x @ y.T

    def partial(x, y, **kwargs):
        if rows.rank == 0:
            raise ValueError("invalid partial")
        return x @ y.T

    kind = kernels.CustomKernel(value, symmetric=True, derivatives={"beta": partial})
    K = kernels.matrix(rows.random(8, 1), layout=rows, kind=kind)
    with pytest.raises(ValueError, match="rank 0.*invalid partial"):
        K.block_with_derivative([0], [-1, 0], "beta")
    v, d = K.block_with_derivative([0], [0], "noise")
    np.testing.assert_array_equal(d, [[1.]])
    np.testing.assert_array_equal(v, K.block(0, 0))
