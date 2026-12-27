"""Global-index neighborhoods, parameter differentials and custom kernels."""
import numpy as np
import pytest

pytest.importorskip("mpi4py")
from schurilu import kernels
from schurilu.distributed import RowLayout


@pytest.mark.parametrize("options", [dict(kind="matern", nu=1.8), dict(kind="matern52"),
                                     dict(kind="gaussian"), dict(kind="matern32", engine="torch")])
def test_ard(options):
    if options.get("engine") == "torch":
        pytest.importorskip("torch")
    rng = np.random.default_rng(123)
    r = RowLayout.from_global_size(11)
    X = rng.normal(size=(r.n, 2))
    B = rng.normal(size=(r.n, 3))
    options = dict(options, length_scale=[.7, .3], amplitude=1.1, block_size=3, noise=.2)
    K = kernels.matrix(X[r.rows], layout=r, **options)
    A = kernels.matrix(X, **options)
    for name, axis in [("x", 1), ("y", 0), ("xy", (1, 0)), ("length_scale", 0),
                       ("length_scale", 1), ("noise", None)]:
        op = K.derivative(name, axis=axis)
        ref = A.derivative(name, axis=axis)
        np.testing.assert_allclose(op @ B[r.rows], (ref @ B)[r.rows], atol=2e-12)
        np.testing.assert_allclose(op.T @ B[r.rows], (ref.T @ B)[r.rows], atol=2e-12)
        np.testing.assert_allclose(op.diag(), ref.diag()[r.rows], atol=2e-12)
        ids = np.array([[0, -1, 0, 4], [2, 1, 10, r.rank%r.n]])[:(r.rank+2)%3]
        for noise in [True, False]:
            np.testing.assert_allclose(op.local_blocks(ids, include_noise=noise),
                                       ref.local_blocks(ids, include_noise=noise), atol=2e-12)
    assert K.with_params(kind="gaussian").nu is None


def test_unpickleable_custom_metadata():
    r = RowLayout.from_global_size(3)
    X = np.arange(6.).reshape(3, 2)
    fn = lambda x, y, **kwargs: x[:, :1] + 2*y[:, 1][None, :]
    kind = kernels.CustomKernel(fn, symmetric=False, derivatives={"beta": fn}, name="affine")
    K = kernels.matrix(X[r.rows], kind=kind, noise=.1, layout=r)
    A = fn(X, X)
    B = np.arange(3.)
    np.testing.assert_allclose(K @ B[r.rows], ((A + .1*np.eye(3)) @ B)[r.rows])
    np.testing.assert_allclose(K.derivative("beta").T @ B[r.rows], (A.T @ B)[r.rows])
    if r.size > 1:
        with pytest.raises(ValueError, match="same"):
            K.with_params(kind=kernels.CustomKernel(fn, symmetric=False, name=f"affine{r.rank}"))
        with pytest.raises(ValueError, match="same"):
            K.with_params(length_scale=[1., r.rank+1.])


@pytest.mark.parametrize("rtol", [None, .35])
def test_collective_gradient_trace(rtol):
    r = RowLayout.from_global_size(13)
    X = np.random.default_rng(432).normal(size=(r.n, 2))
    B = X + 1j*np.ones_like(X)
    args = dict(length_scale=[1., 1.3], noise=.15)
    K = kernels.matrix(X[r.rows], layout=r, **args)
    A = kernels.matrix(X, **args)
    opts = dict(landmarks=[0, 1, 3, 12, 11], rtol=rtol)
    P = kernels.nystrom(K, **opts)
    Q = kernels.nystrom(A, **opts)
    for name, axis in [("noise", None), ("length_scale", 1), ("amplitude", None)]:
        D, E = P.derivative(name, axis=axis), Q.derivative(name, axis=axis)
        np.testing.assert_allclose(D @ B[r.rows], (E @ B)[r.rows], atol=1e-11)
        np.testing.assert_allclose(D.logdet_derivative(), E.logdet_derivative(), atol=1e-11)


def test_empty_batch_and_bad_shape():
    r = RowLayout.from_global_size(2)
    K = kernels.matrix(r.random(1, 2), layout=r)
    for shape in [(0, 5), (2, 0)]:
        assert K.local_blocks(np.empty(shape, dtype=int)).shape == shape + (shape[1],)
    with pytest.raises(IndexError):
        K.local_blocks([[1, 0]] if r.rank else [[2, 0]])
