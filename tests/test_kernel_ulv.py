"""ULV identities, explicit shifts, stability and refinement against the source."""
import numpy as np
import pytest
import schurilu as si
from schurilu import kernels


@pytest.mark.parametrize("n,d", [(1,1), (13,2), (90,1), (53,3)])
@pytest.mark.parametrize("shift", [0., .25])
def test_ulv_vs_compressed_system(n, d, shift):
    rng = np.random.default_rng(33)
    X = rng.normal(size=(n, d))
    X[-1] = X[0]
    K = kernels.matrix(X, kind="matern52", noise=.1, length_scale=.9)
    H = kernels.hss(K, leaf_size=8)
    P = H.factorize(shift=shift)
    stats = P.storage_stats()
    assert stats["total_eliminated"] == n and stats["local_bytes"] == P.factor_bytes
    assert stats["max_front"] >= stats["root_front"] and stats["max_front"] <= n
    G = H @ np.eye(n) + shift*np.eye(n)
    F = P.factor(np.eye(n))
    np.testing.assert_allclose(F @ F.T, G, atol=4.e-12)
    np.testing.assert_allclose(P.logdet(), np.linalg.slogdet(G)[1], atol=1.e-10)
    B = rng.normal(size=(n, 4))
    for b in [B, B[:, 0], B[:, :1], B[:, :0], B + 1j*B[::-1]]:
        x = P.solve(b)
        assert x.shape == b.shape
        np.testing.assert_allclose(P @ x, b, atol=1.e-11)
        np.testing.assert_allclose(x, np.linalg.solve(G, b), atol=2.e-10)
        np.testing.assert_allclose(P.factor(b), F @ b, atol=1.e-11)
        np.testing.assert_allclose(F.T @ P.factor(b, inverse_transpose=True), b, atol=1.e-11)
    if not shift:
        np.testing.assert_allclose(H.solve(B), P.solve(B))
        saved = H._ulv
        np.testing.assert_allclose(H.solve(B[:, 0]), P.solve(B[:, 0]))
        assert saved is H._ulv


def test_zero_rank_positive_shift_and_budgets():
    H = kernels.hss(kernels.matrix(np.ones((19, 1)), amplitude=0.), leaf_size=4)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        H.factorize()
    P = H.factorize(shift=.5)
    B = np.arange(19.)
    np.testing.assert_allclose(P.solve(B), 2.*B)
    np.testing.assert_allclose(P.logdet(), len(B)*np.log(.5))
    with pytest.raises(ValueError):
        H.factorize(shift=-1.)
    with pytest.raises(MemoryError, match="max_bytes"):
        H.factorize(shift=.5, max_bytes=P.factor_bytes-1)
    with pytest.raises(MemoryError, match="max_front_bytes"):
        H.factorize(shift=.5, max_front_bytes=1)
    assert not hasattr(H.derivative("x", axis=0), "factorize")


def test_original_residual_and_preconditioned_correction():
    n = 513
    X = np.random.default_rng(3).random((n, 1))
    K = kernels.matrix(X, length_scale=.07, kind="gaussian", noise=.1)
    b = np.cos(37*X[:, 0])
    H = kernels.hss(K, leaf_size=32, compression_tol=1.e-5)
    P = H.factorize()
    stats = P.storage_stats()
    assert stats["root_front"] < n//4 and stats["max_front"] < n//2
    x = P.solve(b)
    projected = np.linalg.norm(b - H @ x)
    original = np.linalg.norm(b - K @ x)
    assert projected < 1.e-10 and original > 10*projected
    refined, info = si.pcg(K, b, x0=x, M=P, tol=1.e-10, maxiter=20)
    assert info == 0
    assert np.linalg.norm(b-K @ refined) <= 1.1e-10*np.linalg.norm(b)


def test_fp32_factors_keep_precision():
    rng = np.random.default_rng(43)
    a = rng.normal(size=(51, 2)).astype(np.float32)
    H = kernels.hss(kernels.matrix(a, noise=.5), leaf_size=8)
    U = H.factorize()
    assert U.solve(a).dtype == np.float32
    np.testing.assert_allclose(U @ U.solve(a), a, atol=5.e-6)


@pytest.mark.parametrize("amplitude,noise", [(1.e154, 0.), (0., 1.e308)])
def test_large_finite_covariance_survives_symmetrization(amplitude, noise):
    X = np.array([[0.], [100.]])
    with np.errstate(over="raise"):
        H = kernels.hss(kernels.matrix(X, amplitude=amplitude, noise=noise))
        P = H.factorize()
        np.testing.assert_allclose(H @ np.eye(2), 1.e308*np.eye(2))
        np.testing.assert_allclose(P.logdet(), 2*np.log(1.e308))
        np.testing.assert_allclose(P.solve(np.full(2, 1.e308)), 1.)


@pytest.mark.parametrize("n,pair,leaf", [(3, 1, 3), (3, 0, 2), (5, 1, 2), (10, 0, 5)])
def test_duplicate_points_can_leave_positive_roundoff_pivots(n, pair, leaf):
    # Exercise a single leaf, a pair across siblings, and a rotated leaf tail.
    X = .2*np.arange(n)[:, None]
    X[pair] = X[pair+1]
    H = kernels.hss(kernels.matrix(X, length_scale=.27), leaf_size=leaf)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        H.factorize()
    P = H.factorize(shift=.01)
    b = np.eye(n)[:, pair]
    np.testing.assert_allclose(P @ P.solve(b), b, atol=1.e-12)


def test_ulv_resolves_independent_coordinates_with_different_scales():
    def diagonal(X, Y, *, length_scale):
        return X[:, :1] * (X[:, :1] == Y[:, 0])

    X = np.array([[1.e-80], [1.], [1.e80]])
    kind = kernels.CustomKernel(diagonal, symmetric=True)
    H = kernels.hss(kernels.matrix(X, kind=kind))
    np.testing.assert_allclose(H.solve(X), 1.)


@pytest.mark.parametrize("shift,rhs", [(1.e-48, 1.e-20), (1.e39, 1.)])
def test_shifted_product_casts_after_scaling(shift, rhs):
    X = np.zeros((3, 1), dtype=np.float32)
    H = kernels.hss(kernels.matrix(X, amplitude=0.), leaf_size=2)
    P = H.factorize(shift=shift)
    b = np.full_like(X, rhs)
    for B in (b, b*(1.+1.j)):
        recovered = P @ P.solve(B)
        assert recovered.dtype == B.dtype
        np.testing.assert_allclose(recovered, B, rtol=2.e-6, atol=0.)


def _hss_of(A, leaf_size):
    def entries(X, Y, *, length_scale):
        return A[X[:, 0].astype(int)[:, None], Y[:, 0].astype(int)]
    kind = kernels.CustomKernel(entries, symmetric=True)
    return kernels.hss(kernels.matrix(np.arange(len(A))[:, None], kind=kind), leaf_size=leaf_size)


def test_singular_systems_without_small_pivots():
    L = np.eye(4, 3) + 128.*np.eye(4, 3, k=-1)
    # The cancellation is in the child here, and its parent only sees small entries.
    A = np.array([[2., 0., .25], [0., 2., 2.], [.25, 2., 2.03125]])
    for H in (_hss_of(L @ L.T/8192., 4), _hss_of(A, 2), _hss_of(A, 3)):
        with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
            H.factorize()


def test_shift_that_cancels_the_diagonal():
    kind = kernels.CustomKernel(
        lambda X, Y, *, length_scale: X @ Y.T/length_scale, symmetric=True,
        derivatives={"length_scale": lambda X, Y, *, length_scale: -(X @ Y.T)/length_scale**2})
    D = kernels.matrix([[1.]], kind=kind).derivative("length_scale")
    P = kernels.hss(D).factorize(shift=1. + np.finfo(float).eps)
    np.testing.assert_allclose(P @ P.solve(np.array([1.5])), [1.5])
