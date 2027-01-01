import numpy as np
import pytest
import scipy
from numpy.testing import assert_allclose
from scipy.linalg import solve
from scipy.sparse.linalg import cg

import schurilu as si
from schurilu import kernels


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
def test_woodbury_factor_and_determinant(dtype, kind):
    rng = np.random.default_rng(51)
    X = rng.random((41, 2)).astype(dtype)
    K = kernels.matrix(X, noise=.12, amplitude=1.3, kind=kind,
                       length_scale=.25, block_size=6)
    P = kernels.nystrom(K, rank=7, seed=4, jitter=1e-4)
    assert P.rank == P.effective_rank == 7
    assert P.shape == (41, 41) and P.dtype == dtype
    assert P.factor_bytes < K.shape[0] ** 2 * 8
    s = P.landmarks
    S = K.block(slice(None), slice(None), include_noise=False).astype(float)
    C = S[:, s]
    M = C @ solve(C[s] + 1e-4 * np.eye(len(s)), C.T, assume_a="pos") + .12 * np.eye(41)
    tol = 2e-4 if dtype == np.float32 else 1e-10
    np.testing.assert_allclose(P.logdet(), np.linalg.slogdet(M)[1], atol=tol)
    for B in [rng.normal(size=41).astype(dtype), rng.normal(size=(41, 1)),
              rng.normal(size=(41, 3)) * (1 + 1j), np.empty((41, 0))]:
        expected = solve(M, B, assume_a="pos") if B.size else B
        for got, ref in [(P @ B, M @ B), (P.solve(B), expected),
                         (P.factor(P.factor(B)), M @ B),
                         (P.factor(P.factor(B), inverse_transpose=True), B)]:
            assert got.shape == B.shape
            np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


def test_pcg_and_repeated_coordinates():
    X = np.linspace(0., 1., 40)[:, None]
    X[-1] = X[0]
    K = kernels.matrix(X, noise=.04, length_scale=.19)
    P = kernels.nystrom(K, landmarks=[0, 39, 5, 18, 29])
    assert P.effective_rank == 4
    with pytest.raises(ValueError):
        P.landmarks[0] = 1
    B = np.random.default_rng(99).normal(size=(40, 4))
    for method in ("pseudo", "block"):
        U, info = si.pcg(K, B, M=P, tol=1e-9, method=method)
        assert np.all(info == 0)
        np.testing.assert_allclose(K @ U, B, atol=1e-8)
    pure_noise = kernels.nystrom(K.with_params(amplitude=0.), rank=5)
    assert pure_noise.effective_rank == 0
    np.testing.assert_allclose(pure_noise.solve(B), B / K.noise)


def test_invalid_construction_and_action():
    x = np.arange(6.)[:, None]
    K = kernels.matrix(x, noise=.2)
    for opts in [dict(rank=0), dict(rank=7), {}, dict(rank=1, jitter=-1.),
                 dict(landmarks=[0, 0]), dict(landmarks=[6]), dict(landmarks=[1.]),
                 dict(rank=2, landmarks=[2]), dict(rank=1, rtol=1.)]:
        with pytest.raises(ValueError):
            kernels.nystrom(K, **opts)
    for op in (K.derivative("amplitude"), K.with_params(noise=0), kernels.matrix(x, x)):
        with pytest.raises(ValueError):
            kernels.nystrom(op, rank=2)
    P = kernels.nystrom(K, rank=3)
    for rhs in [np.ones(5), np.zeros((6, 1, 2)), np.full(6, np.inf)]:
        with pytest.raises(ValueError):
            P.solve(rhs)


@pytest.mark.parametrize("noise", [1.e-8, 1.e5])
def test_promote_rhs_before_diagonal_product(noise):
    K = kernels.matrix(np.arange(4.)[:, None], noise=noise, amplitude=0.)
    P = kernels.nystrom(K, rank=2)
    B = np.ones((4, 2), dtype=np.float16)
    result = P @ B
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, np.full(B.shape, noise))


def test_full_basis_tiny_noise_and_permuted_landmarks():
    # Well-conditioned signal, even when the observation variance is tiny.
    n = 9
    X = np.arange(n, dtype=float)[:, None]
    K = kernels.matrix(X, length_scale=.3, amplitude=1.2, noise=1.e-20)
    P = kernels.nystrom(K, landmarks=np.arange(n)[::-1])
    H = K @ np.eye(n)
    B = np.column_stack((np.ones(n), X[:, 0] + 2.j))
    np.testing.assert_allclose(P @ B, H @ B, atol=1.e-12)
    np.testing.assert_allclose(P.solve(B), np.linalg.solve(H, B), atol=1.e-12)
    np.testing.assert_allclose(P.factor(P.factor(B), inverse_transpose=True), B, atol=1.e-12)
    D = P.derivative("length_scale")
    dH = K.derivative("length_scale") @ np.eye(n)
    np.testing.assert_allclose(D @ B, dH @ B, atol=1.e-12)
    np.testing.assert_allclose(D.logdet_derivative(), np.trace(np.linalg.solve(H, dH)),
                               atol=1.e-12)

    # Jitter alone can give a full landmark rank with a singular signal.
    Q = kernels.nystrom(kernels.matrix(np.zeros_like(X), noise=.1), rank=n, jitter=.2)
    assert Q.effective_rank == n
    np.testing.assert_allclose(Q.solve(Q @ B), B, atol=1.e-11)


@pytest.mark.parametrize("noise", [1.e-4, 1.e-8, 1.e-12])
def test_small_noise(noise):
    X = np.linspace(0., 1., 300)[:, None]
    P = kernels.nystrom(kernels.matrix(X, length_scale=.3, noise=noise), rank=40)
    rng = np.random.default_rng(3)
    x = np.column_stack((np.sin(3*X[:, 0]), rng.normal(size=300)))
    b = P @ x
    z = P.solve(b)
    np.testing.assert_array_less(np.linalg.norm(P @ z - b, axis=0),
                                 1.e-13*np.linalg.norm(b, axis=0))
    condition = 300./noise
    assert np.linalg.norm(z - x) < 1.e-14*condition*np.linalg.norm(x)
    np.testing.assert_allclose(P.factor(P.factor(x)), b, atol=1.e-12*np.abs(b).max())
    y = P.factor(P.factor(x), inverse_transpose=True)
    assert np.linalg.norm(y - x) < 1.e-14*np.sqrt(condition)*np.linalg.norm(x)


@pytest.mark.parametrize("nu", [.8, 2.2, 3.3])
def test_landmarks_closer_than_the_kernel_error(nu):
    # Rounding in the Bessel function gives W eigenvalues of about -5e-15.
    I = np.eye(3)
    for x in np.linspace(0., 1., 40):
        X = .5 + x*np.array([[0.], [1e-9], [2e-9]])
        K = si.kernels.matrix(X, kind="matern", nu=nu, noise=.1)
        P = si.kernels.nystrom(K, rank=3)
        assert_allclose(P @ I, K @ I, atol=1e-13)
        assert_allclose(P.solve(K @ I), I, atol=1e-11)


def test_many_landmarks_in_single_precision():
    rng = np.random.default_rng(0)
    X, b = rng.random((800, 2)).astype(np.float32), rng.normal(size=800)
    K, single = [kernels.matrix(X.astype(t), kind="matern32", noise=1e-3)
                 for t in (np.float64, np.float32)]

    def steps(P):
        norms = []
        _, info = si.pcg(K, b, M=P, tol=1e-6, callback=norms.append)
        assert info == 0
        return len(norms)
    few, many = [steps(kernels.nystrom(single, rank)) for rank in (50, 500)]
    assert 2*many < few
    assert many <= steps(kernels.nystrom(K, 500)) + 3


def test_indefinite_landmarks():
    kind = kernels.CustomKernel(lambda x, y, length_scale: 1. - (x - y.T)**2, symmetric=True)
    K = kernels.matrix(np.arange(4.)[:, None], kind=kind, noise=.1)
    with pytest.raises(ValueError, match="indefinite"):
        kernels.nystrom(K, landmarks=[0, 1, 2])


@pytest.mark.parametrize("build", [lambda K: kernels.nystrom(K, 8), lambda K: kernels.fsai(K, 5),
                                   lambda K: kernels.AFN(K, 8, neighbors=5)])
def test_solver_interface(build):
    rng = np.random.default_rng(7)
    X, b = rng.random((60, 2)), rng.normal(size=60)
    K = kernels.matrix(X, length_scale=.3, noise=.05)
    P = build(K)
    assert_allclose(P(b), P.solve(b), rtol=0)
    M = P.to_linear_operator()
    assert_allclose(M @ X, P.solve(X), rtol=0)
    assert_allclose(M.T @ b, P.solve(b), rtol=0)
    x, info = cg(K, b, M=M, maxiter=60)
    assert info == 0 and np.linalg.norm(K @ x - b) < 1e-4*np.linalg.norm(b)
    assert "n=60" in repr(P)
    wide = b.astype(np.longdouble)
    for got, ref in [(P @ wide, P @ b), (P.factor(wide), P.factor(b)), (P.solve(wide), P.solve(b))]:
        assert got.dtype == np.longdouble
        assert_allclose(got, ref, rtol=1e-12)
    assert P.derivative("length_scale").accepts_blocks


@pytest.mark.parametrize("kind", ["gaussian", "matern52"])
def test_all_landmarks_or_neighbors_take_one_step(kind):
    rng = np.random.default_rng(0)
    X, b = rng.random((60, 2)), rng.normal(size=60)
    X[1] = X[0] + 1e-7
    for length in (.1, 1.):
        K = kernels.matrix(X, kind=kind, length_scale=length, noise=1e-3)
        for P in (kernels.nystrom(K, 60), kernels.afn(K, 60), kernels.afn(K, 5, neighbors=60),
                  kernels.fsai(K, 60)):
            norms = []
            _, info = si.pcg(K, b, M=P, tol=1e-8, callback=norms.append)
            assert info == 0 and len(norms) == 1


def test_spectrum_beyond_double_precision():
    k = kernels.matrix(np.zeros((2, 1)), amplitude=1e154, noise=1e307)
    with pytest.raises(FloatingPointError, match="rescale"):
        kernels.nystrom(k, 1)


@pytest.mark.skipif(np.lib.NumpyVersion(scipy.__version__) < "1.18.0",
                    reason="SciPy has no batches")
def test_batches_of_scipy():
    k = kernels.matrix(np.random.default_rng(0).random((6, 2)), noise=.1)
    p = kernels.nystrom(k, 3)
    op, inverse = p.to_linear_operator(), p.solve(np.eye(6))
    rng = np.random.default_rng(1)
    for shape in ((6,), (6, 6), (2, 6), (2, 3, 6)):
        b = rng.random(shape)
        assert_allclose(op.matvec(b), b @ inverse.T, atol=1e-12)
    for shape in ((6, 2), (2, 6, 3)):
        b = rng.random(shape)
        assert_allclose(op.matmat(b), inverse @ b, atol=1e-12)
