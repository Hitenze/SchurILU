import warnings

import numpy as np
import pytest

from schurilu import kernels, pcg


@pytest.mark.parametrize("engine", ["scipy", "torch"])
@pytest.mark.parametrize("kind", ["gaussian", "matern32", "matern52"])
def test_sibling_interactions_and_actions(engine, kind):
    if engine == "torch":
        pytest.importorskip("torch")
    x = np.random.default_rng(45).random((512, 1))
    K = kernels.matrix(x, kind=kind, length_scale=.076, noise=.2, engine=engine)
    H = kernels.hss(K, leaf_size=32, sample_size=128, compression_tol=1.e-8)
    assert H.storage == "hss" and H.is_symmetric
    stats = H.storage_stats()
    assert stats["total_near_blocks"] == stats["total_leaves"]
    assert stats["total_coupling_blocks"] == 2*(stats["total_leaves"]-1)
    assert stats["total_bytes"] < stats["dense_bytes"]*.4
    assert H.check_error(3, seed=32) < 5.e-7
    B = np.column_stack([x, np.exp(x)])
    for b in [B, B[:, 0], B[:, :1], B*(1.-2.j), B[:, :0]]:
        np.testing.assert_allclose(H @ b, K @ b, atol=3.e-6, rtol=3.e-7)
        np.testing.assert_allclose(H.T @ b, H @ b, atol=2.e-11)
    assert H.with_params(max_rank=1).storage_stats()["capped_nodes"] > 0


@pytest.mark.parametrize("kind", ["gaussian", "matern52"])
def test_compressed_derivatives(kind):
    rng = np.random.default_rng(768)
    X = rng.normal(size=(107, 3))
    H = kernels.hss(kernels.matrix(X, kind=kind, length_scale=1.1, noise=.03),
                    leaf_size=12, compression_tol=1.e-8, sample_size=110)
    for name, axis in [("length_scale", None), ("noise", None), ("x", 2), ("xy", (2, 0))]:
        D = H.derivative(name, axis=axis)
        assert D.check_error() < 1.e-6
        np.testing.assert_allclose(D.T @ X, D.source.T @ X, atol=1.e-6, rtol=2.e-6)
        np.testing.assert_allclose(D.block([0, -1, 0], [1, 2]),
                                   D.source.block([0, -1, 0], [1, 2]), atol=2e-7)


def test_constant_signal_and_identity():
    X = np.zeros((16, 2))
    H = kernels.hss(kernels.matrix(X, amplitude=0., noise=2.), leaf_size=2)
    np.testing.assert_allclose(H @ np.eye(16), 2.*np.eye(16))
    assert H.storage_stats()["max_rank"] == 0
    assert H.with_params(amplitude=1.).storage_stats()["max_rank"] == 1


def test_proxy_validation_recovers_missing_directions():
    # With just 96 training points per partner, an unvalidated saturated
    # basis missed off-grid directions and made the root Schur block indefinite.
    rng = np.random.default_rng(10)
    X = rng.random((1536, 3))
    K = kernels.matrix(X, length_scale=.19, noise=.1)
    H = kernels.hss(K, leaf_size=48, compression_tol=1.e-5, sample_size=96)
    stats = H.storage_stats()
    assert stats["resampled_nodes"] > 0 and stats["largest_proxy_set"] > 96
    assert H.check_error(probes=3) < 2.e-5
    B = rng.normal(size=(len(X), 2))
    sol = H.factorize().solve(B)
    assert np.linalg.norm(H @ sol - B)/np.linalg.norm(B) < 2.e-10
    assert np.linalg.norm(K @ sol - B)/np.linalg.norm(B) < 2.e-3


@pytest.mark.parametrize("n,d,scale", [(4000, 1, 1.e-3), (2000, 1, 2.e-3), (1500, 2, .03)])
@pytest.mark.parametrize("kind", ["gaussian", "matern32"])
def test_short_range_interactions_across_cluster_boundaries(n, d, scale, kind):
    # A few point spacings: only the points next to a cluster interact with it.
    rng = np.random.default_rng(0)
    K = kernels.matrix(rng.random((n, d)), kind=kind, length_scale=scale, noise=.01)
    H = kernels.hss(K, compression_tol=1.e-6)
    assert H.check_error(5) < 1.e-6
    b = rng.normal(size=n)
    assert np.linalg.norm(K @ H.solve(b) - b) < 1.e-4*np.linalg.norm(b)


def test_regular_grid_with_a_short_length_scale():
    K = kernels.matrix(np.linspace(0., 1., 4000)[:, None], length_scale=5.e-3, noise=.01)
    assert kernels.hss(K, compression_tol=1.e-6).check_error(5) < 1.e-6


@pytest.mark.parametrize("points", [lambda: np.random.default_rng(0).normal(size=(3000, 2)),
                                    lambda: np.random.default_rng(1).standard_t(3, size=(6000, 2))])
def test_sparse_points_around_a_dense_center(points):
    # The points next to a cluster can be a small part of its large partners.
    K = kernels.matrix(points(), length_scale=.02, noise=.01)
    assert kernels.hss(K).check_error() < 1.e-6


@pytest.mark.parametrize("build", [kernels.h2, kernels.hss])
def test_subclass_with_other_entries(build):
    class Doubled(kernels.KernelOperator):
        def _signal(self, rows, cols):
            return 2.*super()._signal(rows, cols)
    with pytest.raises(TypeError, match="subclass"):
        build(Doubled(np.random.default_rng(0).random((40, 2))))


def test_warning_when_conditioning_spoils_the_solution():
    X = np.linspace(0, 1, 700)[:, None]
    b = np.random.default_rng(3).normal(size=700)

    def relative(K, H):
        return np.linalg.norm(K @ H.solve(b) - b) / np.linalg.norm(b)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        K = kernels.matrix(X, length_scale=.3, noise=.5)
        assert relative(K, kernels.hss(K)) < 1.e-4
    # The operator is just as accurate, but the condition number is 1e6.
    K = kernels.matrix(X, length_scale=.3, noise=3.e-4)
    H = kernels.hss(K)
    assert H.check_error() < 1.e-6
    with pytest.warns(RuntimeWarning, match="relative residual") as record:
        error = relative(K, H)
    assert error > 1.e-4
    reported = float(str(record[0].message).split("about ")[1].split()[0])
    assert error/5 < reported < 5*error
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        H.solve(b)                  # reported once
        x, info = pcg(K, b, M=kernels.hss(K).factorize(), tol=1.e-10)
    assert info == 0 and np.linalg.norm(K @ x - b) < 1.e-8*np.linalg.norm(b)


@pytest.mark.parametrize("build", [kernels.h2, kernels.hss])
@pytest.mark.parametrize("scales", [[1., 1e-4], [1e-4, 1.], [1e-200, 1e-198]])
def test_clusters_follow_the_length_scales(build, scales):
    X = np.random.default_rng(1).random((1500, 2))
    if max(scales) < 1e-100:
        X *= scales[1]
    K = kernels.matrix(X, length_scale=scales)
    H = build(K)
    assert H.check_error() < 1e-6
    stats = H.storage_stats()
    assert stats["total_bytes"] < .4*stats["dense_bytes"]


def test_narrow_coordinates_do_not_stretch_the_clusters():
    X = np.random.default_rng(2).random((1500, 2))*[1., 1e-3]
    H = kernels.h2(kernels.matrix(X, length_scale=.05))
    assert H.check_error() < 1e-6
    stats = H.storage_stats()
    assert stats["total_bytes"] < .2*stats["dense_bytes"]


def test_tolerance_below_single_precision():
    X = np.random.default_rng(0).random((3000, 1))
    size = [kernels.hss(kernels.matrix(X.astype(t), length_scale=.3, noise=.01),
                        compression_tol=1e-7).storage_stats()["total_bytes"] for t in (np.float32, float)]
    assert size[0] < 1.5*size[1]


def test_check_of_the_first_solve_is_linear(monkeypatch):
    X = np.linspace(0, 1, 4000)[:, None]
    H = kernels.hss(kernels.matrix(X, length_scale=.3, noise=.5))
    entries = []
    evaluate = type(H._rep.eval).__call__

    def count(self, x, y):
        entries.append(len(x)*len(y))
        return evaluate(self, x, y)
    monkeypatch.setattr(type(H._rep.eval), "__call__", count)
    monkeypatch.setattr(type(H.source), "__matmul__", None)
    H.solve(np.ones(4000))
    assert sum(entries) <= 1024*4000


def test_poor_solution_in_single_precision_warns():
    X = np.random.default_rng(0).random((300, 1)).astype(np.float32)
    K = kernels.matrix(X, length_scale=.05, noise=1e-5)
    b = np.random.default_rng(1).normal(size=300)
    for t in (np.float32, float):
        with pytest.warns(RuntimeWarning, match="Use float64 points"):
            x = kernels.hss(K, compression_tol=1e-6).solve(b.astype(t))
        assert np.linalg.norm(K @ x - b) > 1e-3*np.linalg.norm(b)


def test_tolerance_below_the_precision_does_not_warn():
    X = np.random.default_rng(0).random((300, 1)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for K in (kernels.matrix(X[:1], noise=2.), kernels.matrix(X, length_scale=.05, noise=.1)):
            for t in (np.float32, float):
                b = np.ones(len(K.X), dtype=t)
                x = kernels.hss(K, compression_tol=1e-10).solve(b)
                assert np.linalg.norm(K @ x - b) < 1e-5*np.linalg.norm(b)


@pytest.mark.parametrize("n", [2, 2000])
def test_first_solve_compares_with_the_rounded_diagonal(n):
    # In single precision the diagonal 1 + noise is a fifth of the noise off.
    X = np.repeat(np.random.default_rng(0).random((n//2, 1)), 2, axis=0).astype(np.float32)
    K = kernels.matrix(X, noise=1.75e-7, length_scale=1e-4)
    b = np.where(np.random.default_rng(1).random(n) > .5, -1., 1.)
    b[:2] = -1., 1.
    with pytest.warns(RuntimeWarning, match="relative residual"):
        x = kernels.hss(K).solve(b)
    assert np.linalg.norm(K @ x - b) > .1*np.linalg.norm(b)


@pytest.mark.parametrize("n", [512, 1500])
def test_first_solve_takes_cached_entries(n, monkeypatch):
    K = kernels.matrix(np.linspace(0., 1., n)[:, None], kind="matern", nu=1.1, noise=.1)
    K = K.cached(max_bytes=8*n*n)
    H = kernels.hss(K)

    def evaluate(*args):
        raise AssertionError("computed again")
    monkeypatch.setattr("schurilu.kernels._hierarchy._basis.Evaluator.__call__", evaluate)
    x = H.solve(np.ones(n))
    np.testing.assert_allclose(K @ x, np.ones(n), rtol=1e-3)


def test_first_solve_takes_tensors():
    torch = pytest.importorskip("torch")
    H = kernels.hss(kernels.matrix(np.array([[0.], [1.]]), noise=1.))
    x = H.solve(torch.ones(2))
    np.testing.assert_allclose(H @ np.asarray(x), np.ones(2), atol=1e-6)
