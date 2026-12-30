import gc
import weakref

import numpy as np
import pytest
pytest.importorskip("mpi4py")

from schurilu import distributed as dist, kernels


@pytest.mark.parametrize("n,d", [(2, 2), (257, 1), (129, 3)])
def test_distributed_sibling_actions(n, d):
    r = dist.RowLayout.from_global_size(n)
    rng = np.random.default_rng(88)
    X = rng.normal(size=(n, d))
    X[-1] = X[0]
    B = rng.normal(size=(n, 3))
    opts = dict(leaf_size=15, compression_tol=1.e-8, sample_size=150)
    A = kernels.hss(kernels.matrix(X, noise=.11), **opts)
    H = kernels.hss(kernels.matrix(X[r.rows], layout=r, noise=.11), **opts)
    assert H.storage_stats()["total_coupling_blocks"] == A.storage_stats()["total_coupling_blocks"]
    for U, V in [(H, A), (H.derivative("x", axis=0), A.derivative("x", axis=0))]:
        np.testing.assert_allclose(U @ B[r.rows], (V @ B)[r.rows], atol=3e-10)
        np.testing.assert_allclose(U.T @ B[r.rows], (V.T @ B)[r.rows], atol=3e-10)
        assert U.check_error() < 1.e-6
    if r.size > 1 and n > 100:
        assert H.storage_stats()["local_bytes"] < A.storage_stats()["total_bytes"]


def test_adaptive_sampling_with_different_local_retry_counts():
    r = dist.RowLayout.from_global_size(181)
    rng = np.random.default_rng(870)
    X = rng.random((181, 3))
    B = rng.normal(size=(181, 2))
    opts = dict(leaf_size=12, compression_tol=1.e-6, sample_size=5)
    S = kernels.hss(kernels.matrix(X, noise=.2), **opts)
    D = kernels.hss(kernels.matrix(X[r.rows], layout=r, noise=.2), **opts)
    stats = D.storage_stats()
    assert stats["resampled_nodes"] == S.storage_stats()["resampled_nodes"] > 0
    assert D.check_error() < 5.e-6
    np.testing.assert_allclose(D @ B[r.rows], (S @ B)[r.rows], atol=3.e-10)
    np.testing.assert_allclose(D.solve(B[r.rows]), S.solve(B)[r.rows], atol=3.e-9)


def test_short_range_interactions_across_ranks():
    r = dist.RowLayout.from_global_size(1500)
    rng = np.random.default_rng(0)
    X = rng.random((1500, 1))
    b = rng.normal(size=1500)
    opts = dict(length_scale=2.5e-3, noise=.01)
    S = kernels.hss(kernels.matrix(X, **opts))
    D = kernels.hss(kernels.matrix(X[r.rows], layout=r, **opts))
    assert D.check_error(5) < 1.e-6
    assert D.storage_stats()["resampled_nodes"] == S.storage_stats()["resampled_nodes"]
    np.testing.assert_allclose(D @ b[r.rows], (S @ b)[r.rows], atol=1.e-10)
    x = D.solve(b[r.rows])
    np.testing.assert_allclose(x, S.solve(b)[r.rows], atol=1.e-7)


def test_same_solution_warning_on_all_ranks():
    r = dist.RowLayout.from_global_size(400)
    X = np.linspace(0, 1, 400)[:, None]
    options = dict(length_scale=.3, noise=3.e-4)
    messages = []
    for K in (kernels.matrix(X, **options), kernels.matrix(X[r.rows], layout=r, **options)):
        with pytest.warns(RuntimeWarning, match="relative residual") as record:
            kernels.hss(K, leaf_size=24).solve(np.ones(K.X.shape[0]))
        messages.append(str(record[0].message))
    assert messages[0] == messages[1]


@pytest.mark.parametrize("compress", [kernels.h2, kernels.hss])
def test_memory_is_freed_with_the_last_reference(compress):
    rows = dist.RowLayout.from_global_size(90)
    K = kernels.matrix(rows.random(1, 2), layout=rows, noise=.3)
    b = np.ones(rows.nloc)
    gc.disable()
    try:
        H = compress(K, leaf_size=16)
        H @ b
        if compress is kernels.hss:
            H.solve(b)
        dead = weakref.ref(H)
        del H
        assert dead() is None
    finally:
        gc.enable()
