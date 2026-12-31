import numpy as np
import pytest
from scipy.linalg import block_diag

from schurilu import kernels
from schurilu.kernels._hierarchy._basis import NestedBasis, _interpolate


@pytest.mark.parametrize("rank", [0, 4, 10, 17])
def test_rank_revealing_interpolation(rank):
    gen = np.random.default_rng(246)
    M = gen.normal(size=(17, rank)) @ gen.normal(size=(rank, 22))
    U, indices, error, capped = _interpolate(M, 1.e-10, None)
    assert U.shape == (17, rank) and not capped and error < 1.e-10
    np.testing.assert_allclose(U @ M[indices], M, atol=1.e-11)
    if rank > 4:
        _, _, loss, capped = _interpolate(M, 1.e-10, 3)
        assert loss > 1.e-10 and capped


@pytest.mark.parametrize("storage", ["h2", "hss"])
@pytest.mark.parametrize("partial", [False, True])
def test_nested_exterior_and_full_cover(storage, partial):
    rng = np.random.default_rng(44)
    X = rng.uniform(size=(193, 2))
    K = kernels.matrix(X, length_scale=.35, noise=.1)
    if partial:
        K = K.derivative("y", axis=0)
    N = NestedBasis(K, storage, leaf_size=20, eta=.4, sample_size=200, compression_tol=1.e-8)
    tree, links = N.tree, N.links
    mat = K.block(tree.ids, tree.ids)
    cover = np.zeros(K.shape, dtype=int)
    for pairs in [links.far, links.near]:
        for t, targets in pairs.items():
            for s in targets:
                cover[tree.slice(t), tree.slice(s)] += 1
    np.testing.assert_array_equal(cover, 1)
    U = {}
    for nodes in reversed(tree.levels):
        for t in nodes:
            basis = N.bases[t]
            U[t] = basis.transfer
            if t < tree.leaves:
                assert basis.left == U[2*t].shape[1]
                U[t] = block_diag(U[2*t], U[2*t+1]) @ U[t]
            assert U[t].shape == (tree.hi[t]-tree.lo[t], basis.rank)
    ref = mat.copy()
    for t, targets in links.far.items():
        for s in targets:
            block = N.eval(N.skeletons[t], N.skeletons[s])
            ref[tree.slice(t), tree.slice(s)] = U[t] @ block @ U[s].T
    assert np.linalg.norm(ref-mat) < 2.e-8*np.linalg.norm(mat)
    assert any(0 < u.rank < u.transfer.shape[0] for u in N.bases.values())


def test_bad_controls_and_budget():
    K = kernels.matrix(np.ones((19, 2)))
    for opt in [dict(eta=0), dict(sample_size=1), dict(compression_tol=1.), dict(max_rank=0)]:
        with pytest.raises(ValueError):
            NestedBasis(K, "h2", **opt)
    with pytest.raises(MemoryError, match="max_bytes"):
        NestedBasis(K, "hss", max_bytes=2)
