import numpy as np
import pytest

from schurilu import kernels
from schurilu.kernels._hierarchy._clusters import ClusterTree


@pytest.mark.parametrize("n,m,d", [(1, 4, 1), (30, 2, 2), (57, 8, 4), (127, 12, 20)])
def test_complete_binary_cluster_tree(n, m, d):
    X = np.random.default_rng(44).normal(size=(n, d))
    X[::2] = X[0]
    tree = ClusterTree(kernels.matrix(X), m)
    np.testing.assert_array_equal(np.sort(tree.ids), np.arange(n))
    assert np.all(np.diff(tree.ids[np.all(tree.X == X[0], axis=1)]) > 0)
    np.testing.assert_array_equal(X[tree.ids], tree.X)
    np.testing.assert_array_equal(tree.perm.invert_permutation(tree.X), X)
    assert tree.nbytes >= X.nbytes
    for nodes in tree.levels:
        assert sum(tree.hi[t]-tree.lo[t] for t in nodes) == n
    assert max(tree.hi[t]-tree.lo[t] for t in tree.levels[-1]) <= m
    for t in range(1, tree.leaves):
        assert tree.lo[t] == tree.lo[2*t] and tree.hi[t] == tree.hi[2*t+1]
    assert tree.team.sent == tree.team.received == 0


def test_separation_and_invalid_inputs():
    X = np.array([[1.], [1.1], [3.], [4.]])
    tree = ClusterTree(kernels.matrix(X), 2)
    assert tree.separated(2, 3, 1.) and not tree.separated(2, 3, 2.)
    with pytest.raises(ValueError):
        ClusterTree(kernels.matrix(X, X), 2)
    with pytest.raises(ValueError):
        ClusterTree(kernels.matrix(X), 1)
