import numpy as np
import pytest
pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import distributed as dist, kernels
from schurilu.kernels._hierarchy._clusters import ClusterTree
from schurilu.kernels._hierarchy._exchange import Route


@pytest.mark.parametrize("n,m,d", [(1, 4, 1), (7, 3, 2), (205, 8, 3), (513, 24, 6)])
@pytest.mark.parametrize("skew", [False, True])
def test_permutation_across_empty_ranks(n, m, d, skew, monkeypatch):
    comm = MPI.COMM_WORLD
    if skew:
        r = dist.RowLayout.from_local_size(n if comm.rank == comm.size-1 else 0)
    else:
        r = dist.RowLayout.from_global_size(n)
    X = np.random.default_rng(9).normal(size=(n, d))
    X[::3] = X[0]
    A = kernels.matrix(X)
    K = kernels.matrix(X[r.rows], layout=r)
    ref = ClusterTree(A, m)

    def fail(*args):
        raise AssertionError("global point or vector gather")
    monkeypatch.setattr(dist.RowLayout, "allgather", fail)
    tree = ClusterTree(K, m)
    s = slice(tree.start, tree.stop)
    assert len(tree.X) == tree.stop-tree.start
    np.testing.assert_array_equal(tree.ids, ref.ids[s])
    np.testing.assert_array_equal(tree.boxes, ref.boxes)
    np.testing.assert_array_equal(tree.X, ref.X[s])
    np.testing.assert_array_equal(tree.perm.invert_permutation(tree.X), X[r.rows])
    ids = np.array([r.rank % n, n-1, 0])
    np.testing.assert_array_equal(tree.samples(ids), ref.X[ids])
    for j, route in enumerate(tree.children):
        leaves = {t: np.array([t]) for t in tree.levels[j+1]}
        vectors = route.pull(leaves)
        for node in tree.levels[j]:
            assert vectors[2*node] == 2*node and vectors[2*node+1] == 2*node+1
        recovered = route.push(vectors)
        assert set(recovered) == set(leaves)
        for key in leaves:
            np.testing.assert_array_equal(recovered[key], leaves[key])
    route = Route(tree.team, tree.owners, [1])
    result = route.push({1:np.array([1.])})
    if r.rank == 0:
        np.testing.assert_array_equal(result[1], [r.size])
    assert r.sum(tree.team.sent) == r.sum(tree.team.received)
