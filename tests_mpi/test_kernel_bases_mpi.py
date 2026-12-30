import numpy as np
import pytest
pytest.importorskip("mpi4py")

from schurilu import distributed as dist, kernels
from schurilu.kernels._hierarchy._basis import NestedBasis


@pytest.mark.parametrize("storage", ["h2", "hss"])
def test_skeletons_and_transfers(storage):
    rows = dist.RowLayout.from_global_size(455)
    X = np.random.default_rng(911).uniform(size=(rows.n, 2))
    A = kernels.matrix(X, length_scale=.23)
    K = kernels.matrix(X[rows.rows], length_scale=.23, layout=rows)
    options = dict(leaf_size=17, compression_tol=1.e-6, eta=.55, sample_size=58)
    ref = NestedBasis(A, storage, **options)
    B = NestedBasis(K, storage, **options)
    assert rows.sum(len(B.bases)) == len(ref.bases)
    for t, it in B.bases.items():
        assert B.tree.owners[t] == rows.rank
        np.testing.assert_allclose(it.transfer, ref.bases[t].transfer, atol=1.e-10)
        np.testing.assert_allclose(B.skeletons[t], ref.skeletons[t], atol=1.e-10)
        assert B.links.far[t] == ref.links.far[t]
    if rows.size > 1:
        assert len(B.bases) < len(ref.bases)
    with pytest.raises(MemoryError, match="max_bytes"):
        NestedBasis(K, storage, **options, max_bytes=100 if rows.rank == 0 else None)
