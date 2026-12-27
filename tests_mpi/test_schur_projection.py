# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest

from schurilu import eigen
from schurilu.eigen.mpi._schurcheb_linalg import projected_pair, symmetric_inplace

from tests.eigen._problems import laplacian

pytest.importorskip("mpi4py")
from mpi4py import MPI


def test_projection_panels_on_root():
    comm = MPI.COMM_WORLD
    blocks = np.random.default_rng(12).normal(size=(3, 9, 7))
    rows = slice(9 * comm.rank // comm.size, 9 * (comm.rank + 1) // comm.size)
    G, H, width = projected_pair(comm, *blocks[:, rows, :], block=3)
    assert width == 3
    if comm.rank == 0:
        for product, target in zip((G, H), blocks[1:]):
            exact = blocks[0].T @ target
            np.testing.assert_allclose(product, exact, atol=1e-13)
            np.testing.assert_allclose(symmetric_inplace(product, width),
                                      (exact + exact.T) / 2, atol=1e-13)
    else:
        assert G is None and H is None


def test_projection_budget():
    opts = dict(neig=4, nnode=3, ndom=4, orth_block=3)
    A = laplacian(9, 7)
    with pytest.raises(MemoryError, match="max_projected_bytes"):
        eigen.mpi.schurcheb(A, max_projected_bytes=1, **opts)
    result = eigen.mpi.schurcheb(A, **opts)
    info = result.info
    assert info["projected_bytes"] == 16 * info["basis_rank"] ** 2
    assert info["projection_block_rows"] == 3
    assert info["times"]["projected_solve"] >= 0
    assert info["times"]["project"] >= 0
