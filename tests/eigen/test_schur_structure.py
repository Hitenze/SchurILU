# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb reuses structure but refreshes numerical interior solves."""

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen
from schurilu.eigen._schurcheb._structure import ShiftPattern

from ._problems import laplacian


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_shifted_union_cancellation(fmt):
    A = sp.coo_matrix(([1., 4., 2., -1.], ([0, 2, 0, 2], [0, 3, 0, 1])), shape=(3, 4))
    M = sp.csr_matrix(([1., 3., 1.], ([0, 1, 2], [0, 1, 2])), shape=A.shape)
    family = ShiftPattern(A, M, fmt)
    X, Y = family.at(3.), family.at(-.5)
    assert X.format == Y.format == fmt
    assert np.shares_memory(X.indices, Y.indices)
    assert not np.shares_memory(X.data, Y.data)
    assert X.nnz == Y.nnz == 5
    np.testing.assert_allclose(X.toarray(), (A - 3 * M).toarray())
    np.testing.assert_allclose(Y.toarray(), (A + .5 * M).toarray())


def test_interleaved_interior_lu_and_shared_order():
    A = laplacian(11, 9)
    M = sp.diags(np.linspace(.5, 1.2, A.shape[0]), format="csr")
    split = eigen.SchurCheb(A, M, ndom=4).split
    # Keep all three shifts live. The latter two reuse a fill-reducing
    # order, including the indefinite case, but have different factors.
    systems = [split.shifted(s) for s in (0., 1.79, -0.6)]
    report = split.structure.report()
    assert report["orderings"] == 1 and report["factorizations"] == 3
    assert systems[1].lu is not systems[2].lu
    rhs = np.random.default_rng(6).normal(size=(split.B.shape[0], 3))
    for system in systems:
        B = split.B - system.sigma * split.MB
        X = system.solve_B(rhs)
        np.testing.assert_allclose(B @ X, rhs, atol=1e-11)
        np.testing.assert_allclose(system.solve_B(rhs[:, 0]), X[:, 0], atol=1e-11)


def test_structure_counters_and_projection():
    solver = eigen.SchurCheb(laplacian(9, 8), ndom=4)
    for index, method in enumerate(["lu", "ilu", "lu"], 1):
        result = solver.solve(0., .45, neig=3, nnode=2, interior_solver=method)
        info = result.info
        assert info["projected_bytes"] == 16 * info["basis_rank"] ** 2
        assert info["shift_structure"]["orderings"] == 1
        assert info["shift_structure"]["factorizations"] == 2 * index
        assert info["shift_structure"]["interior_nnz"] > 0


def test_root_projection_limit():
    A = laplacian(8, 8)
    with pytest.raises(MemoryError, match="max_projected_bytes"):
        eigen.schurcheb(A, neig=3, nnode=2, ndom=4, max_projected_bytes=1)
