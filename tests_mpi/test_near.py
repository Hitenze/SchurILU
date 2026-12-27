# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator

pytest.importorskip("mpi4py")
from mpi4py import MPI


@pytest.mark.parametrize("n", [2, 55])
def test_near_local_and_root_solve(n):
    comm = MPI.COMM_WORLD
    w = np.arange(n, dtype=float)
    d = np.linspace(.5, 1.75, n)
    k = min(3, n - 1)
    sigma = n / 2. - .32
    A, M = (sp.diags(w * d), sp.diags(d)) if comm.rank == 0 else (None, None)
    full = eigen.mpi.near(A, k, sigma, M=M, v0=np.ones(n) if comm.rank == 0 else None)
    layout = RowLayout.from_global_size(n, comm)
    a, m = layout.local(w * d), layout.local(d)
    local = eigen.mpi.near(RowOperator(layout, lambda x: a * x), k, sigma,
                           M=RowOperator(layout, lambda x: m * x),
                           solve_shift=lambda z, b: b / (a - z * m), v0=np.ones(layout.nloc))
    V = local.gather_vectors()
    assert local.converged and full.info["converged"]
    assert local.local_eigenvectors.shape == (layout.nloc, k)
    assert full.eigenvectors.shape == (n, k)
    assert full.info["shift_solver"]["application"] == "root"
    assert local.info["shift_solver"]["application"] == "collective"
    expected = np.sort(w[np.argsort(abs(w - sigma))[:k]])
    np.testing.assert_allclose(local.eigenvalues, expected, atol=1e-10)
    np.testing.assert_allclose(full.eigenvalues, expected, atol=1e-10)
    if not comm.rank:
        np.testing.assert_allclose(V.T @ (d[:, None] * V), np.eye(k), atol=1.e-11)


def test_near_collective_failure():
    layout = RowLayout.from_global_size(24)
    d = layout.local(np.arange(24.))
    A = RowOperator(layout, lambda x: d * x)
    with pytest.raises(ValueError, match="shape"):
        eigen.mpi.near(A, 2, 3.5, solve_shift=lambda z, b: b[:-1] if not layout.rank else b)
    with pytest.raises((ValueError, RuntimeError), match="factor"):
        eigen.mpi.near(sp.diags(np.arange(24.)), 2, 2.)
    with pytest.raises(ValueError, match="m"):
        eigen.mpi.near(A, 2, 3.5, m=1 if not layout.rank else 7, solve_shift=lambda z, b: b)
