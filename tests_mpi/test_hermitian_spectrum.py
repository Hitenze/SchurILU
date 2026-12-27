# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest
from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator
from tests.eigen.test_hermitian_near import pencil

pytest.importorskip("mpi4py")
from mpi4py import MPI


@pytest.mark.parametrize("method", ["kpm", "lanczos"])
def test_complex_dos_explicit_vs_distributed(method):
    comm = MPI.COMM_WORLD
    A, M, w, _ = pencil(12)
    layout = RowLayout.from_global_size(len(w))
    AA, MM = [RowOperator.from_local_matrix(layout, X[layout.rows]) for X in (A, M)]
    options = dict(hermitian=True, bounds=(-.5, 11.5), method=method, msteps=6, nvec=3, deg=10)
    full = eigen.mpi.spectral_density(A if not comm.rank else None, M if not comm.rank else None,
                                      **options)
    inv = np.linalg.inv(M)[layout.rows]
    solve = lambda x: inv @ layout.allgather(x)
    rows = eigen.mpi.spectral_density(AA, MM, bsolve=solve, **options)
    np.testing.assert_allclose(full.y, rows.y, atol=1e-10)
    assert rows.count_stderr(1., 6.) == pytest.approx(full.count_stderr(1., 6.))
    lo, hi = eigen.mpi.spectrum_bounds(AA, MM, hermitian=True, bsolve=solve)
    np.testing.assert_allclose([lo, hi], [0., 11.], atol=1e-10)
