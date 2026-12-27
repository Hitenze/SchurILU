# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen

pytest.importorskip("mpi4py")
from mpi4py import MPI


def test_refined_result_and_diagnostics_broadcast():
    comm = MPI.COMM_WORLD
    vals = np.arange(1., 20.)
    vals[5] = vals[4]
    A = sp.diags(vals**2) if not comm.rank else None
    M = sp.diags(vals) if not comm.rank else None
    for mode in ("none", "check", "ritz"):
        r = eigen.mpi.solve(A, (3., 10.), M=M, refinement=mode, nslices=2, dos_deg=25,
                            dos_nvec=3, bounds=(0., 20.))
        diag = r.info["refinement"]
        assert all(v == diag for v in comm.allgather(diag))
        assert diag["mode"] == mode
        np.testing.assert_allclose(r.eigenvalues, vals[2:10], atol=1.e-12)
        V = r.eigenvectors
        np.testing.assert_allclose(V.T @ (vals[:, None] * V), np.eye(len(r)), atol=1.e-12)
        if mode == "ritz":
            assert diag["status"] == "applied" and diag["orthogonality"] < 1.e-12
    r = eigen.mpi.solve(A, (25., 30.), M=M, refinement="check", bounds=(0., 20.))
    assert r.info["refinement"]["status"] == "empty"
    with pytest.raises(ValueError, match="refinement"):
        eigen.mpi.solve(A, (3., 10.), refinement="invalid" if comm.rank == 0 else "none")
