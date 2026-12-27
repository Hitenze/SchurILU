# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen

pytest.importorskip("mpi4py")
from mpi4py import MPI


@pytest.mark.parametrize("generalized", [False, True])
@pytest.mark.parametrize("ngroups", [1, 2])
def test_group_shifted_solve(generalized, ngroups):
    comm = MPI.COMM_WORLD
    if comm.size < ngroups:
        pytest.skip("needs multiple groups")
    w = np.arange(1., 17.)
    d = np.linspace(1., 2., 16) if generalized else np.ones(16)
    a = w * d
    seen = []

    def solve(z, rhs):
        assert rhs.shape == w.shape
        seen.append(z)
        return rhs / (a - z * d)

    A = sp.diags(a)
    M = sp.diags(d) if generalized else None
    opts = dict(method="RLanR", nslices=2, ngroups=ngroups, rational="ls",
                num_poles=2, pole_rule="gauss", ls_beta=.2, dos_nvec=2, dos_deg=12)
    baseline = eigen.mpi.solve(A, (4., 8.), M=M, **opts)
    r = eigen.mpi.solve(A, (4., 8.), M=M, solve_shift=solve, **opts)
    nsolves = comm.allreduce(len(seen))
    np.testing.assert_allclose(r.eigenvalues, w[3:8], atol=1e-12)
    np.testing.assert_allclose(r.eigenvalues, baseline.eigenvalues, atol=1e-12)
    info = r.info["shift_solver"]
    assert info["application"] == "group_root"
    assert sum(s["solves"] for s in info["shifts"]) == nsolves
    assert {s["group"] for s in info["shifts"]} == set(range(ngroups))


def test_shift_failure_propagates():
    A = sp.diags(np.arange(1., 17.))
    with pytest.raises((ValueError, RuntimeError), match="residual"):
        eigen.mpi.solve(A, (2., 4.), method="RLanR", solve_shift=lambda z, b: b,
                        nslices=2, ngroups=1, dos_deg=8, dos_nvec=2)
    with pytest.raises(ValueError, match="rational"):
        eigen.mpi.solve(A, (2., 4.), method="RLanN",
                        rational="bad" if MPI.COMM_WORLD.rank == 0 else "power")
