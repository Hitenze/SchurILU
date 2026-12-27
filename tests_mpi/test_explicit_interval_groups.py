# SPDX-License-Identifier: LGPL-2.1-only
"""EVSL group leaders share a root pencil with custom mass or shift options."""

import numpy as np
import pytest

from schurilu import eigen
from tests.eigen.test_hermitian_intervals import matrices
from tests_mpi.test_hermitian_intervals import _check, _options

pytest.importorskip("mpi4py")
from mpi4py import MPI


@pytest.mark.parametrize("method", ["PLanR", "RLanR"])
def test_root_hermitian_groups(method):
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("concurrent slices need at least two ranks")
    A, M, w, Q = matrices(10)
    root = comm.rank == 0
    opts = _options()
    seen = []

    def bsolve(x):
        seen.append("mass")
        return np.linalg.solve(M, x)

    def shift(z, x):
        seen.append("shift")
        return np.linalg.solve(A - z * M, x)

    if method.startswith("R"):
        opts.update(solve_shift=shift, rational="ls")
    else:
        opts.update(bsolve=bsolve)
    result = eigen.mpi.solve(A if root else None, (3., 8.), M=M if root else None,
                             method=method, v0=Q[:, 2] if root else None,
                             nslices=2, ngroups=2, **opts)
    _check(A, M, w, result, result.eigenvectors)
    leaders = {0, (comm.size + 1) // 2}
    assert bool(seen) == (comm.rank in leaders)
    assert result.info["ngroups"] == 2
    if method.startswith("R"):
        log = result.info["shift_solver"]
        assert log["application"] == "group_root"
        assert {s["group"] for s in log["shifts"]} == {0, 1}
        assert all(s["max_relative_residual"] < 1e-10 for s in log["shifts"])
    else:
        assert result.info["bsolve"] == ["user", "user"]


def test_explicit_real_groups_with_start_and_missing_mass_callback():
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("concurrent slices need at least two ranks")
    d = np.arange(10, dtype=float)
    M = np.diag(1 + d / 10)
    A = M * d
    options = _options()
    options.update(hermitian=False, method="PLanN", nslices=2, ngroups=2)
    v = np.ones(10) if not comm.rank else None
    r = eigen.mpi.solve(A, (2., 6.), M=M, v0=v, **options)
    np.testing.assert_allclose(r.eigenvalues, d[2:7], atol=1e-10)
    assert r.info["bsolve"] == ["lu", "lu"]
    callback = (lambda x: x / M.diagonal()) if not comm.rank else None
    with pytest.raises(ValueError, match="every slice group leader"):
        eigen.mpi.solve(A, (2., 6.), M=M, bsolve=callback, **options)
