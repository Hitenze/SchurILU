# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest
from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator

pytest.importorskip("mpi4py")
from mpi4py import MPI


@pytest.mark.parametrize("dos", ["kpm", "lanczos"])
def test_explicit_groups_count_each_probe_once(dos):
    comm = MPI.COMM_WORLD
    A = np.diag(np.arange(12.)) if not comm.rank else None
    options = dict(seed=2, bounds=(-1., 12.), method="PLanR", dos=dos, dos_nvec=5,
                   dos_deg=7, nslices=2, filter_deg=9)
    one = eigen.mpi.solve(A, (2., 7.), ngroups=1, **options)
    many = eigen.mpi.solve(A, (2., 7.), ngroups=min(2, comm.size), **options)
    assert many.info["ecount_stderr"] > 0.
    assert many.info["ecount_stderr"] == pytest.approx(one.info["ecount_stderr"])
    assert many.info["ecount"] == pytest.approx(one.info["ecount"])
    assert many.info["dos_nvec"] == 5
    assert many.info["seed"] == 2
    options["dos_nvec"] = 1  # one group gets no probes
    single = eigen.mpi.solve(A, (2., 7.), ngroups=min(2, comm.size), **options)
    assert np.isnan(single.info["ecount_stderr"])


def test_zero_row_operator_lanczos_sampling():
    layout = RowLayout.from_global_size(5)
    A = RowOperator(layout, lambda x: x * 0.)
    r = eigen.mpi.solve(A, (-1., 1.), dos="lanczos", dos_nvec=2, dos_deg=5)
    np.testing.assert_array_equal(r.eigenvalues, np.zeros(5))
    assert np.isfinite(r.info["ecount"]) and r.info["ecount_stderr"] == 0.
