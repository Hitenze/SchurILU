# SPDX-License-Identifier: LGPL-2.1-only
"""The convergence report of parallel SchurCheb follows the residuals of its result."""

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI  # noqa: E402

from schurilu.distributed import RowLayout  # noqa: E402
from schurilu.eigen.mpi import schurcheb  # noqa: E402
from tests.eigen._problems import laplacian, reference  # noqa: E402
from tests.eigen.test_schurcheb_convergence import (  # noqa: E402
    check_report, coarse_case, scaled_unknowns)

COMM = MPI.COMM_WORLD


def test_report():
    A, M, b = coarse_case()
    r = schurcheb(A, M, 0., b, neig=15, ndom=6, nnode=12)
    assert r.info["converged"] and r.info["nconv"] == 15 and not r.info["truncated"]
    check_report(A, M, r, b)
    with pytest.warns(RuntimeWarning, match="relative residual above residual_tol"):
        r = schurcheb(A, M, 0., b, neig=15, ndom=6, nnode=COMM.size, ncol=1, node_vectors=15,
                      residual_tol=1e-12)
    assert not r.info["converged"] and r.info["nconv"] < 15
    check_report(A, M, r, b)


def test_report_with_local_rows():
    A, M, b = coarse_case()
    layout = RowLayout.from_global_size(A.shape[0])
    args = A[layout.rows], M[layout.rows], 0., b
    r = schurcheb(*args, neig=15, ndom=6, nnode=12, layout=layout)
    full = schurcheb(A, M, 0., b, neig=15, ndom=6, nnode=12)
    assert r.info["converged"] and r.info["nconv"] == 15
    np.testing.assert_allclose(r.info["relative_residuals"], full.info["relative_residuals"],
                               rtol=.5, atol=1e-10)
    with pytest.warns(RuntimeWarning, match="relative residual above residual_tol"):
        r = schurcheb(*args, neig=15, ndom=6, nnode=2, node_vectors=15, layout=layout, ncol=1)
    assert not r.info["converged"] and r.info["nconv"] < 15


def test_interval_with_more_than_neig_eigenvalues():
    A = laplacian(16, 16)
    w = reference(A)
    b = .5 * (w[9] + w[10])
    assert schurcheb(A, None, 0., b, neig=10).info["converged"]
    with pytest.warns(RuntimeWarning, match="Raise neig"):
        r = schurcheb(A, None, 0., b, neig=9)
    assert len(r.eigenvalues) == 9 and r.info["truncated"] and not r.info["converged"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_units_of_the_unknowns_do_not_move_the_interval():
    A, M, want, b = scaled_unknowns()
    r = schurcheb(A, M, 0., b, neig=12, ndom=4)
    np.testing.assert_allclose(r.eigenvalues, want, rtol=1e-6)
