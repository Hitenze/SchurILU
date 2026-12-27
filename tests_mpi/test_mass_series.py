# SPDX-License-Identifier: LGPL-2.1-only
"""Mass polynomials of explicit local rows against the checked products."""

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu.distributed import RowLayout, RowOperator, _layout
from schurilu.eigen import mpi
from schurilu.eigen._evsl._mass import apply_series, mass_series
from schurilu.eigen.mpi._inputs import row_pencil
from schurilu.eigen.mpi._row_pencil import _matrix_series

COMM = MPI.COMM_WORLD
N = 23


def _mass():
    return sp.diags([1 / 6, 4 / 6, 1 / 6], [-1, 0, 1], shape=(N, N)).tocsr()


def _series(exponent=-1.):
    c, cc, dd, _ = mass_series(.3, 1.01, exponent, 1e-13, 2000)
    return c, cc, dd


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("columns", [None, 0, 3])
def test_same_values_as_checked_products(monkeypatch, dtype, columns):
    layout = RowLayout.from_global_size(N, COMM)
    M = RowOperator.from_local_matrix(layout, _mass()[layout.rows])
    if dtype is complex:
        M, _ = row_pencil(M, None, layout, hermitian=True)
    x = layout.random(2, columns).astype(dtype)
    if dtype is complex:
        x = x - 1j * layout.random(3, columns)
    before = x.copy()
    want = apply_series(M, *_series(), x)

    calls = []
    agree = _layout._agree
    monkeypatch.setattr(_layout, "_agree", lambda *a, **k: calls.append(1) or agree(*a, **k))
    y = _matrix_series(M, *_series(), x)
    assert len(calls) <= 2
    assert y.dtype == x.dtype
    np.testing.assert_array_equal(y, want)
    np.testing.assert_array_equal(x, before)
    Y = layout.allgather(y)
    np.testing.assert_allclose(_mass() @ Y, layout.allgather(x), atol=1e-11)


def _message(fn):
    try:
        fn()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return ""


def test_a_failure_on_one_rank_raises_everywhere():
    layout = RowLayout.from_global_size(N, COMM)
    M = RowOperator.from_local_matrix(layout, _mass()[layout.rows])
    last = layout.rank == layout.size - 1
    bad = np.ones(layout.nloc + last)
    nan = np.full(layout.nloc, np.nan if last else 1.)
    for x, text in ((bad, "local rows"), (nan, "finite")):
        messages = COMM.allgather(_message(lambda: _matrix_series(M, *_series(), x)))
        assert all(text in m for m in messages), messages

    class Broken:
        def __matmul__(self, x):
            raise MemoryError("no room")
    if last:
        M._local_rows = Broken()
    messages = COMM.allgather(_message(lambda: _matrix_series(M, *_series(), np.ones(layout.nloc))))
    assert all("no room" in m for m in messages), messages


def test_generalized_interval_with_row_input():
    layout = RowLayout.from_global_size(N, COMM)
    K = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(N, N)).tocsr()
    w = sla.eigh(K.toarray(), _mass().toarray(), eigvals_only=True)
    A = RowOperator.from_local_matrix(layout, K[layout.rows])
    M = RowOperator.from_local_matrix(layout, _mass()[layout.rows])
    r = mpi.solve(A, (0., 1.), M=M, method="PLanN")
    np.testing.assert_allclose(r.eigenvalues, w[w <= 1.], atol=1e-9)
    callback = RowOperator(layout, M.matvec)
    r = mpi.solve(A, (0., 1.), M=callback, method="PLanN")
    np.testing.assert_allclose(r.eigenvalues, w[w <= 1.], atol=1e-9)


def test_a_subclass_keeps_its_own_products():
    class Doubled(RowOperator):
        def _apply(self, x, ndim, reverse=False):
            return 2. * super()._apply(x, ndim, reverse)

    layout = RowLayout.from_global_size(N, COMM)
    M = Doubled.from_local_matrix(layout, _mass()[layout.rows])
    A = RowOperator.from_local_matrix(layout, sp.identity(N, format="csr")[layout.rows])
    w = np.sort(.5 / np.linalg.eigvalsh(_mass().toarray()))
    r = mpi.solve(A, (0., .9), M=M, method="PLanN")
    np.testing.assert_allclose(r.eigenvalues, w[w <= .9], atol=1e-9)
