# SPDX-License-Identifier: LGPL-2.1-only
"""KPM with MPI slice groups, callback operators, and empty owners."""

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator
from schurilu.eigen._evsl._dos import ProbeCounts
from schurilu.eigen.mpi import _evsl_dos
from schurilu.eigen.mpi._evsl_ops import DPencil

pytest.importorskip("mpi4py")
from mpi4py import MPI

COMM = MPI.COMM_WORLD


@pytest.mark.parametrize("mode", ["cheb", "direct"])
def test_strided_slice_ids_and_reductions(monkeypatch, mode):
    n, seed, deg = 15, 23, 9
    ids = list(range(1, 36, 2))
    d = np.linspace(1., 1.25, n)
    w = np.linspace(-.8, .8, n)
    P = DPencil(sp.diags(d * w, format="csr"), sp.diags(d, format="csr"), COMM, "python")
    P.setup_bsolve(mode, bbounds=(1., 1.25))
    reduce = _evsl_dos.allsum
    calls = []

    def observe(comm, block):
        calls.append(block.shape)
        return reduce(comm, block)

    monkeypatch.setattr(_evsl_dos, "allsum", observe)
    samples = ProbeCounts(n, -1., 1., -.4, .3, "kpm", deg, 0, 36)
    empty = _evsl_dos.kpm_moments(P, -1., 1., deg, [], seed, samples)
    actual = _evsl_dos.kpm_moments(P, -1., 1., deg, ids, seed, samples)
    T = np.cos(np.outer(np.arccos(w), np.arange(deg + 1)))
    V = np.array([np.random.default_rng([seed, 1, i]).standard_normal(n) for i in ids])
    moments = V**2 @ T / np.sum(V**2, axis=1, keepdims=True)
    np.testing.assert_array_equal(empty, np.zeros(deg + 1))
    np.testing.assert_allclose(actual, moments.sum(axis=0), atol=1e-8)
    np.testing.assert_allclose(samples.values[ids], n * (moments @ samples.weights), atol=1e-9)
    np.testing.assert_array_equal(samples.values[::2], 0.)
    assert calls == [(16, deg + 1), (2, deg + 1)]
    assert P.matvecs == P.solves == len(ids) * deg


@pytest.mark.parametrize("mass", [False, True])
def test_blocks_with_empty_owner_and_tail(mass):
    rows = RowLayout.from_local_size(0 if COMM.rank == 0 and COMM.size > 1 else 5 + COMM.rank)
    w = rows.local(np.linspace(-.9, .9, rows.n))
    d = rows.local(np.linspace(1., 1.2, rows.n)) if mass else np.ones_like(w)
    calls = []

    def mult(x):
        calls.append(x.shape[1:])
        return (d * w) * x if x.ndim == 1 else (d * w)[:, None] * x

    A = RowOperator(rows, mult, matmat=mult)
    M = RowOperator(rows, lambda x: d*x, matmat=lambda X: d[:, None]*X) if mass else None
    options = dict(method="kpm", seed=5, nvec=17, deg=7, bounds=(-1., 1.))
    result = eigen.mpi.spectral_density(A, M, **options)
    ref = eigen.mpi.spectral_density(RowOperator(rows, lambda x: w*x), **options)
    np.testing.assert_allclose(result.y, ref.y, atol=1e-10)
    assert result.count_stderr(-.5, .4) == pytest.approx(ref.count_stderr(-.5, .4))
    assert result.info["matvecs"] == 17 * 7
    assert result.info["solves"] == (17 * 7 if mass else 0)
    assert calls == [(16,)] * 7 + [()] * 7


def test_bad_batch_is_reported_on_all_ranks():
    rows = RowLayout.from_global_size(19)
    A = RowOperator(rows, lambda x: x, matmat=lambda x: x if COMM.rank else x * np.nan)
    with pytest.raises(ValueError, match="finite"):
        eigen.mpi.spectral_density(A, method="kpm", nvec=3, deg=8, bounds=(-1., 2.))
