"""Parallel k-way partition: the runtime's multilevel_kway must equal the serial one.

Contraction, induced subgraphs and the symmetric pattern split rows among threads, but
the random steps (matching, initial bisection, refinement) run in the same order, so
the ordering, the level pointers and the domain pointers match serial bit for bit.
The graphs below include ones large enough to take the parallel paths (16384 rows).
"""
import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
from schurilu import backend as B
from schurilu import parallel
from schurilu.reordering import kway
from schurilu.utils import fd3d

pytestmark = pytest.mark.skipif(not kway.kway_available(), reason="needs the compiled partitioner")

THREADS = (1, 2, 3, 4)


def _star(n):
    # One hub joined to all others: long contracted rows take the slot path.
    rows = np.r_[np.zeros(n - 1, int), np.arange(1, n)]
    cols = np.r_[np.arange(1, n), np.zeros(n - 1, int)]
    S = sparse.csr_matrix((np.ones(2 * n - 2), (rows, cols)), shape=(n, n))
    return (S + sparse.eye(n)).tocsr()


def _graphs():
    yield "empty", sparse.csr_matrix((0, 0))
    yield "one", sparse.csr_matrix(np.eye(1))
    yield "diagonal", sparse.eye(40000, format="csr")
    yield "small", fd3d(9, 8, 7)
    yield "fd3d", fd3d(34, 34, 34)
    yield "blocks", sparse.block_diag([fd3d(27, 27, 27), fd3d(20, 20, 20)], format="csr")
    yield "star", _star(40000)
    rng = np.random.default_rng(7)
    R = sparse.random(40000, 40000, density=5 / 40000, random_state=rng, format="csr")
    yield "random", (R + R.T + sparse.eye(40000)).tocsr()
    # Unsymmetric pattern: the symmetric pattern is built from both triangles.
    yield "upper", sparse.triu(fd3d(30, 30, 30), format="csr")


def _run(A, threads, **kw):
    if threads is None:
        return kway.multilevel_partition_kway(A, return_domains=True, **kw)
    torch.set_num_threads(threads)
    token = B._executor.set(parallel._Setup())
    try:
        return kway.multilevel_partition_kway(A, return_domains=True, **kw)
    finally:
        B._executor.reset(token)


@pytest.fixture
def keep_threads():
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("name, A", list(_graphs()), ids=[g[0] for g in _graphs()])
@pytest.mark.parametrize("kw", [
    {"nlev": 3, "k": 4},
    {"nlev": 2, "k": 8, "method": "kway"},
    {"nlev": 3, "k": 3, "method": "recursive", "ncuts": 2, "seed": 5},
    {"nlev": 2, "k": 4, "contig": True, "ufactor": 10.0},
], ids=["default", "kway8", "recursive3", "contig"])
def test_multilevel_kway_matches_serial(name, A, kw, keep_threads):
    expected = _run(A, None, minsep=16, **kw)
    for t in THREADS:
        got = _run(A, t, minsep=16, **kw)
        assert got[2] == expected[2]
        for a, b in zip((got[0], got[1], got[3]), (expected[0], expected[1], expected[3])):
            assert a.dtype == b.dtype == np.int64
            np.testing.assert_array_equal(a, b)
    perm = expected[0]
    np.testing.assert_array_equal(np.sort(perm), np.arange(A.shape[0]))


def test_runtime_errors_match_serial(keep_threads):
    A = fd3d(5, 5, 5)
    for bad in ({"k": 1}, {"nlev": 0}, {"minsep": -1}, {"ncuts": 0}):
        with pytest.raises(ValueError):
            _run(A, None, **bad)
        with pytest.raises(ValueError):
            _run(A, 2, **bad)


def test_gemslr_default_partition_across_threads(keep_threads):
    A = fd3d(34, 34, 34)
    ref = si.GeMSLR(A, backend="cpp", nlev=3, rank_k=2, ilu_type="iluk")
    b = np.linspace(0, 1, A.shape[0])
    expected = ref.solve(b)
    for t in (1, 2, 4):
        torch.set_num_threads(t)
        M = parallel.GeMSLR(A, nlev=3, rank_k=2, ilu_type="iluk")
        np.testing.assert_array_equal(M.factor.p, ref.p)
        np.testing.assert_array_equal(M.factor.lev_ptr, ref.lev_ptr)
        np.testing.assert_array_equal(M.solve(b), expected)
