import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
import schurilu.parallel as parallel
from schurilu.reordering.kway import kway_partition, multilevel_partition_kway, partition_edge_cut
from schurilu.utils import fd3d

LARGE = 16384  # smaller graphs use the serial partitioner
OPTIONS = {"ufactor": 30.0, "niter": 10, "ncuts": 1, "seed": 0, "contig": False}


def labels(A, k, method="kway", index=None, **options):
    A = sparse.csr_matrix(A)
    opt = {**OPTIONS, **options}
    index = index or A.indptr.dtype
    return parallel._runtime.kway_partition(A.indptr.astype(index), A.indices.astype(index), A.shape[0], k,
                                            {"kway": 0, "recursive": 1}[method], *opt.values())


def order(A, nlev, k, minsep=16, **options):
    A = sparse.csr_matrix(A)
    opt = {**OPTIONS, **options}
    return parallel._runtime.multilevel_kway(A.indptr, A.indices, A.shape[0], nlev, k, minsep,
                                             0 if k >= 8 else 1, *opt.values())


def pattern(rows, cols, n):
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def irregular(n=30000, seed=0):
    # Heavy-tailed degrees, unsymmetric pattern, some empty rows.
    rng = np.random.default_rng(seed)
    return pattern((n * rng.random(3 * n) ** 3).astype(int), rng.integers(0, n, 3 * n), n)


def shuffled(A, seed=0):
    p = np.random.default_rng(seed).permutation(A.shape[0])
    return A[p][:, p]


GRAPHS = {
    "fd3d": lambda: fd3d(30, 30, 30),
    "fd2d": lambda: fd3d(200, 150),
    "shuffled": lambda: shuffled(fd3d(30, 30, 30)),
    "irregular": irregular,
    "path": lambda: sparse.diags([1., 1.], [-1, 1], shape=(40000, 40000), format="csr"),
    "stars": lambda: pattern(np.arange(40000), np.arange(40000) // 100 * 100, 40000),
    "one star": lambda: pattern(np.arange(20000), np.zeros(20000, int), 20000),
    "disconnected": lambda: sparse.block_diag([fd3d(20, 20, 10)] * 6, format="csr"),
    "pairs": lambda: pattern(np.arange(0, 40000, 2), np.arange(1, 40000, 2), 40000),
    "edgeless": lambda: sparse.csr_matrix((20000, 20000)),
    "diagonal": lambda: sparse.eye(20000, format="csr"),
    "dense rows": lambda: fd3d(30, 30, 30) + pattern(np.repeat([0, 13000], 27000),
                                                     np.tile(np.arange(27000), 2), 27000),
}


@pytest.fixture
def threads():
    before = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(before)


def check(A, part, k, ub=1.03):
    n = A.shape[0]
    assert part.shape == (n,) and part.dtype == np.int64
    weight = np.bincount(part, minlength=k)
    assert len(weight) == k and weight.min() > 0
    assert weight.max() <= np.ceil(ub * n / k)


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("k", [2, 4, 7, 16])
def test_labels_and_thread_counts(name, k, threads):
    A = GRAPHS[name]()
    assert A.shape[0] >= LARGE
    threads(4)
    part = labels(A, k)
    check(A, part, k)
    for count in (1, 2, 3, 4):
        threads(count)
        np.testing.assert_array_equal(labels(A, k), part)


@pytest.mark.parametrize("name", GRAPHS)
def test_order_has_independent_domains(name, threads):
    A = GRAPHS[name]()
    n, k = A.shape[0], 4
    threads(4)
    p, lev, dom = order(A, 4, k)
    np.testing.assert_array_equal(np.sort(p), np.arange(n))
    assert lev[0] == 0 and lev[-1] == n and np.all(np.diff(lev) > 0)
    assert np.all(np.diff(dom) >= 0) and np.all(np.isin(lev[1:-1], dom))
    # No edge joins two domains of one level.
    where = np.full(n, -1)
    for d, (first, last) in enumerate(zip(dom, dom[1:])):
        where[p[first:last]] = d
    level = np.empty(n, int)
    for i, (first, last) in enumerate(zip(lev, lev[1:])):
        level[p[first:last]] = i
    G = A.tocoo()
    same = (level[G.row] == level[G.col]) & (where[G.row] >= 0) & (where[G.col] >= 0)
    assert np.all(where[G.row[same]] == where[G.col[same]])
    for count in (1, 2, 3):
        threads(count)
        for x, y in zip(order(A, 4, k), (p, lev, dom)):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("name", ["fd3d", "fd2d", "shuffled", "irregular", "dense rows"])
@pytest.mark.parametrize("k", [4, 16])
def test_edge_cut_is_close_to_serial(name, k, two_threads):
    A = GRAPHS[name]()
    method = "recursive" if k < 8 else "kway"
    ours = np.mean([partition_edge_cut(A, labels(A, k, method, seed=s)) for s in range(5)])
    serial = np.mean([partition_edge_cut(A, kway_partition(A, k, method=method, seed=s)) for s in range(5)])
    assert ours <= 1.1 * serial


@pytest.mark.parametrize("method", ["kway", "recursive"])
@pytest.mark.parametrize("A, k", [
    (sparse.csr_matrix((0, 0)), 3), (sparse.csr_matrix((1, 1)), 3), (sparse.csr_matrix((50, 50)), 5),
    (sparse.eye(7, format="csr"), 10), (fd3d(5, 1), 2), (fd3d(5, 1), 2**35), (fd3d(12, 11, 10), 6),
    (fd3d(30, 30, 30), 27000), (fd3d(26, 26, 26), 5000),
], ids=["empty", "one", "edgeless", "k > n", "path", "huge k", "small", "k = n", "large k"])
def test_small_graphs_and_large_k_equal_serial(A, k, method, two_threads):
    np.testing.assert_array_equal(labels(A, k, method), kway_partition(A, k, method=method))


@pytest.mark.parametrize("nlev, k", [(1, 2), (2, 4), (4, 3), (3, 9)])
def test_small_order_equals_serial(nlev, k, two_threads):
    A = fd3d(17, 16, 15)
    p, lev, _, dom = multilevel_partition_kway(A, nlev, k, return_domains=True)
    for x, y in zip(order(A, nlev, k), (p, lev, dom)):
        np.testing.assert_array_equal(x, y)


def test_pattern_is_symmetrized(two_threads):
    A = fd3d(30, 30, 30)
    ref = labels(A, 4)
    np.testing.assert_array_equal(labels(sparse.triu(A), 4), ref)
    np.testing.assert_array_equal(labels(sparse.tril(A, -1), 4), ref)
    # Unsorted rows with repeated entries.
    B = A.tocoo()
    q = np.random.default_rng(1).permutation(2 * A.nnz)
    row, col = np.tile(B.row, 2)[q], np.tile(B.col, 2)[q]
    s = np.argsort(row, kind="stable")
    ptr = 2 * A.indptr
    C = sparse.csr_matrix((np.ones(2 * A.nnz), col[s], ptr), shape=A.shape)
    np.testing.assert_array_equal(labels(C, 4), ref)


@pytest.mark.parametrize("index", [np.int32, np.int64])
def test_rows_in_any_order(index, two_threads):
    def part(ptr, col, k):
        return parallel._runtime.kway_partition(np.array(ptr, index), np.array(col, index), len(ptr) - 1, k,
                                                1, 30.0, 10, 1, 0, False)

    np.testing.assert_array_equal(part([0, 0, 1, 3], [2, 1, 0], 2), part([0, 0, 1, 3], [2, 0, 1], 2))
    # A symmetric pattern with every row reversed.
    A = fd3d(30, 30, 30)
    backwards = np.concatenate([row[::-1] for row in np.split(A.indices, A.indptr[1:-1])])
    np.testing.assert_array_equal(part(A.indptr, backwards, 4), part(A.indptr, A.indices, 4))


def test_index_types_agree(two_threads):
    A = irregular()
    np.testing.assert_array_equal(labels(A, 5, index=np.int32), labels(A, 5, index=np.int64))


@pytest.mark.parametrize("options", [
    {"ufactor": 0.0}, {"ufactor": 1.0}, {"ufactor": 200.0}, {"niter": 1}, {"niter": 40},
    {"ncuts": 3}, {"seed": 2**64 - 1}, {"contig": True},
], ids=str)
def test_options(options, two_threads):
    A = fd3d(30, 30, 30)
    check(A, labels(A, 5, **options), 5, 1 + options.get("ufactor", 30.0) / 1000)


def test_more_cuts_are_not_worse(two_threads):
    A = GRAPHS["shuffled"]()
    assert partition_edge_cut(A, labels(A, 8, ncuts=4)) <= partition_edge_cut(A, labels(A, 8))


def test_contiguous_parts(two_threads):
    A = fd3d(200, 150)
    part = labels(A, 6, contig=True)
    for p in range(6):
        block = A[part == p][:, part == p]
        assert sparse.csgraph.connected_components(block)[0] == 1


@pytest.mark.parametrize("bad", [{"ufactor": -1.0}, {"niter": 0}, {"ncuts": 0}])
def test_bad_options(bad):
    with pytest.raises(ValueError):
        labels(fd3d(3, 3), 2, **bad)


def iterations(A, M):
    b = np.ones(A.shape[0], A.dtype)
    steps: list = []
    x, info = si.fgmres(A, b, M=M, tol=1e-8, maxiter=200, callback=steps.append)
    assert info == 0 and np.linalg.norm(b - A @ x) <= 1e-7 * np.linalg.norm(b)
    return len(steps)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_gemslr_solves_at_any_thread_count(dtype, threads):
    A = fd3d(28, 28, 28)
    if dtype == np.complex128:
        A = sparse.csr_matrix(A + .1j * sparse.eye(A.shape[0]))
    ref = si.GeMSLR(A, nlev=3, backend="cpp")
    limit = 1.25 * iterations(A, ref) + 2
    orders = []
    for count in (1, 2, 4):
        threads(count)
        M = parallel.GeMSLR(A, nlev=3)
        assert M.factor.partition == "kway"
        assert iterations(A, M) <= limit
        orders.append((M.factor.p, M.factor.lev_ptr))
    for p, lev in orders[1:]:
        np.testing.assert_array_equal(p, orders[0][0])
        np.testing.assert_array_equal(lev, orders[0][1])


def test_gemslr_accepts_the_serial_partition(two_threads):
    A = fd3d(26, 26, 26)
    ref = si.GeMSLR(A, backend="cpp")
    M = parallel.GeMSLR(A, ref.p, ref.lev_ptr)
    np.testing.assert_array_equal(M.factor.p, ref.p)
