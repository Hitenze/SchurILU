"""
Tests for the METIS-style k-way partitioner (schurilu.reordering.kway).

What is checked:
- small graphs whose best partition is known by hand;
- invariants on every result: each vertex in exactly one part 0..k-1, the
  balance bound, the same result for the same seed, int32 and int64 input;
- the multilevel GeMSLR ordering: permutation, level pointers, the separator
  property (an interior vertex of a level only touches vertices of its own part
  or of later levels);
- GeMSLR still converges with the new ordering;
- argument checking.
"""

import numpy as np
import pytest
from scipy.sparse import block_diag, csr_matrix, diags, eye, kron, random as sprandom

from schurilu.reordering.kway import (
    kway_available,
    kway_partition,
    multilevel_partition_kway,
    partition_edge_cut,
)
from tests.conftest import fd3d

pytestmark = pytest.mark.skipif(not kway_available(), reason="compiled k-way partitioner not built")

METHODS = ["kway", "recursive"]


def path_graph(n):
    return diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1], shape=(n, n), format="csr")


def lap2d(m):
    T = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    I = eye(m)
    return (kron(I, T) + kron(T, I)).tocsr()


def sym_graph(A):
    A = csr_matrix(A)
    P = csr_matrix((np.ones(A.nnz), A.indices, A.indptr), shape=A.shape)
    S = (P + P.T).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    return S


def check_partition(A, part, k, ub):
    n = A.shape[0]
    assert part.shape == (n,)
    assert part.dtype == np.int64
    assert part.min(initial=0) >= 0 and part.max(initial=0) < k
    counts = np.bincount(part, minlength=k)
    assert counts.sum() == n
    if n >= k:
        assert counts.max() <= np.ceil(ub * n / k) + 1e-9, (counts, ub)


# ---------------------------------------------------------------------------
# Small graphs with known answers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_path_two_parts(method):
    A = path_graph(100)
    part = kway_partition(A, 2, method=method)
    check_partition(A, part, 2, 1.03)
    # The best bisection of a path cuts exactly one edge.
    assert partition_edge_cut(A, part) == 1


@pytest.mark.parametrize("method", METHODS)
def test_path_k_parts(method):
    A = path_graph(120)
    for k in (3, 4, 6):
        part = kway_partition(A, k, method=method, ufactor=30)
        check_partition(A, part, k, 1.03 if method == "kway" else 1.03 ** np.ceil(np.log2(k)))
        assert partition_edge_cut(A, part) == k - 1


@pytest.mark.parametrize("method", METHODS)
def test_two_cliques_joined_by_one_edge(method):
    C = np.ones((10, 10)) - np.eye(10)
    A = block_diag([csr_matrix(C), csr_matrix(C)]).tolil()
    A[9, 10] = A[10, 9] = 1
    part = kway_partition(A.tocsr(), 2, method=method)
    assert partition_edge_cut(A, part) == 1
    assert len(set(part[:10])) == 1 and len(set(part[10:])) == 1


@pytest.mark.parametrize("method", METHODS)
def test_grid_two_parts_is_a_straight_cut(method):
    # 16 x 16 grid: a straight cut has 16 edges, nothing better exists.
    # A single run is a heuristic (METIS misses it too on some seeds), so
    # take the best of four runs.
    A = lap2d(16)
    part = kway_partition(A, 2, method=method, ncuts=4)
    check_partition(A, part, 2, 1.03)
    assert partition_edge_cut(A, part) == 16


@pytest.mark.parametrize("method", METHODS)
def test_disconnected_components(method):
    # Four disjoint 5x5 grids into four parts: no edge needs to be cut.
    G = lap2d(5)
    A = block_diag([G, G, G, G]).tocsr()
    part = kway_partition(A, 4, method=method)
    check_partition(A, part, 4, 1.03)
    assert partition_edge_cut(A, part) == 0


@pytest.mark.parametrize("method", METHODS)
def test_isolated_vertices(method):
    A = csr_matrix((50, 50))
    part = kway_partition(A, 5, method=method)
    check_partition(A, part, 5, 1.03)
    assert np.all(np.bincount(part, minlength=5) == 10)


@pytest.mark.parametrize("method", METHODS)
def test_k_one_and_k_greater_than_n(method):
    A = path_graph(7)
    assert np.all(kway_partition(A, 1, method=method) == 0)
    part = kway_partition(A, 10, method=method)
    assert part.min() >= 0 and part.max() < 10
    assert np.bincount(part).max() == 1  # every vertex alone


def test_empty_and_single_vertex():
    assert kway_partition(csr_matrix((0, 0)), 3).shape == (0,)
    p1 = kway_partition(csr_matrix((1, 1)), 3)
    assert p1.shape == (1,) and 0 <= p1[0] < 3


def test_very_large_k_does_not_require_k_sized_arrays():
    np.testing.assert_array_equal(kway_partition(path_graph(4), 2**35), np.arange(4))


def test_refinement_keeps_singleton_parts():
    labels = kway_partition(path_graph(4), 3, method="kway")
    np.testing.assert_array_equal(np.sort(np.bincount(labels)), [1, 1, 2])


def test_noncanonical_pattern_keeps_input_intact():
    A = csr_matrix(([4., 2., 3., 5.], [0, 1, 1, 1], [0, 3, 4]), shape=(2, 2))
    kway_partition(A, 2)
    np.testing.assert_array_equal(A.indptr, [0, 3, 4])
    np.testing.assert_array_equal(A.indices, [0, 1, 1, 1])
    np.testing.assert_array_equal(A.data, [4., 2., 3., 5.])


# ---------------------------------------------------------------------------
# Invariants on larger graphs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [2, 3, 4, 7, 8, 16])
def test_balance_and_coverage(method, k):
    A = fd3d(14, 13, 12)
    part = kway_partition(A, k, method=method)
    ub = 1.03 if method == "kway" else 1.03 ** np.ceil(np.log2(k))
    check_partition(A, part, k, ub)
    assert np.all(np.bincount(part, minlength=k) > 0)


@pytest.mark.parametrize("method", METHODS)
def test_ufactor_is_respected(method):
    A = lap2d(40)
    for uf in (1, 10, 100):
        part = kway_partition(A, 4, method=method, ufactor=uf)
        ub = 1 + uf / 1000
        check_partition(A, part, 4, ub if method == "kway" else ub ** 2)


@pytest.mark.parametrize("method", METHODS)
def test_deterministic_for_a_seed(method):
    A = fd3d(10, 10, 10)
    p1 = kway_partition(A, 8, method=method, seed=3)
    p2 = kway_partition(A, 8, method=method, seed=3)
    np.testing.assert_array_equal(p1, p2)


def test_int64_indices_and_values_ignored():
    A = fd3d(9, 9, 9)
    B = csr_matrix(A)
    B.indptr = B.indptr.astype(np.int64)
    B.indices = B.indices.astype(np.int64)
    C = csr_matrix(A, dtype=np.complex128) * (1 + 2j)
    p = kway_partition(A, 4)
    np.testing.assert_array_equal(p, kway_partition(B, 4))
    np.testing.assert_array_equal(p, kway_partition(C, 4))


def test_nonsymmetric_pattern_is_symmetrized():
    # Upper triangle only: the graph is still the full path.
    A = diags([np.ones(59)], [1], shape=(60, 60), format="csr")
    part = kway_partition(A, 2)
    assert partition_edge_cut(A, part) == 1
    np.testing.assert_array_equal(part, kway_partition(A.T.tocsr(), 2))


def test_dense_input():
    A = lap2d(6).toarray()
    part = kway_partition(A, 2)
    assert partition_edge_cut(A, part) == 6


def test_contig_makes_parts_connected():
    from scipy.sparse.csgraph import connected_components

    A = sym_graph(sprandom(400, 400, density=0.01, random_state=1) + lap2d(20))
    part = kway_partition(A, 6, method="kway", contig=True)
    check_partition(A, part, 6, 1.03 * 1.03)
    for q in range(6):
        idx = np.flatnonzero(part == q)
        ncomp, _ = connected_components(A[idx][:, idx], directed=False)
        assert ncomp == 1


def test_edge_cut_helper():
    A = path_graph(5)
    assert partition_edge_cut(A, [0, 0, 1, 1, 0]) == 2
    assert partition_edge_cut(A, [0, 0, 0, 0, 0]) == 0


# ---------------------------------------------------------------------------
# Multilevel ordering for GeMSLR
# ---------------------------------------------------------------------------


def check_ordering(A, p, lev_ptr, nlev, dom_ptr=None, k=None):
    n = A.shape[0]
    assert np.array_equal(np.sort(p), np.arange(n))
    assert lev_ptr[0] == 0 and lev_ptr[-1] == n
    assert len(lev_ptr) == nlev + 1
    assert np.all(np.diff(lev_ptr) > 0), "empty level"
    S = sym_graph(A)
    level = np.empty(n, dtype=np.int64)
    for l in range(nlev):
        level[p[lev_ptr[l]:lev_ptr[l + 1]]] = l
    dom = np.full(n, -1, dtype=np.int64)
    if dom_ptr is not None:
        assert len(dom_ptr) == (nlev - 1) * k + 1
        for l in range(nlev - 1):
            for j in range(k):
                a, b = dom_ptr[l * k + j], dom_ptr[l * k + j + 1]
                dom[p[a:b]] = j
            assert dom_ptr[l * k] == lev_ptr[l] and dom_ptr[(l + 1) * k] == lev_ptr[l + 1]
    if dom_ptr is not None:
        # Separator property: inside a level (other than the last) edges only
        # join vertices of the same part, so each level's block is block
        # diagonal. Edges to other levels are the coupling GeMSLR expects.
        rows, cols = S.nonzero()
        same = (level[rows] == level[cols]) & (level[rows] < nlev - 1)
        assert np.all(dom[rows[same]] == dom[cols[same]])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("nlev,k", [(2, 4), (3, 4), (4, 2), (3, 5), (3, 8)])
def test_multilevel_ordering_invariants(method, nlev, k):
    A = fd3d(16, 15, 14)
    p, lev_ptr, nl, dom_ptr = multilevel_partition_kway(
        A, nlev=nlev, k=k, method=method, return_domains=True
    )
    assert 1 <= nl <= nlev
    check_ordering(A, p, lev_ptr, nl, dom_ptr, k)


def test_multilevel_permuted_matrix_is_block_diagonal_per_level():
    A = fd3d(12, 12, 12)
    k = 4
    p, lev_ptr, nl, dom_ptr = multilevel_partition_kway(A, nlev=3, k=k, return_domains=True)
    Ap = csr_matrix(A)[p][:, p]
    for l in range(nl - 1):
        a, b = lev_ptr[l], lev_ptr[l + 1]
        B = Ap[a:b, a:b].tocoo()
        blk = np.searchsorted(dom_ptr[l * k:(l + 1) * k + 1], np.arange(a, b), side="right")
        assert np.all(blk[B.row] == blk[B.col])


def test_multilevel_small_and_stopping():
    A = path_graph(10)
    p, lev_ptr, nl = multilevel_partition_kway(A, nlev=5, k=4, minsep=4)
    check_ordering(A, p, lev_ptr, nl)
    assert lev_ptr[-1] == 10
    # Nothing to split: a single level.
    p, lev_ptr, nl = multilevel_partition_kway(A, nlev=1, k=4)
    assert nl == 1 and np.array_equal(p, np.arange(10))


def test_no_domain_pointers_for_last_level_without_separator():
    A = eye(20, format="csr")
    p, levels, nlev, dom_ptr = multilevel_partition_kway(A, k=3, return_domains=True)
    assert nlev == 1
    check_ordering(A, p, levels, nlev, dom_ptr, k=3)


def test_multilevel_deterministic():
    A = fd3d(10, 10, 10)
    r1 = multilevel_partition_kway(A, nlev=3, k=4, seed=7)
    r2 = multilevel_partition_kway(A, nlev=3, k=4, seed=7)
    np.testing.assert_array_equal(r1[0], r2[0])
    np.testing.assert_array_equal(r1[1], r2[1])


def test_gemslr_with_kway_ordering_converges():
    from schurilu import GeMSLR, fgmres

    A = fd3d(16, 16, 16).tocsr()
    b = A @ np.ones(A.shape[0])
    p, lev_ptr, _ = multilevel_partition_kway(A, nlev=3, k=4)
    M = GeMSLR(A, p=p, lev_ptr=lev_ptr, droptol=1e-2, rank_k=5)
    out = fgmres(A, b, M=M, tol=1e-8, maxiter=200)
    x = out[0]
    assert np.linalg.norm(b - A @ x) <= 1e-6 * np.linalg.norm(b)


# ---------------------------------------------------------------------------
# Argument checking
# ---------------------------------------------------------------------------


def test_bad_arguments():
    A = path_graph(10)
    with pytest.raises(ValueError):
        kway_partition(A, 0)
    with pytest.raises(TypeError):
        kway_partition(A, 2.5)
    with pytest.raises(ValueError):
        kway_partition(A, 2, method="spectral")
    with pytest.raises(ValueError):
        kway_partition(A, 2, ufactor=-1)
    with pytest.raises(ValueError):
        kway_partition(A, 2, ufactor=np.nan)
    with pytest.raises(ValueError):
        kway_partition(A, 2, niter=0)
    with pytest.raises(ValueError):
        kway_partition(A, 2, ncuts=0)
    with pytest.raises(ValueError):
        kway_partition(A, 2, seed=-1)
    with pytest.raises(ValueError):
        kway_partition(csr_matrix((3, 4)), 2)
    with pytest.raises(ValueError, match="Inf"):
        kway_partition(np.diag([1.0, np.inf]), 2)
    with pytest.raises(ValueError, match="label"):
        partition_edge_cut(A, [[0, 1]])
    with pytest.raises(ValueError):
        multilevel_partition_kway(A, nlev=0)
    with pytest.raises(ValueError):
        multilevel_partition_kway(A, k=1)


# ---------------------------------------------------------------------------
# GeMSLR default partitioner
# ---------------------------------------------------------------------------


def test_gemslr_default_partition_is_kway():
    from schurilu import GeMSLR

    A = fd3d(10, 10, 10).tocsr()
    M = GeMSLR(A, rank_k=2)
    assert M.partition == "kway"
    p, lev_ptr, nl = multilevel_partition_kway(A, nlev=2, k=4, minsep=16)
    np.testing.assert_array_equal(M.p, p)
    np.testing.assert_array_equal(M.lev_ptr, lev_ptr)


def test_gemslr_kway_with_k_not_power_of_two():
    from schurilu import GeMSLR, fgmres

    A = fd3d(12, 12, 12).tocsr()
    b = A @ np.ones(A.shape[0])
    M = GeMSLR(A, nlev=3, k=6, rank_k=4, partition="kway")
    x, _ = fgmres(A, b, M=M, tol=1e-8, maxiter=200)
    assert np.linalg.norm(b - A @ x) <= 1e-6 * np.linalg.norm(b)
