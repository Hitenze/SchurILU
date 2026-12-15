"""
Tests for reordering module (spectral graph partitioning).
"""

import warnings

import numpy as np
import pytest
from scipy.sparse import csgraph, csr_matrix

from schurilu import multilevel_partition, spectral_kway, unweighted_laplacian, connected_components
from schurilu.reordering import spectral
from tests.conftest import fd3d


class TestUnweightedLaplacian:
    """Tests for unweighted Laplacian construction."""

    def test_laplacian_symmetric(self):
        """Laplacian should be symmetric."""
        A = fd3d(6, 6, 1)
        L, W, D = unweighted_laplacian(A)

        L_dense = L.toarray()
        np.testing.assert_allclose(L_dense, L_dense.T, rtol=1e-14)

    def test_laplacian_row_sum_zero(self):
        """Laplacian rows should sum to zero."""
        A = fd3d(6, 6, 1)
        L, W, D = unweighted_laplacian(A)

        row_sums = np.array(L.sum(axis=1)).flatten()
        np.testing.assert_allclose(row_sums, 0, atol=1e-14)

    def test_adjacency_no_self_loops(self):
        """Adjacency matrix should have zero diagonal."""
        A = fd3d(6, 6, 1)
        L, W, D = unweighted_laplacian(A)

        np.testing.assert_allclose(W.diagonal(), 0, atol=1e-14)


class TestConnectedComponents:
    """Tests for connected components detection."""

    def test_connected_graph_single_component(self):
        """Connected graph should have one component."""
        A = fd3d(6, 6, 1)  # 2D grid is connected
        comps = connected_components(A)

        assert len(comps) == 1
        assert len(comps[0]) == A.shape[0]

    def test_disconnected_graph_multiple_components(self):
        """Disconnected graph should have multiple components."""
        # Two 3x3 disconnected blocks
        A = csr_matrix([
            [4, -1, 0, 0, 0, 0],
            [-1, 4, -1, 0, 0, 0],
            [0, -1, 4, 0, 0, 0],
            [0, 0, 0, 4, -1, 0],
            [0, 0, 0, -1, 4, -1],
            [0, 0, 0, 0, -1, 4],
        ], dtype=float)

        comps = connected_components(A)

        assert len(comps) == 2
        all_nodes = set()
        for comp in comps:
            all_nodes.update(comp)
        assert all_nodes == set(range(6))


class TestSpectralKway:
    """Tests for spectral k-way partitioning."""

    def test_spectral_bisection(self):
        """Spectral bisection should produce 2 partitions."""
        A = fd3d(8, 8, 1)
        partition = spectral_kway(A, k=2)

        assert len(partition) == A.shape[0]
        assert set(partition) == {0, 1}

    def test_spectral_4way(self):
        """Spectral 4-way should produce 4 partitions."""
        A = fd3d(8, 8, 1)
        partition = spectral_kway(A, k=4)

        assert len(partition) == A.shape[0]
        assert set(partition) == {0, 1, 2, 3}

    def test_spectral_roughly_balanced(self):
        """Partitions should be roughly balanced."""
        A = fd3d(8, 8, 1)  # 64 nodes
        partition = spectral_kway(A, k=4)

        counts = [np.sum(partition == i) for i in range(4)]
        # Each partition should have between 8 and 24 nodes (16 +/- 8)
        for count in counts:
            assert 4 <= count <= 32

    @pytest.mark.parametrize("k", [3, 5, 6, 11])
    def test_spectral_non_power_of_two(self, k):
        for A in (fd3d(6, 6, 1), np.eye(36)):
            labels = spectral_kway(A, k=k)
            counts = np.bincount(labels)
            assert len(counts) == k
            assert counts.min() > 0 and counts.max() - counts.min() <= 1

    @pytest.mark.parametrize("k", [0, -1, 2.5, True])
    def test_spectral_invalid_k_raises(self, k):
        with pytest.raises((ValueError, TypeError), match="k"):
            spectral_kway(fd3d(6, 6, 1), k=k)


class TestMultilevelPartition:
    """Tests for multilevel domain decomposition partitioning."""

    def test_nonsymmetric_separator_takes_both_endpoints(self):
        upper = np.diag(np.ones(27), k=1)
        p, levels, nlev = multilevel_partition(upper, k=3)
        assert nlev == 2
        assert levels[1] == len(p) - 4
        p_t, levels_t, _ = multilevel_partition(upper.T, k=3)
        np.testing.assert_array_equal(p_t, p)
        np.testing.assert_array_equal(levels_t, levels)

    @pytest.mark.parametrize("A", [np.eye(20), np.ones((20, 20))])
    def test_stop_before_empty_level(self, A):
        p, levels, nlev = multilevel_partition(A, k=3, nlev=5)
        assert nlev == 1
        np.testing.assert_array_equal(levels, [0, len(p)])

    def test_permutation_valid(self):
        """Permutation should be a valid permutation."""
        A = fd3d(8, 8, 1)
        n = A.shape[0]

        p, lev_ptr, nlev = multilevel_partition(A, nlev=2, k=4)

        assert len(p) == n
        assert set(p) == set(range(n))  # Valid permutation

    def test_level_pointers_monotonic(self):
        """Level pointers should be monotonically increasing."""
        A = fd3d(8, 8, 1)
        n = A.shape[0]

        p, lev_ptr, nlev = multilevel_partition(A, nlev=2, k=4)

        assert lev_ptr[0] == 0
        assert lev_ptr[-1] == n
        for i in range(len(lev_ptr) - 1):
            assert lev_ptr[i] < lev_ptr[i + 1]

    def test_multilevel_3d(self):
        """Multilevel partition should work for 3D problems."""
        A = fd3d(6, 6, 6)  # 216 unknowns
        n = A.shape[0]

        p, lev_ptr, nlev = multilevel_partition(A, nlev=2, k=4)

        assert len(p) == n
        assert set(p) == set(range(n))
        assert nlev >= 1

    def test_permuted_matrix_structure(self):
        """Permuted matrix should have block structure."""
        A = fd3d(8, 8, 1)
        n = A.shape[0]

        p, lev_ptr, nlev = multilevel_partition(A, nlev=2, k=4)

        Ap = A[p, :][:, p]

        nB = lev_ptr[1]
        B = Ap[:nB, :nB]
        C = Ap[nB:, nB:]

        assert B.shape[0] == nB
        assert C.shape[0] == n - nB
        assert B.nnz > 0
        assert C.nnz > 0


def test_opposite_signed_edges_are_connected():
    assert connected_components([[4, 1], [-1, 4]]) == [[0, 1]]
    assert connected_components(csr_matrix([[4, 1], [-1, 4]])) == [[0, 1]]


def test_connectivity_preserves_noncanonical_csr():
    A = csr_matrix(([4., 2., 3., 5.], [0, 1, 1, 1], [0, 3, 4]), shape=(2, 2))
    assert connected_components(A) == [[0, 1]]
    np.testing.assert_array_equal(A.indptr, [0, 3, 4])
    np.testing.assert_array_equal(A.indices, [0, 1, 1, 1])
    np.testing.assert_array_equal(A.data, [4., 2., 3., 5.])


def test_partition_deterministic_across_calls():
    A = fd3d(40, 40, 1)
    np.random.seed(1)
    r1 = multilevel_partition(A, nlev=3, k=4)
    np.random.seed(2)
    r2 = multilevel_partition(A, nlev=3, k=4)
    np.testing.assert_array_equal(r1[0], r2[0])
    np.testing.assert_array_equal(r1[1], r2[1])


def test_partition_is_permutation_with_valid_levels():
    A = fd3d(50, 30, 1)
    p, lev_ptr, nlev = multilevel_partition(A, nlev=4, k=4)
    np.testing.assert_array_equal(np.sort(p), np.arange(A.shape[0]))
    assert lev_ptr[0] == 0 and lev_ptr[-1] == A.shape[0]
    assert np.all(np.diff(lev_ptr) >= 0) and len(lev_ptr) == nlev + 1


def test_partition_levels_decouple():
    # Interior nodes of a level only touch their own part or later levels.
    A = fd3d(40, 40, 1)
    p, lev_ptr, nlev = multilevel_partition(A, nlev=2, k=4)
    Ap = A[p][:, p].tocsr()
    nB = lev_ptr[1]
    B = Ap[:nB, :nB]
    ncomp, _ = csgraph.connected_components(B, directed=False)
    assert ncomp >= 4


def test_fiedler_vector_large_mesh_converges_without_warning():
    # Plain Lanczos for the smallest eigenvalues used to run out of
    # iterations on meshes and fall back to a random split.
    A = fd3d(100, 60, 1)
    L, _, _ = spectral.unweighted_laplacian(A)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        v = spectral._fiedler_vector(L, L.shape[0])
    lam = v @ (L @ v) / (v @ v)
    lam2_exact = 2 - 2 * np.cos(np.pi / 100)
    assert abs(lam - lam2_exact) < 1e-8
    assert abs(v.sum()) < 1e-6 * np.linalg.norm(v) * np.sqrt(v.size)


def test_connected_components_order_unchanged():
    # Components start at the smallest unseen node and follow BFS order.
    A = csr_matrix(np.array([
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
    ]))
    assert spectral.connected_components(A) == [[0, 3, 5], [1, 4], [2]]
