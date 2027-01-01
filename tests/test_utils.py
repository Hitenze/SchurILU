import numpy as np
import pytest

from schurilu.utils import fd3d


class TestFD3DStructure:

    def test_1d_laplacian_structure(self):
        A = fd3d(5, 1, 1)
        A_dense = A.toarray()

        assert A.shape == (5, 5)

        np.testing.assert_array_equal(np.diag(A_dense), [2, 2, 2, 2, 2])

        np.testing.assert_array_equal(np.diag(A_dense, 1), [-1, -1, -1, -1])
        np.testing.assert_array_equal(np.diag(A_dense, -1), [-1, -1, -1, -1])

        assert A.nnz == 5 + 4 + 4

    def test_2d_laplacian_structure(self):
        nx, ny = 4, 4
        A = fd3d(nx, ny, 1)
        A_dense = A.toarray()
        n = nx * ny

        assert A.shape == (n, n)

        np.testing.assert_array_equal(np.diag(A_dense), 4 * np.ones(n))

        for i in range(n - 1):
            if (i + 1) % nx != 0:
                assert A_dense[i, i + 1] == -1
                assert A_dense[i + 1, i] == -1

        for i in range(n - nx):
            assert A_dense[i, i + nx] == -1
            assert A_dense[i + nx, i] == -1

    def test_3d_laplacian_structure(self):
        nx, ny, nz = 3, 3, 3
        A = fd3d(nx, ny, nz)
        A_dense = A.toarray()
        n = nx * ny * nz

        assert A.shape == (n, n)

        np.testing.assert_array_equal(np.diag(A_dense), 6 * np.ones(n))

        interior_idx = 1 + 1 * nx + 1 * nx * ny
        row = A_dense[interior_idx, :]
        assert row[interior_idx] == 6
        assert row[interior_idx - 1] == -1
        assert row[interior_idx + 1] == -1
        assert row[interior_idx - nx] == -1
        assert row[interior_idx + nx] == -1
        assert row[interior_idx - nx * ny] == -1
        assert row[interior_idx + nx * ny] == -1
        assert np.count_nonzero(row) == 7

    def test_1d_eigenvalues(self):
        n = 10
        A = fd3d(n, 1, 1)
        eigs = np.linalg.eigvalsh(A.toarray())

        expected = [2 - 2 * np.cos(k * np.pi / (n + 1)) for k in range(1, n + 1)]

        np.testing.assert_allclose(sorted(eigs), sorted(expected), rtol=1e-10)


class TestFD3DProperties:

    def test_symmetric(self):
        for args in [(5, 1, 1), (5, 5, 1), (4, 4, 4)]:
            A = fd3d(*args)
            diff = A - A.T
            assert diff.nnz == 0 or np.abs(diff.data).max() < 1e-14

    def test_positive_definite(self):
        A = fd3d(5, 5, 5)
        eigs = np.linalg.eigvalsh(A.toarray())
        assert np.all(eigs > 0)

    def test_shift_reduces_eigenvalues(self):
        A0 = fd3d(5, 5, 1, shift=0.0)
        A1 = fd3d(5, 5, 1, shift=1.0)

        eigs0 = np.linalg.eigvalsh(A0.toarray())
        eigs1 = np.linalg.eigvalsh(A1.toarray())

        np.testing.assert_allclose(eigs1, eigs0 - 1.0, rtol=1e-10)

    def test_dtype_float32(self):
        A = fd3d(5, 5, 1, dtype=np.float32)
        assert A.dtype == np.float32

    def test_dtype_float64(self):
        A = fd3d(5, 5, 1)
        assert A.dtype == np.float64

    def test_csr_format(self):
        A = fd3d(5, 5, 5)
        assert A.format == 'csr'


class TestFD3DEdgeCases:

    def test_1x1x1(self):
        A = fd3d(1, 1, 1)
        assert A.shape == (1, 1)
        assert A[0, 0] == 2

    def test_ny1_nz_gt_1_raises(self):
        with pytest.raises(ValueError, match="ny must be > 1"):
            fd3d(5, 1, 5)

    def test_large_shift_indefinite(self):
        A = fd3d(5, 5, 1, shift=10.0)
        eigs = np.linalg.eigvalsh(A.toarray())
        assert np.min(eigs) < 0


def test_csr_conversion_preserves_sparse_family():
    from scipy import sparse
    from schurilu.utils import ensure_csr

    csc = getattr(sparse, "csc_array", sparse.csc_matrix)
    A = csc([[1., 1.], [0., 1.]])
    B = ensure_csr(A)
    assert type(B) is type(A.tocsr())
    assert ensure_csr(B) is B


def test_shift_preserves_real_precision():
    A = fd3d(3, 3, shift=np.float64(.5), dtype=np.float32)
    assert A.dtype == np.float32
    np.testing.assert_array_equal(A.diagonal(), np.full(9, 3.5))


@pytest.mark.parametrize("storage", ["csr", "csc"])
def test_stale_canonical_flag(storage):
    from scipy import sparse

    from schurilu import ilu0
    from schurilu.utils import ensure_csr

    constructor = sparse.csr_matrix if storage == "csr" else sparse.csc_matrix
    data = np.array([3, 100, 100, 2], dtype=np.int8)
    A = constructor((data, [1, 0, 0, 1], [0, 3, 4]), shape=(2, 2))
    A.has_sorted_indices = True
    A.has_canonical_format = True
    expected = np.array([[200., 3.], [0., 2.]])
    if storage == "csc":
        expected = expected.T
    B = ensure_csr(A)
    np.testing.assert_array_equal(B.toarray(), expected)
    np.testing.assert_array_equal(ilu0(A)(expected @ [1., 2.]), [1., 2.])
    np.testing.assert_array_equal(A.indices, [1, 0, 0, 1])
    np.testing.assert_array_equal(A.data, [3, 100, 100, 2])
