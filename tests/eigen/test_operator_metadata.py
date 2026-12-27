# SPDX-License-Identifier: LGPL-2.1-only

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen


class Diagonal:
    """A duck-typed operator with explicit precision and symmetry metadata."""

    shape = (10, 10)
    dtype = np.dtype(float)
    is_symmetric = True

    def __matmul__(self, x):
        return np.arange(10.) * x


def test_matmul_only_metadata_and_shape():
    A = Diagonal()
    r = eigen.solve(A, (2., 6.), method="PLanR", dos_deg=6, dos_nvec=2)
    np.testing.assert_allclose(r.eigenvalues, np.arange(2., 7.))
    r = eigen.near(A, 2, 3.3, solve_shift=lambda z, x: x / (np.arange(10.) - z))
    np.testing.assert_allclose(r.eigenvalues, [3., 4.])
    A.is_symmetric = False
    for driver in (eigen.spectrum_bounds, eigen.spectral_density, eigen.evsl):
        with pytest.raises(ValueError, match="is_symmetric=False"):
            driver(A)


def test_vector_only_matmul_on_block_searches():
    # Diagonal.__matmul__ uses a vector product. Passing even one column
    # as a matrix would broadcast the result to a 10-by-10 array.
    A = Diagonal()
    A.H = A
    right = eigen.eigs(A, 2, left=True)
    assert right.converged and max(right.left_residuals) < 1.e-8
    np.testing.assert_allclose(right.eigenvalues, [9., 8.])
    smallest = eigen.extreme(A, 2, method="lobpcg")
    assert smallest.converged
    np.testing.assert_allclose(smallest.eigenvalues, [0., 1.], atol=1.e-10)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_require_double_products_before_probing(dtype):
    problem = dict(hermitian=dtype is np.complex64)

    def forbidden(x):
        raise AssertionError("metadata checks must precede product calls")

    A = LinearOperator((10, 10), matvec=forbidden, dtype=dtype)
    with pytest.raises(TypeError, match="float64 or complex128"):
        eigen.solve(A, (1., 5.), **problem)
    with pytest.raises(TypeError, match="float64 or complex128"):
        eigen.near(A, 2, 1.1, **problem)
    with pytest.raises(TypeError, match="float64 or complex128"):
        eigen.spectral_density(np.eye(10), M=A, **problem)

    # A stored low precision matrix can be promoted before multiplying.
    matrix = sp.diags(np.arange(10, dtype=dtype), format="csr")
    r = eigen.solve(matrix, (1., 5.), dos_nvec=2, dos_deg=6, **problem)
    np.testing.assert_allclose(r.eigenvalues, np.arange(1., 6.))
    assert r.eigenvectors.dtype == (np.complex128 if problem["hermitian"] else np.float64)


def test_complex_hermitian_and_transpose_symmetry_are_distinct():
    A = LinearOperator((10, 10), matvec=lambda x: x, dtype=complex)
    A.is_symmetric = False
    A.is_hermitian = True
    lo, hi = eigen.spectrum_bounds(A, hermitian=True)
    np.testing.assert_allclose([lo, hi], [1., 1.])
    A.is_hermitian = False
    with pytest.raises(ValueError, match="is_hermitian=False"):
        eigen.near(A, 2, 1.5, hermitian=True)
