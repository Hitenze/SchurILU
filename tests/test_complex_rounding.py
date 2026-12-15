import numpy as np
import pytest

from schurilu import backend, ilu0


@pytest.mark.skipif(not backend.compiled_available(), reason="requires compiled factors")
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_scalar_rounding(dtype):
    z = dtype(.1 + .1j)
    A = np.array([[1, 0], [z, 1]], dtype=dtype)
    M = ilu0(A, backend="cpp")
    np.testing.assert_array_equal(M.solve(np.array([z, 0], dtype=dtype)), [z, -(z * z)])

    pivot = dtype(1 + .86j)
    M = ilu0(np.array([[pivot]]), backend="cpp")
    assert M.D[0] == dtype(1) / pivot
