"""Pivot replacement in ILU(0), modified ILU(0) and level-based ILU."""

import warnings

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from schurilu import backend, ilu0, iluk


LEVELS = [
    pytest.param(ilu0, False, id="ilu0"),
    pytest.param(ilu0, True, id="milu0"),
    pytest.param(iluk, False, id="iluk"),
    pytest.param(iluk, True, id="miluk"),
]


@pytest.mark.parametrize("factor, modified", LEVELS)
def test_cancelled_pivot_uses_original_row(factor, modified):
    # Elimination cancels row 1's diagonal. Its stored zero still contributes
    # to the original row length. Row 2 is empty, and row 3 belongs to S.
    A = csr_matrix(([2., 4., 1., 2., 0., 5.], [0, 1, 0, 1, 2, 3], [0, 2, 6, 6, 6]),
                   shape=(4, 4))
    with pytest.warns(RuntimeWarning, match="zero or tiny pivot") as caught:
        M = factor(A, nB=3, modified=modified)
    assert len(caught) == 1
    assert (M.n_pivot_replaced, M.first_pivot_replaced) == (2, 1)
    if factor is ilu0 and modified:
        assert M.D[1] == 1 / (5 * np.finfo(float).eps)
    else:
        assert M.D[1] == 1 / (1e-4 * (1 + 2 + 0 + 5) / 4)
        assert M.D[2] == 1


@pytest.mark.parametrize("factor, modified", LEVELS)
def test_pivot_threshold_is_strict_and_preserves_sign(factor, modified):
    eps = np.finfo(float).eps
    A = np.array([[-eps, 1.], [0., 2.]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = factor(A, modified=modified)
    assert (M.n_pivot_replaced, M.first_pivot_replaced) == (0, -1)
    assert M.D[0] == -1 / eps
    A[0, 0] = -eps / 4
    with pytest.warns(RuntimeWarning, match="zero or tiny pivot"):
        M = factor(A, modified=modified)
    size = eps if factor is ilu0 and modified else 1e-4 / 2
    assert M.D[0] == -1 / size


@pytest.mark.parametrize("factor, modified", LEVELS)
@pytest.mark.parametrize("dtype, entry", [(np.complex64, 1 + 17j), (np.complex128, 1 + 5j)])
def test_complex_pivots_use_hypot_and_keep_phase(factor, modified, dtype, entry):
    # For these entries vectorized complex abs can differ by one bit from hypot.
    A = np.array([[(-3 + 4j) * 2.**-75, entry, 0], [0, 0, entry], [0, 0, 1]], dtype=dtype)
    eps = np.finfo(dtype).eps
    mag = np.hypot(A[0, 1].real, A[0, 1].imag)
    size = eps * mag if factor is ilu0 and modified else (1e-4 / 2) * mag
    with pytest.warns(RuntimeWarning, match="zero or tiny pivot"):
        M = factor(A, modified=modified)
    assert (M.n_pivot_replaced, M.first_pivot_replaced) == (2, 0)
    np.testing.assert_allclose(1 / M.D[0], (-0.6 + 0.8j) * size, rtol=5 * eps)
    assert M.D[1].real > 0 and M.D[1].imag == 0

    if backend.compiled_available():
        other = "python" if backend.get_backend() == "cpp" else "cpp"
        with backend.use_backend(other), pytest.warns(RuntimeWarning, match="zero or tiny pivot"):
            other_M = factor(A, modified=modified)
        assert M.D.tobytes() == other_M.D.tobytes()
        assert (other_M.n_pivot_replaced, other_M.first_pivot_replaced) == (2, 0)


def test_ilu0_long_upper_row_search_and_schur_block():
    # The C++ search path updates one matching diagonal per row of B and S.
    n, nB = 32, 12
    A = np.diag(np.arange(1., n + 1))
    A[0, :] = np.arange(1., n + 1)
    A[:, 0] = 1.
    with pytest.warns(RuntimeWarning, match="zero or tiny pivot") as caught:
        M = ilu0(A, nB=nB)
    assert len(caught) == 1
    assert (M.n_pivot_replaced, M.first_pivot_replaced) == (nB - 1, 1)
    np.testing.assert_array_equal(M.D[1:nB], 1 / (1e-4 * ((A[0, 1:nB] + 1) / 2)))
    np.testing.assert_array_equal(M.S.diagonal(), np.zeros(n - nB))
