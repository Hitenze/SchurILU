"""readonly=False plans, and the plans built from them, keep the factors they started with."""

import numpy as np
import pytest

from schurilu import parallel
from schurilu.utils import fd3d


def test_with_schur_solver_uses_the_plan_copy():
    A = fd3d(12, 12, 12)
    nB = A.shape[0] - 200
    b = np.cos(np.arange(A.shape[0]))
    reference = parallel.ilut(A, nB=nB)
    schur = parallel.ilut(reference.factor.S)
    expected = reference.with_schur_solver(schur)(b)
    M = parallel.ilut(A, nB=nB, readonly=False)
    for name in ("D", "L", "U", "E", "F"):
        values = getattr(M.factor, name)
        (values.data if hasattr(values, "data") and not isinstance(values, np.ndarray)
         else values)[...] *= 2
    np.testing.assert_array_equal(M.with_schur_solver(schur)(b), expected)


@pytest.mark.parametrize("name", ["ilu0", "iluk", "ilut"])
def test_duplicates_overflow_after_summing(name):
    from scipy import sparse

    A = sparse.coo_matrix(([1e100, 1.0, 1.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
    with pytest.raises(ValueError, match="infs or NaNs after conversion to float32"):
        getattr(parallel, name)(A, dtype=np.float32)
