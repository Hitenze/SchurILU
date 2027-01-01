"""readonly=False plans, and the plans built from them, keep the factors they started with."""

import numpy as np
import pytest
import torch

import schurilu as si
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


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("ordering", ["wavefront", "multicolor", "nd"])
@pytest.mark.parametrize("name", ["ilu0", "iluk", "ilut"])
def test_duplicates_are_summed_in_double_precision(name, ordering, threads):
    from scipy import sparse

    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        # [[1, 1], [1, 1 + e]], singular if the sum is rounded to float32.
        e = 2.0**-25
        A = sparse.csr_matrix((np.array([1, 1, 1, 1, e], np.float32), [0, 1, 0, 1, 1], [0, 2, 5]),
                              shape=(2, 2))
        M = getattr(parallel, name)(A, dtype=np.float64, ordering=ordering)
        np.testing.assert_array_equal(M(np.array([2.0, 2.0 + e])), [1.0, 1.0])

        # An assembled matrix: elements on the edges of a path, and the diagonal.
        n = 300
        i = np.arange(n - 1)
        c = np.random.default_rng(0).random(n - 1) + 0.1
        rows, cols = np.r_[i, i, i + 1, i + 1, :n], np.r_[i, i + 1, i, i + 1, :n]
        values = np.r_[c, -c, -c, c, np.full(n, 0.01)]
        for dtype, target in ((np.float32, np.float64), (np.float32, None), (np.float64, None)):
            A = sparse.coo_matrix((values.astype(dtype), (rows, cols)), shape=(n, n))
            M = getattr(parallel, name)(A, dtype=target, ordering=ordering)
            assert M.dtype == (target or dtype)
            if ordering == "wavefront":
                serial = getattr(si, name)(A, dtype=target)
                np.testing.assert_array_equal(M.factor.D, serial.D)
                np.testing.assert_array_equal(M.factor.U.data, serial.U.data)
    finally:
        torch.set_num_threads(before)


def test_ilutp_permutation_is_copied():
    f = si.ilutp([[1.0, 4.0], [2.0, 2.0]], permtol=1.0)
    view = f.perm.view()
    M = parallel.prepare(f, readonly=False)
    assert f.perm.tolist() == [1, 0] and f.perm.flags.writeable
    np.testing.assert_allclose(M([9.0, 6.0]), [1, 2], rtol=1e-15)
    view[:] = [0, 1]
    np.testing.assert_allclose(M([9.0, 6.0]), [1, 2], rtol=1e-15)


@pytest.mark.parametrize("readonly", [True, False])
def test_rejected_factors_stay_writable(readonly):
    f = si.ilu0(fd3d(4, 4), nB=10)
    combined = f.with_schur_solver(lambda x: x)
    with pytest.raises(TypeError, match="native operators"):
        parallel.prepare(combined, readonly=readonly)
    for matrix in (f.L, f.U, f.E, f.F, f.S):
        assert matrix is not None and matrix.data.flags.writeable
    assert f.D.flags.writeable and f.U.indices.flags.writeable
