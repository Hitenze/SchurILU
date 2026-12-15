import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import csr_matrix

import schurilu
from schurilu.utils import rlap2d


def main():
    location = Path(schurilu.__file__).resolve()
    assert Path(sys.prefix).resolve() in location.parents, location
    A = csr_matrix([[2., 1.], [1., 3.]])
    b = np.array([1, 0])
    expected = "cpp" if schurilu.backend.compiled_available() else "python"
    if "--require-cpp" in sys.argv:
        assert expected == "cpp"
    M = schurilu.ilu0(A)
    assert M.backend == expected
    assert schurilu.factor_nnz(M) == A.nnz
    np.testing.assert_allclose(M.solve(b), [.6, -.2], rtol=1e-14)
    x, info = schurilu.fgmres(A, b, M=M, maxiter=2, tol=1e-13)
    assert info == 0
    np.testing.assert_allclose(A @ x, b, atol=1e-13, rtol=0)
    partial = schurilu.ilu0(A, nB=1)
    direct = partial.with_schur_solver(schurilu.ilutp(partial.S))
    for solver in (schurilu.fgmres, schurilu.fgmrez, schurilu.pcg):
        x, info = solver(A, b, M=direct, maxiter=1, tol=1e-13, backend=expected)
        assert info == 0
        np.testing.assert_allclose(A @ x, b, atol=1e-13, rtol=0)
    repeated = csr_matrix((np.array([100, 100], np.int8), [0, 0], [0, 2]), shape=(1, 1))
    np.testing.assert_array_equal(schurilu.ilu0(repeated).solve([200]), [1.])
    np.testing.assert_array_equal(repeated.data, [100, 100])
    z = 2.75e38 + 2.75e38j
    wide = np.array([[z, 1.9543154e36], [0., z]], np.complex64)
    assert schurilu.ilutp(wide, droptol=.01, lfil=2).U[0, 1] == wide[0, 1]
    reference = schurilu.ilutp(A, backend="python")
    assert reference.backend == "python"
    np.testing.assert_allclose(reference.solve(b), M.solve(b), rtol=1e-14)
    shifted = schurilu.GeMSLR(A, p=[0, 1], lev_ptr=[0, 1, 2], rank_k=1, theta=.5)
    np.testing.assert_allclose(A @ shifted.solve(b), b, atol=1e-13, rtol=0)
    V, H, rank, _ = schurilu.arnoldi(np.diag([.1, .5, .9]), 3, neig=1, v0=np.array([1., .2, .1]))
    assert rank == 1
    np.testing.assert_allclose(H, [[.9]], atol=1e-14)
    np.testing.assert_allclose(V.T @ V, [[1.]], atol=1e-14)
    strip = rlap2d(2, 1, epsilon=1, theta=np.float32(0.37), D=np.uint8(2), shift=0.5)
    np.testing.assert_array_equal(strip.toarray(), [[7.5, -2], [-2, 7.5]])
    print(sys.version.split()[0], np.__version__, scipy.__version__, expected, location)


if __name__ == "__main__":
    main()
