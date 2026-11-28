"""Run with an isolated interpreter after installing the built wheel."""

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
    M = schurilu.ilu0(A)
    np.testing.assert_allclose(M.solve(b), [.6, -.2], rtol=1e-14)
    x, info = schurilu.fgmres(A, b, M=M, maxiter=2, tol=1e-13)
    assert info == 0
    np.testing.assert_allclose(A @ x, b, atol=1e-13, rtol=0)
    shifted = schurilu.GeMSLR(A, p=[0, 1], lev_ptr=[0, 1, 2], rank_k=1, theta=.5)
    np.testing.assert_allclose(A @ shifted.solve(b), b, atol=1e-13, rtol=0)
    strip = rlap2d(2, 1, epsilon=1, theta=np.float32(0.37), D=np.uint8(2), shift=0.5)
    np.testing.assert_array_equal(strip.toarray(), [[7.5, -2], [-2, 7.5]])
    print(sys.version.split()[0], np.__version__, scipy.__version__, location)


if __name__ == "__main__":
    main()
