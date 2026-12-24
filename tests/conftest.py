import numpy as np
import pytest
from scipy.linalg import norm
from scipy.sparse import diags

from schurilu.utils import fd3d

__all__ = ["fd3d", "tridiag", "assert_same", "same"]


def _reproducible_blas():
    """Whether dot products and norms do not depend on where numpy put the vectors.

    They do with Accelerate on Intel Macs. There two equal calls of the Python pcg, which
    uses BLAS, can differ in the last digits.
    """
    rng = np.random.default_rng(0)
    for dtype in (np.float32, np.float64):
        step = 16 // np.dtype(dtype).itemsize
        for n in range(20, 150, 7):
            x, y = rng.standard_normal((2, n)).astype(dtype)
            values = set()
            for i in range(4):
                for j in range(4):
                    u, v = np.empty((2, n + 4 * step), dtype=dtype)
                    u, v = u[i * step:i * step + n], v[j * step:j * step + n]
                    u[:], v[:] = x, y
                    values.add((float(np.vdot(u, v)), float(norm(u))))
            if len(values) > 1:
                return False
    return True


REPRODUCIBLE_BLAS = _reproducible_blas()


def same(x, y, backend="cpp"):
    """Whether x equals y, up to rounding for the Python backend if BLAS leaves no choice."""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape:
        return False
    if backend == "cpp" or REPRODUCIBLE_BLAS or x.dtype.kind not in "fc" or not x.size:
        return np.array_equal(x, y)
    size = np.max(np.abs(y), initial=0)
    return bool((np.abs(x - y) <= np.sqrt(np.finfo(y.dtype).eps) * size).all())


def assert_same(x, y, backend="cpp"):
    if not same(x, y, backend):
        np.testing.assert_array_equal(x, y)


@pytest.fixture(autouse=True)
def set_random_seed():
    np.random.seed(42)


def tridiag(a, b, c, n, dtype=np.float64):
    return diags(
        [b * np.ones(n - 1, dtype=dtype),
         a * np.ones(n, dtype=dtype),
         c * np.ones(n - 1, dtype=dtype)],
        [-1, 0, 1], format="csr"
    )


@pytest.fixture
def small_2d_matrix():
    return fd3d(5, 5, 1)


@pytest.fixture
def medium_3d_matrix():
    return fd3d(7, 7, 7)


@pytest.fixture
def tridiagonal_matrix():
    return tridiag(4, -1, -1, 10)
