import numpy as np
import pytest
from scipy.sparse import diags

from schurilu.utils import fd3d

__all__ = ["fd3d", "tridiag"]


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
