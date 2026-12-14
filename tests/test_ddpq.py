"""Tests for the ddPQ ordering."""

import numpy as np
import pytest
from scipy import sparse

from schurilu import backend, ddpq
from schurilu.utils import fd3d

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


@pytest.fixture(params=BACKENDS)
def be(request):
    with backend.use_backend(request.param):
        yield request.param


def _weak(n, seed, complex_=False):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=0.08, random_state=rng, format="csr")
    A.data = rng.standard_normal(A.nnz)
    if complex_:
        A = A + 1j * A.multiply(rng.standard_normal(A.shape))
    A = A + sparse.diags(rng.uniform(0, 1.5, n))
    return A[rng.permutation(n)].tocsr()


def _check(A, p, q, nB):
    n = A.shape[0]
    assert sorted(p) == list(range(n)) and sorted(q) == list(range(n))
    assert 0 <= nB <= n
    A = abs(sparse.csr_matrix(A))
    for i in range(nB):
        row = A[p[i]].toarray().ravel()
        assert row[q[i]] == row.max() > 0


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("tol", [0.0, 0.1, 0.5, 1.0])
def test_pivots_are_row_maxima(be, seed, tol):
    A = _weak(70, seed)
    _check(A, *ddpq(A, tol))


def test_permuted_diagonally_dominant_matrix_is_all_b(be):
    rng = np.random.default_rng(1)
    A = fd3d(10, 10, 1)
    r, c = rng.permutation(100), rng.permutation(100)
    p, q, nB = ddpq(A[r][:, c], 0.1)
    assert nB == 100
    B = A[r][:, c][p][:, q]
    np.testing.assert_array_equal(B.diagonal(), A.diagonal())


def test_tol_one_keeps_only_the_best_rows(be):
    A = fd3d(8, 8, 1)  # interior rows have the smallest max/sum ratio
    _, _, nB = ddpq(A, 1.0)
    assert nB == 4  # the four corners


def test_zero_rows_and_empty(be):
    A = sparse.lil_matrix((6, 6))
    A[0, 1] = 2.0
    A[2, 2] = 1.0
    A[3, 3] = 0.0
    p, q, nB = ddpq(A.tocsr())
    assert nB == 2
    _check(A, p, q, nB)
    p, q, nB = ddpq(sparse.csr_matrix((0, 0)))
    assert nB == 0 and p.size == 0


@pytest.mark.skipif(len(BACKENDS) < 2, reason="compiled kernels not built")
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("complex_", [False, True])
def test_backends_agree(seed, complex_):
    A = _weak(120, seed, complex_)
    out = []
    for b in BACKENDS:
        with backend.use_backend(b):
            out.append(ddpq(A, 0.2))
    for x, y in zip(out[0], out[1]):
        np.testing.assert_array_equal(x, y)


def test_errors():
    with pytest.raises(ValueError):
        ddpq(sparse.csr_matrix(np.ones((2, 3))))
