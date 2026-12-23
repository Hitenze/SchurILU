import numpy as np
import pytest
from scipy import sparse

from schurilu import GeMSLR, arms, backend, fsai0, ilu0, iluc, iluk, ilut, ilutp
from schurilu._operators import native
from schurilu.utils import fd3d

pytestmark = pytest.mark.skipif(
    not backend.compiled_available(), reason="compiled kernels not built"
)

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
WIDTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 19]


def _matrix(dtype, n=(8, 7, 3)):
    A = fd3d(*n).astype(dtype)
    if A.dtype.kind == "c":
        A = A + 0.3j * sparse.eye(A.shape[0], format="csr", dtype=dtype)
    return A.astype(dtype)


def _block(n, k, dtype, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k))
    if np.dtype(dtype).kind == "c":
        X = X + 1j * rng.standard_normal((n, k))
    X *= 10.0 ** rng.integers(-6, 7, k)
    return np.ascontiguousarray(X, dtype=dtype)


def _two_level(A, inner=None):
    n = A.shape[0]
    f = ilut(A, nB=n - 20, droptol=1e-2)
    p = np.random.default_rng(1).permutation(n)
    return f.with_schur_solver(inner or ilu0(f.S), p=p)


OPERATORS = {
    "identity": lambda A: None,
    "ilu0": ilu0,
    "iluk": lambda A: iluk(A, 2),
    "ilut": lambda A: ilut(A, 1e-3),
    "partial": lambda A: ilut(A, 1e-3, nB=A.shape[0] - 9),
    "iluc": iluc,
    "ilutp": ilutp,
    "arms": lambda A: arms(A, 3, bsize=5),
    "armsc": lambda A: arms(A, 2, variant="armsc", tol_ind=0.6, last="ilut"),
    "two_level": _two_level,
    "gemslr": lambda A: GeMSLR(A, nlev=3, k=2, rank_k=4),
    "gemslr_theta": lambda A: GeMSLR(A, nlev=2, k=2, rank_k=3, theta=0.3),
    "gemslr_rank0": lambda A: GeMSLR(A, nlev=2, k=2, rank_k=0),
    "dense": lambda A: A.toarray(),
}


def _same(X, Y):
    assert X.dtype == Y.dtype
    np.testing.assert_array_equal(X, Y)
    np.testing.assert_array_equal(np.signbit(X.real), np.signbit(Y.real))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", OPERATORS)
def test_blocks_match_single_vectors(name, dtype):
    A = _matrix(dtype)
    n = A.shape[0]
    op = native(OPERATORS[name](A), n, np.dtype(dtype))
    for k in WIDTHS:
        X = _block(n, k, dtype, k)
        Y = backend._core.apply_block(op, X).reshape(n, k)
        _same(Y, np.column_stack([backend._core.apply(op, x.copy()) for x in X.T]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_matrix_blocks_match_single_vectors(dtype):
    rng = np.random.default_rng(3)
    A = sparse.random(90, 90, density=0.1, format="csr", random_state=rng)
    A = (A * (1 + 2j) if np.dtype(dtype).kind == "c" else A).astype(dtype)
    op = native(A, 90, np.dtype(dtype), inverse=False)
    for k in WIDTHS:
        X = _block(90, k, dtype, k)
        Y = backend._core.apply_block(op, X).reshape(90, k)
        _same(Y, np.column_stack([backend._core.apply(op, x.copy()) for x in X.T]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_fsai_blocks_match_single_vectors(dtype):
    A = fd3d(9, 8, 1).astype(dtype)
    if A.dtype.kind == "c":
        n = A.shape[0]
        twist = sparse.diags([0.2j, -0.2j], [1, -1], shape=(n, n), format="csr", dtype=dtype)
        A = (A + twist).tocsr()
    op = native(fsai0(A), A.shape[0], np.dtype(dtype))
    for k in WIDTHS:
        X = _block(A.shape[0], k, dtype, k)
        Y = backend._core.apply_block(op, X).reshape(X.shape)
        _same(Y, np.column_stack([backend._core.apply(op, x.copy()) for x in X.T]))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nB", [None, 100])
def test_triangular_solves(dtype, nB):
    A = _matrix(dtype)
    M = ilut(A, 1e-3, nB=nB)
    factors = M._compiled_factors(np.dtype(dtype))
    for k in [0, *WIDTHS]:
        B = _block(A.shape[0], k, dtype, k)
        X = backend._core.lu_solve_block(*factors, B, M.nB, M.nB != M.n).reshape(B.shape)
        for x, b in zip(X.T, B.T):
            _same(x, M._solve_compiled(b.copy()))


def test_callbacks_get_one_vector_at_a_time():
    shapes = []

    def double(x):
        shapes.append(x.shape)
        return 2 * x

    X = _block(6, 11, np.float64)
    Y = backend._core.apply_block(("callback", double), X).reshape(X.shape)
    np.testing.assert_array_equal(Y, 2 * X)
    assert shapes == [(6,)] * 11


def test_callbacks_may_reuse_their_output():
    out = np.empty(6)
    X = _block(6, 3, np.float64)
    Y = backend._core.apply_block(("callback", lambda x: np.multiply(x, 3, out=out)), X)
    np.testing.assert_array_equal(Y.reshape(X.shape), 3 * X)


@pytest.mark.parametrize("shape", [(0, 3), (5, 0), (0, 0)])
def test_empty_blocks(shape):
    X = np.zeros(shape)
    A = sparse.identity(shape[0], format="csr")
    assert backend._core.apply_block(native(A, shape[0], X.dtype, inverse=False), X).size == 0
