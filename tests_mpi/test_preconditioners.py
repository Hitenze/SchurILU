"""Distributed block Jacobi, RAS and Schur complement preconditioners."""

import gc
import weakref
from functools import partial

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

pytest.importorskip("mpi4py")
from mpi4py import MPI

import schurilu as si
from schurilu import distributed as dist
from schurilu.distributed import _messages
from schurilu.utils import fd3d

COMM = MPI.COMM_WORLD
RANK, SIZE = COMM.rank, COMM.size
several = pytest.mark.skipif(SIZE == 1, reason="needs several processes")

EXACT = {
    "iluk": (si.iluk, dict(lfil=10**6)),
    "ilut": (si.ilut, dict(droptol=0., lfil=10**6)),
    "iluc": (si.iluc, dict(droptol=0., lfil=None)),
    "ilutp": (si.ilutp, dict(droptol=0., lfil=10**6)),
    "superlu": (si.superlu, dict(droptol=0.)),
}
METHODS = {
    "ilu0": (si.ilu0, {}),
    "iluk": (si.iluk, dict(lfil=2)),
    "ilut": (si.ilut, dict(droptol=1e-2, lfil=20)),
    "ilutp": (si.ilutp, {}),
    "iluc": (si.iluc, {}),
    "superlu": (si.superlu, {}),
    "arms": (si.arms, {}),
    "GeMSLR": (si.GeMSLR, dict(nlev=2, k=2)),
}
KINDS = {
    "block_jacobi": dist.block_jacobi,
    "ras": dist.ras,
    "ras2": partial(dist.ras, overlap=2),
    "schur": dist.schur,
}


def matrix(n=60, dtype=np.float64, seed=0, density=.05):
    """Random diagonally dominant matrix with a nonsymmetric pattern."""
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density, format="csr", random_state=seed).astype(dtype)
    if np.dtype(dtype).kind == "c":
        A.data += 1j * rng.random(A.nnz)
    if n > 1:
        A = A + sp.diags([np.full(n - 1, -1.), np.full(n - 1, -.5)], [-1, 1])
    A = sp.csr_matrix(A + 4 * sp.eye(n), dtype=dtype)
    A.sort_indices()
    return A


def layout(n, counts=None):
    if counts is None:
        return dist.RowLayout.from_global_size(n)
    counts = [counts.get(r, 0) for r in range(SIZE)]
    counts[-1] += n - sum(counts)
    return dist.RowLayout(counts)


def distribute(A, rows):
    return dist.RowOperator.from_local_matrix(rows, A[rows.rows])


def fgmres(A, b, M, tol=1e-9, restart=40, maxiter=400):
    """Return the solution and the number of steps, or None without convergence."""
    rows = A.layout
    x, r, target, steps = np.zeros_like(b), b, tol * rows.norm(b), 0
    while steps < maxiter:
        beta = rows.norm(r)
        if beta <= target:
            return x, steps
        V, Z, H = [r / beta], [], np.zeros((restart + 1, restart), b.dtype)
        for j in range(restart):
            Z.append(M.solve(V[j]))
            w = A @ Z[j]
            for _ in range(2):
                for i, v in enumerate(V):
                    h = rows.dot(v, w)
                    H[i, j] += h
                    w = w - h * v
            H[j + 1, j] = rows.norm(w)
            steps += 1
            e = np.eye(j + 2)[0] * beta
            y = np.linalg.lstsq(H[:j + 2, :j + 1], e, rcond=None)[0]
            if np.linalg.norm(e - H[:j + 2, :j + 1] @ y) <= target or steps == maxiter:
                break
            V.append(w / H[j + 1, j])
        x = x + np.column_stack(Z) @ y
        r = b - A @ x
    return x, None


def overlapping(A, rows, overlap):
    """Global numbers of a process's rows and the layers around them."""
    own = np.zeros(A.shape[0], bool)
    own[rows.rows] = True
    for _ in range(overlap):
        own[np.unique(A[np.flatnonzero(own)].indices)] = True
    return np.flatnonzero(own)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("kind", KINDS)
def test_one_process_equals_serial(kind, name):
    method, options = METHODS[name]
    A = matrix()
    rows = dist.RowLayout.from_global_size(A.shape[0], MPI.COMM_SELF)
    M = KINDS[kind](distribute(A, rows), method, **options)
    B = np.random.default_rng(1).random((A.shape[0], 3))
    serial = method(A, **options)
    np.testing.assert_array_equal(M.solve(B[:, 0]), serial.solve(B[:, 0]))
    np.testing.assert_allclose(M.solve(B), serial.solve(B), rtol=1e-12)
    assert M.shape == A.shape and M.dtype == A.dtype and type(M.local) is type(serial)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("counts", [None, {0: 1}, {1: 7}])
@pytest.mark.parametrize("overlap", [0, 1, 2, 60])
def test_schwarz_blocks(overlap, counts, dtype):
    A = matrix(dtype=dtype)
    rows = layout(60, counts)
    D = distribute(A, rows)
    M = dist.ras(D, si.ilut, overlap=overlap, droptol=1e-3)
    ids = overlapping(A, rows, overlap)
    B = matrix(dtype=dtype, density=.5)[:, :4].toarray()
    expected = np.zeros((rows.nloc, 4), dtype)
    if rows.nloc:
        block = sp.csr_matrix(A[ids][:, ids])
        block.sort_indices()
        inside = np.searchsorted(ids, np.arange(rows.start, rows.stop))
        expected = si.ilut(block, droptol=1e-3).solve(B[ids])[inside]
    X = M.solve(rows.local(B))
    assert X.dtype == dtype
    np.testing.assert_allclose(X, expected, rtol=1e-5 if X.real.dtype == np.float32 else 1e-12)
    for j in range(2):
        np.testing.assert_allclose(M(rows.local(B[:, j])), X[:, j], rtol=1e-5)
        np.testing.assert_allclose(M(rows.local(B[:, j:j+1])), X[:, j:j+1], rtol=1e-5)
    assert M.solve(rows.local(B[:, :0])).shape == (rows.nloc, 0)
    if not overlap:
        J = dist.block_jacobi(D, si.ilut, droptol=1e-3)
        np.testing.assert_array_equal(J.solve(rows.local(B)), X)


@pytest.mark.parametrize("name", EXACT)
def test_overlap_of_the_whole_matrix_is_exact(name):
    method, options = EXACT[name]
    A = matrix()
    rows = layout(60)
    M = dist.ras(distribute(A, rows), method, overlap=60, **options)
    b = np.arange(60.)
    np.testing.assert_allclose(M.solve(rows.local(b)), rows.local(splu(A.tocsc()).solve(b)), rtol=1e-10)


CASES = {
    "random": (60, None),
    "one row on the first process": (60, {0: 1}),
    "empty processes": (60, {0: 0, 2: 0}),
    "few rows": (2, None),
    "one row": (1, None),
    "no rows": (0, None),
}


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", EXACT)
def test_schur_with_full_fill_is_exact(name, case, dtype):
    method, options = EXACT[name]
    n, counts = CASES[case]
    A = matrix(n, dtype)
    rows = layout(n, counts)
    M = dist.schur(distribute(A, rows), method, inner=max(n, 1), inner_tol=0, **options)
    B = np.random.default_rng(3).random((n, 3)).astype(dtype)
    X = np.linalg.solve(A.toarray(), B)
    tol = 2e-4 if dtype == np.float32 else 1e-9
    np.testing.assert_allclose(M.solve(rows.local(B)), rows.local(X), rtol=tol, atol=tol)
    np.testing.assert_allclose(M.solve(rows.local(B[:, 0])), rows.local(X[:, 0]), rtol=tol, atol=tol)
    assert M.solve(rows.local(B)).dtype == dtype
    if n and dtype == np.float64:
        b = rows.local(B[:, 0])
        assert fgmres(distribute(A, rows), b, M)[1] == 1


@pytest.mark.parametrize("shape", ["dense", "block diagonal", "one-sided"])
@pytest.mark.parametrize("name", ["ilut", "superlu"])
def test_schur_partitions_without_interior_or_interface(name, shape):
    method, options = EXACT[name]
    n = 5 * SIZE
    rows = layout(n)
    if shape == "dense":
        A = sp.csr_matrix(np.random.default_rng(0).random((n, n)) + n * np.eye(n))
    elif shape == "block diagonal":
        A = sp.csr_matrix(sp.block_diag([matrix(5, seed=q).toarray() for q in range(SIZE)]))
    else:    # the first process reads the others, which do not read it
        A = sp.csr_matrix(sp.block_diag([matrix(5, seed=q).toarray() for q in range(SIZE)]))
        A = sp.csr_matrix(A + sp.csr_matrix(([.5], ([0], [n - 1])), shape=(n, n)))
    M = dist.schur(distribute(A, rows), method, inner=n, inner_tol=0, **options)
    expected = {"dense": n, "block diagonal": 0, "one-sided": 2}[shape] if SIZE > 1 else 0
    assert M.n_interface == expected
    b = np.arange(n) + 1.
    np.testing.assert_allclose(M.solve(rows.local(b)), rows.local(np.linalg.solve(A.toarray(), b)),
                               rtol=1e-9)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("kind", KINDS)
def test_fgmres_converges(kind, name):
    A = fd3d(8, 8, 8).tocoo()
    shift = np.where(A.col - A.row == 1, .4, 0) - np.where(A.col - A.row == -1, .4, 0)
    A = sp.csr_matrix((A.data + shift, (A.row, A.col)), A.shape)
    rows = layout(A.shape[0])
    D = distribute(A, rows)
    method, options = METHODS[name]
    M = KINDS[kind](D, method, **options)
    b = rows.random(4)
    x, steps = fgmres(D, b, M)
    assert steps is not None and steps < 40
    assert rows.norm(b - D @ x) <= 2e-9 * rows.norm(b)


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
@pytest.mark.parametrize("method", [si.ilut, lambda S, **kw: si.ilut(S, **kw)])
def test_schur_blocks_equal_columns(method, dtype):
    # The second function hides nB, so that only whole local solves are used.
    A = matrix(dtype=dtype)
    rows = layout(60, {0: 9})
    M = dist.schur(distribute(A, rows), method, inner=3)
    B = np.random.default_rng(3).random((60, 5)).astype(dtype)
    B[:, 1] = 0
    B[:, 2] *= 1e-30
    B[:, 3] *= 1e30
    X = M.solve(rows.local(B))
    assert not X[:, 1].any() and X.dtype == dtype
    assert M.solve(rows.local(B[:, :0])).shape == (rows.nloc, 0)
    for j in range(5):
        np.testing.assert_allclose(X[:, j], M.solve(rows.local(B[:, j])), rtol=1e-3)
        np.testing.assert_allclose(X[:, j:j+1], M.solve(rows.local(B[:, j:j+1])), rtol=1e-3)
    np.testing.assert_allclose(M.solve(rows.local(4 * B[:, 0])), 4 * X[:, 0], rtol=1e-3)


@several
def test_schur_methods():
    A = matrix()
    rows = layout(60)
    D = distribute(A, rows)
    b = rows.random(1)
    base = dist.schur(D, si.ilut)
    seen = []

    def last(S):
        seen.append(S.shape)
        return si.ilut(S)

    other = dist.schur(D, si.ilut, schur_method=last)
    np.testing.assert_array_equal(base.solve(b), other.solve(b))
    assert len(seen) == 1
    assert rows.sum(seen[0][0]) == other.n_interface <= 60
    for options, error in ((dict(inner=0), ValueError), (dict(inner_tol=-1), ValueError),
                           (dict(inner=RANK + 1), ValueError), (dict(nB=3), TypeError)):
        with pytest.raises(error):
            dist.schur(D, si.ilut, **options)


def equilibrated(S):
    """Factors of S with scaled rows. The scaling changes S."""
    d = 1 / abs(S).max(axis=1).toarray().ravel()
    S.data *= np.repeat(d, np.diff(S.indptr))
    factors = si.superlu(S, droptol=0.)
    return lambda b: factors.solve((d * b.T).T)


@pytest.mark.parametrize("inside", [True, False])
@pytest.mark.parametrize("kind", ["block_jacobi", "ras", "schur", "schur_method"])
def test_methods_that_change_their_matrix(kind, inside):
    # Without interior unknowns every process has two rows of a dense matrix.
    n = 60 if inside else 2 * SIZE
    A = matrix() if inside else sp.csr_matrix(np.random.default_rng(0).random((n, n)) + n * np.eye(n))
    D = distribute(A, dist.RowLayout.from_global_size(n))
    if kind == "schur":
        build = partial(dist.schur, D, inner=n)
    elif kind == "schur_method":
        build = partial(dist.schur, D, si.ilut, droptol=0., lfil=n, inner=n)
    else:
        build = partial(KINDS[kind], D)
    before = D._local_rows.copy()
    b = D.layout.random(3, 2)
    name = "schur_method" if kind == "schur_method" else "method"
    x = build(**{name: equilibrated}).solve(b)
    same = build(**{name: lambda S: equilibrated(S.copy())}).solve(b)
    np.testing.assert_allclose(x, same, rtol=1e-9)
    if kind.startswith("schur"):
        assert D.layout.norm(b - D @ x) <= 1e-10 * D.layout.norm(b)
    assert abs(D._local_rows - before).max() == 0


@several
@pytest.mark.parametrize("method", [si.superlu, si.ilut], ids=["whole", "partial"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_schur_with_nearly_singular_diagonal_blocks(method, dtype):
    options = dict(droptol=0.) if method is si.superlu else dict(droptol=0., lfil=100)
    eps = np.finfo(dtype).eps
    # Only interface unknowns.
    A = sp.diags([1., 1e-10, 1.], [-1, 0, 1], (2 * SIZE, 2 * SIZE)).tolil()
    A[::2, 1::2] = 0
    for i in range(1, 2 * SIZE - 1, 2):
        A[i, i + 1] = A[i + 1, i] = 1
    for i in (0, 2 * SIZE - 1):
        A[i, i] = 1
    for i in range(0, 2 * SIZE, 2):
        A[i, i + 1] = A[i + 1, i] = 0
    # Interior unknowns too. The first block has an eigenvalue of 8e-5.
    m = 10
    T = sp.diags([-1., 2., -1.], [-1, 0, 1], (m * SIZE, m * SIZE)).tolil()
    low = 2 - 2 * np.cos(np.pi / (m + 1))
    for i in range(m):
        T[i, i] -= low * (1 - 1e-3)
    for A in (A, T):
        A = sp.csr_matrix(A, dtype=dtype)
        rows = layout(A.shape[0])
        M = dist.schur(distribute(A, rows), method, inner=100, inner_tol=0, **options)
        b = np.random.default_rng(0).random(A.shape[0]).astype(dtype)
        x = rows.allgather(M.solve(rows.local(b)))
        r = A.toarray().astype(float) @ x - b
        assert np.linalg.norm(r) <= 200 * eps * max(np.linalg.norm(b), np.linalg.norm(x))


def singular_interior(kind, dtype=np.float64):
    """Six unknowns per process. The matrices of the processes are regular, their interior blocks are not."""
    k, n = 6, 6 * SIZE
    A = np.zeros((n, n))
    for q in range(SIZE):
        i = np.arange(q * k, (q + 1) * k)
        if kind == "values":    # a Laplacian without boundary conditions
            L = 2 * np.eye(k - 1) - np.eye(k - 1, k=1) - np.eye(k - 1, k=-1)
            L[0, 0] = L[-1, -1] = 1
            A[np.ix_(i[:-1], i[:-1])] = L
            A[i[-2], i[-1]] = A[i[-1], i[-2]] = -1
            A[i[-1], i[-1]] = 2
        else:    # a multiplier for the interface unknown
            A[np.ix_(i[1:], i[1:])] = 3 * np.eye(k - 1) - np.eye(k - 1, k=1) - np.eye(k - 1, k=-1)
            A[i[0], i[-1]] = A[i[-1], i[0]] = 1
            A[i[0], i[0]] = {"empty": 0, "tiny": 1e-14}[kind]
        for j in ((q - 1) * k + k - 1, (q + 1) * k + k - 1):
            if 0 <= j < n:
                A[i[-1], j] = -.3
    if np.dtype(dtype).kind == "c":
        d = np.exp(1j * np.arange(n))
        A = d[:, None] * A * d.conj()
    return sp.csr_matrix(A.astype(dtype))


@pytest.mark.parametrize("name", ["superlu", "ilutp"])
@pytest.mark.parametrize("kind", ["values", "empty", "tiny"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_schur_with_singular_interior_blocks(kind, name, dtype, recwarn):
    A = singular_interior(kind, dtype)
    rows = layout(A.shape[0])
    method, options = EXACT[name]
    M = dist.schur(distribute(A, rows), method, inner=60, inner_tol=0, **options)
    B = np.random.default_rng(0).random((A.shape[0], 2)).astype(dtype)
    x = np.linalg.solve(A.toarray().astype(np.result_type(dtype, float)), B)
    tol = 1e4 * np.finfo(dtype).eps
    np.testing.assert_allclose(M.solve(rows.local(B)), rows.local(x), rtol=tol, atol=tol)
    assert not [w for w in recwarn if issubclass(w.category, (UserWarning, RuntimeWarning))]


@several
@pytest.mark.parametrize("name", ["superlu", "ilutp", "ilu0"])
@pytest.mark.parametrize("small", [False, True])
def test_schur_does_not_depend_on_the_scaling(name, small):
    A = singular_interior("values").tolil()
    n = A.shape[0]
    # Except for ilu0, which needs them all regular, one interior block is singular.
    regular = np.flatnonzero((np.arange(n) % 6 != 5) & (np.arange(n) >= (0 if name == "ilu0" else 6)))
    A[regular, regular] = 2.5
    counts = dict.fromkeys(range(SIZE - 1), 6)
    if small:    # the last process has interface unknowns only
        counts[SIZE - 2] = 11
    rows = layout(n, counts)
    method, options = (si.ilu0, {}) if name == "ilu0" else EXACT[name]
    b = np.random.default_rng(0).random(n)
    x = []
    owner = np.repeat(np.arange(SIZE), rows.counts)
    for power in (0 * owner, 0 * owner + 30, 0 * owner - 30, owner % 2 * 30):
        scale = sp.diags(2.**power)    # last, the rows of every other process
        M = dist.schur(distribute(sp.csr_matrix(scale @ A), rows), method, inner=2, inner_tol=0, **options)
        x.append(M.solve(rows.local(scale @ b)))
    np.testing.assert_allclose(x[1:], [x[0]] * 3, rtol=1e-10)


@several
@pytest.mark.parametrize("name", ["ilut", "superlu"])
def test_schur_with_small_coefficients_on_one_process(name):
    m, n = 12, 12 * SIZE    # diffusion on SIZE squares in a row
    method, options = EXACT[name]
    rows = layout(m * n)
    b = rows.local(np.random.default_rng(0).random(m * n))
    steps = []
    for small in (1., 1e-6):
        k = np.ones((n, m))
        k[-m:] = small
        i = np.arange(m * n).reshape(n, m)
        W = sp.csr_matrix((m * n, m * n))
        for p, q in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
            v = 2 * k[p] * k[q] / (k[p] + k[q])
            W = W + sp.csr_matrix((v.ravel(), (i[p].ravel(), i[q].ravel())), W.shape)
        W = W + W.T
        A = sp.csr_matrix(sp.diags(np.asarray(W.sum(1)).ravel() + .01 * k.ravel()) - W)
        D = distribute(A, rows)
        steps.append(fgmres(D, b, dist.schur(D, method, **options))[1])
    assert steps[1] <= steps[0] + 2


@several
@pytest.mark.parametrize("name", ["ilu0", "superlu"])
@pytest.mark.parametrize("size", [1e-35, 1e35])
def test_schur_near_the_limits_of_single_precision(name, size):
    # A times size over processes in a ring. The couplings are much larger than the diagonal.
    n = 2 * (SIZE // 2)
    counts = {r: int(r < n) for r in range(SIZE)}
    i = np.arange(n)
    A = 1e-4 * np.eye(n)
    A[i, i ^ 1] = 1
    rows = layout(n, counts) if n == SIZE else dist.RowLayout([1] * n + [0])
    b = np.where(i % 2, .5, 1.)
    method, options = METHODS[name] if name == "ilu0" else EXACT[name]
    M = dist.schur(distribute(sp.csr_matrix((A * size).astype(np.float32)), rows), method, **options)
    x = M.solve(rows.local((b * size).astype(np.float32)))
    np.testing.assert_allclose(x, rows.local(np.linalg.solve(A, b)), rtol=1e-3)


@several
@pytest.mark.parametrize("large, small", [(1e8, 1.), (1e30, 1e-14), (1e38, 1e-8)])
def test_schur_with_small_interior_rows(large, small):
    # Two equal processes. The rows of B and F are much smaller than those of E and C.
    A = np.array([[small, small, 0, 0], [large, 0, 0, large / 8], [0, 0, small, small], [0, large / 8, large, 0]])
    rows = dist.RowLayout([2, 2] + [0] * (SIZE - 2))
    M = dist.schur(distribute(sp.csr_matrix(A.astype(np.float32)), rows), si.superlu, droptol=0.)
    b = np.array([0, large] * 2, np.float32)
    np.testing.assert_allclose(M.solve(rows.local(b)), rows.local(np.array([8, -8] * 2) / 7), rtol=1e-5)


@several
def test_schur_solution_that_overflows():
    # The solution begins with 4e38, more than single precision holds.
    A = np.array([[1, -1, 0, 0], [-1, 1, -1, 0], [0, -1, 2, 1], [0, 0, 0, 1]], np.float32)
    rows = dist.RowLayout([3, 1] + [0] * (SIZE - 2))
    b = np.array([0, 0, -2e38, 2e38], np.float32)
    M = dist.schur(distribute(sp.csr_matrix(A), rows), si.superlu, droptol=0.)
    with pytest.raises(ValueError, match="NaN or Inf"):
        M.solve(rows.local(b))
    np.testing.assert_allclose(M.solve(rows.local(b / 4)), rows.local(np.array([1e38, 1e38, 0, .5e38])), rtol=1e-4, atol=1e33)


@several
@pytest.mark.parametrize("columns", [None, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128])
def test_schur_right_hand_side_that_overflows(dtype, columns):
    # The interface right-hand side of the last process does not fit the dtype.
    n = 4 * SIZE
    A = sp.diags([-.1, 1., -.1], [-1, 0, 1], shape=(n, n)).tolil()
    j = n - 4
    A[j, j + 1] = A[j + 1, j] = 0
    A[j, j] = 2.**-20
    rows = dist.RowLayout([4] * SIZE)
    b = np.ones(n, dtype)
    b[j] = np.finfo(dtype).max / 2
    b = b if columns is None else np.column_stack((np.ones(n, dtype), b))
    M = dist.schur(distribute(sp.csr_matrix(A, dtype=dtype), rows), si.superlu, droptol=0.)
    with pytest.raises(ValueError, match="NaN or Inf"):
        M.solve(rows.local(b))


@several
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_schur_overflow_in_the_first_inner_step(dtype):
    # Unknown 0 is coupled to tiny diagonal entries, so the first product is about sqrt(m) * 1e38.
    m = 40
    A = sp.identity(m + 1, dtype=np.float64, format="lil") * 1.2e-38
    A[0, :] = A[:, 0] = 1
    rows = dist.RowLayout([1, m] + [0] * (SIZE - 2))
    M = dist.schur(distribute(sp.csr_matrix(A, dtype=dtype), rows), si.ilu0)
    with pytest.raises(ValueError, match="NaN or Inf"):
        M.solve(rows.local(np.ones(m + 1, dtype)))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ["ilut", "superlu"])
def test_factors_are_released(kind, name):
    alive = weakref.WeakSet()

    class Factors:
        accepts_blocks = True

        def __init__(self, a, nB=None):
            method, options = METHODS[name]
            self.M = method(a, **options) if nB is None else method(a, nB=nB, **options)
            alive.add(self)

        def solve(self, b):
            return self.M.solve(b)

    A = matrix()
    rows = layout(A.shape[0])
    D = distribute(A, rows)
    gc.collect()
    gc.disable()
    try:
        M = KINDS[kind](D, lambda a: Factors(a))
        M.solve(np.ones(rows.nloc))
        assert alive or not rows.nloc
        del M
        assert not alive
    finally:
        gc.enable()


def saddle_point(m):
    """Constraints with -1e-6 on the diagonal and couplings of size one after 2 m**2 other unknowns."""
    T = sp.diags([-1., 2., -1.], [-1, 0, 1], (m, m))
    d = sp.diags([1., -1.], [0, -1], (m, m))
    K, G = sp.kronsum(T, T), sp.vstack([sp.kron(sp.eye(m), d), sp.kron(d, sp.eye(m))])
    return sp.csr_matrix(sp.bmat([[sp.block_diag([K, K]), G], [G.T, -1e-6 * sp.eye(m * m)]]))


@several
@pytest.mark.parametrize("name", ["ilu0", "ilut", "superlu"])
def test_schur_with_a_process_of_constraints(name):
    # S_i of the last process is tiny beside its couplings.
    A = saddle_point(8)
    rows = layout(192, {0: 128} if SIZE == 2 else {0: 64, 1: 64})
    D = distribute(A, rows)
    method, options = METHODS[name] if name == "ilu0" else EXACT[name]
    b = rows.local(np.random.default_rng(0).random(192))
    steps = fgmres(D, b, dist.schur(D, method, inner=10, **options), restart=150)[1]
    assert steps is not None and steps <= 60


@several
def test_schur_with_interleaved_constraints():
    # Small pivots in B_i make S_i of some processes huge.
    p = np.arange(108).reshape(3, 36).T.ravel()
    A = saddle_point(6)[p][:, p]
    rows = layout(108)
    D = distribute(A, rows)
    b = D @ rows.local(np.random.default_rng(0).random(108))
    M = dist.schur(D, si.ilut, inner=10, droptol=1e-3, lfil=30)
    steps = fgmres(D, b, M, tol=1e-7, restart=150)[1]
    assert steps is not None and steps <= 60


@several
def test_multipliers_join_the_interface():
    # Without pivoting, full fill is exact only if the zero pivot is not in B.
    A = singular_interior("empty")
    rows = layout(A.shape[0])
    M = dist.schur(distribute(A, rows), si.ilut, inner=60, inner_tol=0, droptol=0., lfil=60,
                   schur_method=lambda S: si.superlu(S, droptol=0))
    assert M.n_interface == 2 * SIZE
    b = np.arange(1., A.shape[0] + 1)
    np.testing.assert_allclose(M.solve(rows.local(b)), rows.local(np.linalg.solve(A.toarray(), b)), rtol=1e-10)


@several
def test_real_factors_of_complex_rows():
    # The factors drop the imaginary part, the couplings of Schur must not.
    n = 2 * SIZE
    A = sp.csr_matrix(sp.eye(n) + 1j * sp.diags([.3, .3], [-1, 1], (n, n)))
    A[0, 0] = 2
    rows = layout(n)
    for real in (np.float32, np.float64):
        M = dist.schur(distribute(A, rows), lambda a: si.superlu(a.real.astype(real), droptol=0),
                       inner=60, inner_tol=0)
        x = M.solve(np.ones(rows.nloc, np.float32))
        assert M.dtype == x.dtype == np.result_type(real, np.complex64)
        y = np.linalg.solve(A.toarray(), np.ones(n))
        assert rows.norm(x - y[rows.rows]) <= 100 * np.finfo(real).eps * np.linalg.norm(y)


class DirectPartial:
    """A sparse direct solver that returns the Schur complement."""

    def __init__(self, A, nB):
        self.nB = nB
        self.E, self.F = A[nB:, :nB], A[:nB, nB:]
        self.B = splu(A[:nB, :nB].tocsc())
        self.S = A[nB:, nB:].toarray() - self.E @ self.B.solve(self.F.toarray())
        self.dtype = self.S.dtype

    def eliminate(self, b):
        w = self.B.solve(b[:self.nB])
        return w, b[self.nB:] - self.E @ w

    def back_substitute(self, w, y):
        return np.concatenate((w - self.B.solve(self.F @ y), y))


def direct(A, nB=None):
    return si.superlu(A, droptol=0) if nB is None else DirectPartial(A, nB)


def test_direct_schur_complement():
    A = matrix()
    rows = layout(60, {0: 20})
    M = dist.schur(distribute(A, rows), direct, inner=60, inner_tol=0)
    b = np.arange(60.)
    np.testing.assert_allclose(M.solve(rows.local(b)), rows.local(splu(A.tocsc()).solve(b)), rtol=1e-9)


def test_pcg():
    A = fd3d(9, 9, 5)
    rows = layout(A.shape[0], {1: 0})
    D = distribute(A, rows)
    B = rows.random(2, columns=3)
    for method in (si.ilu0, si.fsai0):
        M = dist.block_jacobi(D, method)
        X, info = dist.pcg(D, B, M=M, tol=1e-9)
        assert not info.any()
        assert rows.norm(D @ X - B) <= 1e-8 * rows.norm(B)
    assert not dist.pcg(D, B, M=dist.ras(D, si.ilu0, overlap=0))[1].any()

    class Nonsymmetric:
        is_symmetric = is_hermitian = False

        def __init__(self, a):
            self.solve = si.ilu0(a).solve

    for M in (dist.ras(D, si.ilu0), dist.schur(D, si.ilu0), dist.block_jacobi(D, Nonsymmetric),
              dist.ras(D, Nonsymmetric, overlap=0)):
        with pytest.raises(ValueError, match="Hermitian positive definite preconditioner"):
            dist.pcg(D, B, M=M)


class Fragile:
    """A local solver that fails on the last process at a chosen call."""

    def __init__(self, solver, failing_call, nan=False):
        self.solver, self.left, self.nan = solver, failing_call, nan

    def solve(self, b):
        self.left -= 1
        x = self.solver.solve(b)
        if self.left < 0 and RANK == SIZE - 1:
            if self.nan:
                return x * np.nan
            raise FloatingPointError("broken")
        return x


@pytest.mark.parametrize("call", range(4))
@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_local_failure_reaches_all(kind, nan, call):
    A = matrix()
    rows = layout(60)
    D = distribute(A, rows)
    M = KINDS[kind](D, lambda a: Fragile(si.ilut(a), call, nan))
    b = rows.random(3)
    with pytest.raises(ValueError if nan else FloatingPointError,
                       match=f"failed on rank {SIZE - 1}.*({'NaN' if nan else 'broken'})"):
        for _ in range(1 + call):
            M.solve(b)
    # All processes left at the same point.
    assert rows.sum(1) == SIZE


@several
@pytest.mark.parametrize("call", range(8))
def test_schur_solver_failure_reaches_all(call):
    rows = layout(60)
    M = dist.schur(distribute(matrix(), rows), si.ilut, inner_tol=0,
                   schur_method=lambda S: Fragile(si.ilut(S), call))
    with pytest.raises(FloatingPointError, match="broken"):
        for _ in range(2):
            M.solve(rows.random(3))
    assert rows.sum(1) == SIZE


@several
@pytest.mark.parametrize("step", ["begin", "scale", "direction", "expand", "products", "orthogonalize",
                                  "combine", "exchange"])
def test_memory_error_in_the_interface_solve(step, monkeypatch):
    from schurilu.distributed import _halo, _schur
    rows = layout(60)
    M = dist.schur(distribute(matrix(), rows), si.ilut)
    b = rows.random(3)
    x = M.solve(b)
    where, name = (_halo.Halo, "pack") if step == "exchange" else (_schur._Krylov, step)
    original = getattr(where, name)

    def full(*args):
        if RANK == SIZE - 1:
            raise MemoryError("full")
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(where, name, full)
        with pytest.raises(MemoryError, match=f"failed on rank {SIZE - 1}.*full"):
            M.solve(b)
    np.testing.assert_array_equal(M.solve(b), x)


@several
def test_memory_error_while_ras_packs(monkeypatch):
    from schurilu.distributed import _halo
    rows = layout(60)
    M = dist.ras(distribute(matrix(), rows), si.ilut)

    def full(*args):
        raise MemoryError("full")

    if RANK == 0:
        monkeypatch.setattr(_halo.Halo, "pack", full)
    with pytest.raises(MemoryError, match="RAS solve failed on rank 0.*full"):
        M.solve(rows.random(3))


class FailingNumPy:
    """NumPy with one function that fails on the last process."""

    def __init__(self, name, when=lambda *args: True):
        self._name, self._when = name, when

    def __getattr__(self, name):
        original = getattr(np, name)
        if name != self._name:
            return original

        def full(*args, **kwargs):
            if RANK == SIZE - 1 and self._when(*args):
                raise MemoryError("full")
            return original(*args, **kwargs)
        return full


@several
@pytest.mark.parametrize("name", ["zeros", "empty"])
@pytest.mark.parametrize("call", range(8))
def test_memory_error_for_the_small_arrays(monkeypatch, name, call):
    # The Hessenberg matrix and the reduction buffer among them.
    from schurilu.distributed import _schur
    rows = layout(60)
    M = dist.schur(distribute(matrix(), rows), si.ilut)
    b = rows.random(3)
    x = M.solve(b)
    left = [call]

    def when(*args):
        left[0] -= 1
        return left[0] == -1

    with monkeypatch.context() as patch:
        patch.setattr(_schur, "np", FailingNumPy(name, when))
        try:
            np.testing.assert_array_equal(M.solve(b), x)
            failed = 0
        except MemoryError as exc:
            assert f"failed on rank {SIZE - 1}" in str(exc) and "full" in str(exc)
            failed = 1
        assert rows.sum(failed) in (0, SIZE)
        assert call or failed    # the first allocation happens
    np.testing.assert_array_equal(M.solve(b), x)


@several
def test_ras_failures_before_the_messages(monkeypatch):
    from schurilu.distributed import _schwarz
    rows = layout(60)
    D = distribute(matrix(), rows)
    M = dist.ras(D, si.ilut)

    def full(*args):
        raise MemoryError("full")

    with monkeypatch.context() as patch:
        if RANK == 0:
            patch.setattr(_schwarz, "row_bytes", full)
        with pytest.raises(MemoryError, match="RAS input failed on rank 0"):
            M.solve(rows.random(3))
    monkeypatch.setattr(_schwarz, "np", FailingNumPy("concatenate"))
    with pytest.raises(MemoryError, match=f"overlap failed on rank {SIZE - 1}"):
        dist.ras(D, si.ilut)


def test_inner_steps_stop_at_the_interface():
    rows = layout(60)
    D = distribute(matrix(), rows)
    b = rows.random(3)
    options = dict(droptol=0., lfil=60, inner_tol=0)
    exact = dist.schur(D, si.ilut, inner=60, **options).solve(b)
    # All of these steps would need a Hessenberg matrix of several terabytes.
    x = dist.schur(D, si.ilut, inner=10**6, **options).solve(b)
    np.testing.assert_allclose(x, exact, rtol=1e-12)


@several
def test_overflow_in_one_column():
    # The product of the first column overflows and leaves infinities behind.
    rows = layout(60)
    M = dist.schur(distribute(matrix(), rows), si.ilut)
    B = rows.random(3, columns=3)
    expected = M.solve(B)
    product, calls = M._local.product, []

    def overflow(y, ghosts, dtype):
        w = product(y, ghosts, dtype)
        calls.append(1)
        if len(calls) == 2:
            w[:, 0] = np.inf
        return w

    M._local.product = overflow
    X = M.solve(B)
    np.testing.assert_allclose(X[:, 1:], expected[:, 1:], rtol=1e-12)
    assert np.isfinite(X[:, 0]).all()


@several
@pytest.mark.parametrize("kind", KINDS)
def test_messages_of_the_caller_stay_apart(kind):
    rows = layout(60)
    M = KINDS[kind](distribute(matrix(), rows), si.ilut)
    b = rows.random(3)
    x = M.solve(b)
    received = np.zeros(1000)
    pending = COMM.Irecv(received, MPI.ANY_SOURCE, MPI.ANY_TAG)
    np.testing.assert_array_equal(M.solve(b), x)
    COMM.Send(np.array([RANK + 1.]), (RANK + 1) % SIZE, 5)
    pending.Wait()
    assert received[0] == (RANK - 1) % SIZE + 1


@several
def test_overlap_rows_stay_apart_from_the_caller(monkeypatch):
    # Large rows travel in messages of their own.
    monkeypatch.setattr(_messages, "PIECE", 64 * SIZE)
    rows = layout(60)
    D = distribute(matrix(), rows)
    received = np.zeros(1 << 14)
    pending = COMM.Irecv(received, MPI.ANY_SOURCE, MPI.ANY_TAG)
    M = dist.ras(D, si.ilut, overlap=2)
    COMM.Send(np.array([RANK + 1.]), (RANK + 1) % SIZE, 5)
    pending.Wait()
    assert received[0] == (RANK - 1) % SIZE + 1
    monkeypatch.undo()
    b = rows.random(3)
    np.testing.assert_array_equal(M.solve(b), dist.ras(D, si.ilut, overlap=2).solve(b))


@pytest.mark.parametrize("method, options", METHODS.values(), ids=list(METHODS))
@pytest.mark.parametrize("kind", KINDS)
def test_distributed_matrix(kind, method, options):
    A = matrix()
    rows = layout(60)
    b = rows.random(3)
    x, y = (KINDS[kind](D, method, **options).solve(b)
            for D in (distribute(A, rows), dist.matrix(A[rows.rows], layout=rows)))
    np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tensors", [False, True])
def test_solver_that_reuses_its_output(kind, tensors):
    A = matrix()
    rows = layout(60)
    D = device_operator(A, rows)[0] if tensors else distribute(A, rows)

    class Reuse:
        def __init__(self, a):
            self.inverse = np.linalg.inv(a._dense.numpy() if tensors else a.toarray())
            self.out = np.zeros(len(self.inverse))

        def solve(self, b):
            self.out[:] = self.inverse @ np.asarray(b)
            return torch.from_numpy(self.out) if tensors else self.out

    if tensors:
        torch = pytest.importorskip("torch")
    M = KINDS[kind](D, Reuse)
    exact = KINDS[kind](distribute(A, rows), lambda a: si.superlu(a, droptol=0))
    for shape in ((), (1,), (3,)):
        b, c = (np.random.default_rng([s, RANK]).random((rows.nloc, *shape)) for s in range(2))
        x = M.solve(torch.from_numpy(b) if tensors else b)
        M.solve(torch.from_numpy(c) if tensors else c)
        np.testing.assert_allclose(np.asarray(x), exact.solve(b), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tensors", [False, True])
def test_overflow_in_the_conversion_of_a_result(kind, tensors):
    A = matrix(dtype=np.float32)
    rows = layout(60)
    D = device_operator(A, rows)[0] if tensors else distribute(A, rows)

    class Wide:
        dtype = np.dtype(np.float32)

        def __init__(self, a):
            pass

        def solve(self, b):
            return 1e30 * (b.double() if tensors else b.astype(float))

    b = np.full(rows.nloc, 1e20, np.float32)
    M = KINDS[kind](D, Wide)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="NaN or Inf"):
        M.solve(pytest.importorskip("torch").from_numpy(b) if tensors else b)


@pytest.mark.parametrize("kind", KINDS)
def test_dtype_of_the_factors(kind):
    # The middle processes have no interior unknowns.
    counts = {r: 2 for r in range(1, SIZE - 1)}
    counts[0] = 20
    rows = layout(60, counts)
    A = sp.diags([-1., 4., -1.], [-1, 0, 1], (60, 60), format="csr")
    M = KINDS[kind](distribute(A, rows), si.ilut, dtype=np.float32)
    assert M.dtype == np.float32
    assert M.solve(np.ones(rows.nloc, np.float32)).dtype == np.float32
    assert M.solve(np.ones(rows.nloc)).dtype == np.float64


def test_schur_method_without_a_schur_complement():
    D = distribute(matrix(), layout(60))
    for method in (si.iluc, si.ilutp, si.superlu, lambda a: si.ilut(a)):
        with pytest.raises(TypeError, match="schur_method needs a method with an nB"):
            dist.schur(D, method, schur_method=si.ilut)


@pytest.mark.parametrize("kind", KINDS)
def test_setup_failure_reaches_all(kind):
    A = matrix().tolil()
    A[59] = 0    # an empty row on the last process
    rows = layout(60)
    D = distribute(A.tocsr(), rows)
    with pytest.raises(RuntimeError, match=r"local factorization failed on rank \d.*singular"):
        KINDS[kind](D, si.superlu)

    def method(a):
        if RANK == SIZE - 1:
            raise KeyError("mine")
        return si.ilut(a)

    with pytest.raises(RuntimeError, match="KeyError"):
        KINDS[kind](D, method)
    with pytest.raises(TypeError, match="method"):
        KINDS[kind](D, 3)
    with pytest.raises(TypeError):
        KINDS[kind](D, lambda a: object())


@pytest.mark.parametrize("kind", KINDS)
def test_inputs(kind):
    rows = layout(60)
    D = distribute(matrix(), rows)
    M = KINDS[kind](D, si.ilut)
    b = rows.random(3)
    old = b.copy()
    M.solve(b)
    np.testing.assert_array_equal(b, old)
    assert M.solve(np.ones(rows.nloc, int)).dtype == np.float64
    assert M.solve(b + 1j).dtype == np.complex128
    np.testing.assert_allclose(M.solve(1j * b), 1j * M.solve(b), rtol=1e-2)
    np.testing.assert_array_equal(M.solve(np.zeros(rows.nloc)), 0)
    last = RANK == SIZE - 1
    with pytest.raises(ValueError, match="local rows"):
        M.solve(b[:-1] if last else b)
    with pytest.raises(ValueError, match="finite"):
        M.solve(b * np.nan if last else b)
    if SIZE > 1:
        with pytest.raises(ValueError, match="same on all ranks"):
            M.solve(np.ones((rows.nloc, 3 if last else 2)))
        with pytest.raises(ValueError, match="same on all ranks"):
            M.solve(b.astype(np.complex128 if last else np.float64))
    with pytest.raises(TypeError, match="local rows"):
        KINDS[kind](dist.RowOperator(rows, lambda x: x), si.ilut)
    with pytest.raises(TypeError, match="RowLayout"):
        KINDS[kind](matrix(), si.ilut)
    with pytest.raises(TypeError, match="nB"):
        KINDS[kind](D, si.ilut, nB=3)


def test_overlap_option():
    rows = layout(60)
    D = distribute(matrix(), rows)
    for overlap, error in ((-1, ValueError), (1.5, TypeError)):
        with pytest.raises(error):
            dist.ras(D, si.ilut, overlap=overlap)
    if SIZE > 1:
        with pytest.raises(ValueError, match="same on all ranks"):
            dist.ras(D, si.ilut, overlap=RANK)


@pytest.mark.parametrize("name", list(METHODS) + ["fsai0"])
def test_serial_factorization_names_ras(name):
    D = distribute(matrix(), layout(60))
    with pytest.raises(TypeError, match=r"distributed\.ras"):
        getattr(si, name)(D)


def test_dense_rows_and_duplicates():
    A = matrix()
    rows = layout(60)
    b = rows.random(3)
    local = A[rows.rows].tocoo()
    twice = sp.csr_matrix((np.repeat(local.data / 2, 2), np.repeat(local.col, 2),
                           2 * A[rows.rows].indptr), shape=local.shape)
    for kind in KINDS.values():
        x = kind(distribute(A, rows), si.ilut).solve(b)
        for form in (local.toarray(), twice):
            D = dist.RowOperator.from_local_matrix(rows, form)
            np.testing.assert_allclose(kind(D, si.ilut).solve(b), x, rtol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_duplicates_are_summed_in_double_precision(kind):
    rows = layout(3 * SIZE)
    i = np.arange(rows.start, rows.stop)
    twice = sp.csr_matrix((np.tile(np.array([1e8, 2, -1e8], np.float32), rows.nloc), np.repeat(i, 3),
                           3 * np.arange(rows.nloc + 1)), shape=(rows.nloc, rows.n))
    M = KINDS[kind](dist.RowOperator.from_local_matrix(rows, twice), si.ilut)
    np.testing.assert_array_equal(M.solve(np.ones(rows.nloc, np.float32)), .5)


@pytest.mark.parametrize("kind", KINDS)
def test_nonfinite_rows(kind):
    A = matrix().tolil()
    A[59, 0] = np.nan    # couples the last process to the first
    with pytest.raises(ValueError, match="failed on rank.*finite"):
        KINDS[kind](distribute(A.tocsr(), layout(60)), si.ilut)


@pytest.mark.parametrize("kind", KINDS)
def test_parallel_factors(kind):
    torch = pytest.importorskip("torch")
    try:
        from schurilu import parallel as sip
    except ImportError as exc:    # pure Python wheel
        pytest.skip(str(exc))
    A = fd3d(8, 8, 8)
    rows = layout(A.shape[0])
    D = distribute(A, rows)
    B = rows.random(5, columns=3)
    for name in ("ilu0", "iluk", "ilut"):
        X = KINDS[kind](D, getattr(si, name)).solve(B)
        P = KINDS[kind](D, getattr(sip, name))
        np.testing.assert_allclose(P.solve(B), X, rtol=1e-9)
        y = P.solve(torch.from_numpy(B[:, 0].copy()))
        assert isinstance(y, torch.Tensor)
        np.testing.assert_allclose(y.numpy(), X[:, 0], rtol=1e-9)
        for ordering in ("nd", "multicolor"):
            M = KINDS[kind](D, getattr(sip, name), ordering=ordering)
            assert fgmres(D, B[:, 0], M)[1] < 40
    for method in (sip.arms, sip.GeMSLR):
        assert fgmres(D, B[:, 0], KINDS[kind](D, method))[1] < 40


def device_operator(A, rows):
    """A distributed matrix whose vectors are tensors, as on a GPU, but on the CPU."""
    torch = pytest.importorskip("torch")

    class Matrix:
        tensors = True

        def __init__(self, a, device):
            self._matrix, self.device, self.shape = a, device, a.shape
            self._dense = torch.from_numpy(a.toarray())
            self.dtype = a.dtype

        def __matmul__(self, x):
            dtype = torch.promote_types(self._dense.dtype, x.dtype)
            return self._dense.to(dtype) @ x.to(dtype)

    class Factors:
        def __init__(self, A, nB=None):
            assert type(A) is Matrix    # S as well
            a = A._dense
            n = self.n = a.shape[0]
            self.shape, self.dtype, self.nB = (n, n), a.dtype, nB
            k = n if nB is None else nB
            self.B, self.E, self.F = a[:k, :k], a[k:, :k], a[:k, k:]
            # A sparse tensor does not promote its dtype in a product.
            self.S = (a[k:, k:] - self.E @ torch.linalg.solve(self.B, self.F)).to_sparse_csr()

        def _solve(self, b):
            return torch.linalg.solve(self.B.to(b.dtype), b)

        def solve(self, b):
            assert isinstance(b, torch.Tensor)
            return self._solve(b)

        def eliminate(self, b):
            w = self._solve(b[:self.nB])
            return w, b[self.nB:] - self.E.to(w.dtype) @ w

        def back_substitute(self, w, y):
            return torch.cat((w - self._solve(self.F.to(y.dtype) @ y), y))

    D = distribute(A, rows)
    D.device, D.local = "cpu", Matrix(A[rows.rows][:, rows.rows], "cpu")
    return D, Factors


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("counts", [None, {0: 0, 1: 7}])
@pytest.mark.parametrize("kind", list(KINDS) + ["implicit schur"])
def test_tensors(kind, counts, dtype):
    torch = pytest.importorskip("torch")
    A = matrix(dtype=dtype)
    rows = layout(60, counts)
    D, method = device_operator(A, rows)
    if kind == "implicit schur":
        make, method = dist.schur, lambda a, Factors=method: Factors(a)
    else:
        make = KINDS[kind]
    M = make(D, method)
    exact = make(distribute(A, rows), direct if kind == "schur" else lambda a: si.superlu(a, droptol=0))
    B = np.random.default_rng(3).random((rows.nloc, 3)).astype(dtype)
    tol = 1e-4 if dtype == np.float32 else 1e-9
    for b in (B, B[:, 0], B[:, :1], B[:, :0]):
        x = M.solve(torch.from_numpy(b.copy()))
        assert isinstance(x, torch.Tensor)
        np.testing.assert_allclose(x.numpy(), exact.solve(b), rtol=tol, atol=tol)
        assert x.numpy().dtype == dtype
    with pytest.raises(TypeError, match="tensor on cpu"):
        M.solve(B)
    with pytest.raises(ValueError, match="finite"):
        M.solve(torch.from_numpy(B * (np.nan if RANK == SIZE - 1 else 1)))


def test_schur_inside_autocast():
    # Autocast would run the products of the interface solve in half precision.
    torch = pytest.importorskip("torch")
    A = matrix(dtype=np.float32)
    rows = layout(60)
    D, Factors = device_operator(A, rows)

    class Exact(Factors):
        def eliminate(self, b):
            with torch.autocast("cpu", enabled=False):
                return super().eliminate(b)

        def back_substitute(self, w, y):
            with torch.autocast("cpu", enabled=False):
                return super().back_substitute(w, y)
    M = dist.schur(D, lambda A, nB=None: Exact(A, nB))
    b = torch.from_numpy(rows.random(4, 2).astype(np.float32))
    x = M.solve(b)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = M.solve(b)
    assert torch.equal(x, y)


@pytest.mark.parametrize("kind", list(KINDS) + ["implicit schur"])
def test_tensors_with_another_default_device(kind):
    torch = pytest.importorskip("torch")
    rows = layout(60)
    D, method = device_operator(matrix(), rows)
    if kind == "implicit schur":
        make, method = dist.schur, lambda a, Factors=method: Factors(a)
    else:
        make = KINDS[kind]
    B = torch.from_numpy(rows.random(3, columns=2))
    expected = make(D, method).solve(B)
    torch.set_default_device("meta")
    try:
        x = make(D, method).solve(B)
    finally:
        torch.set_default_device(None)
    assert torch.equal(x, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
@pytest.mark.parametrize("kind", KINDS)
def test_tensors_wider_than_the_factors(kind, dtype):
    torch = pytest.importorskip("torch")
    A = matrix(dtype=dtype)
    rows = layout(60)
    D, method = device_operator(A, rows)
    M = KINDS[kind](D, method)
    exact = KINDS[kind](distribute(A, rows), si.ilut, droptol=0., lfil=60)
    B = rows.random(3, columns=3) + 1j * rows.random(4, columns=3)
    # Return to the dtype of the factors in between.
    for wide in (np.complex128, dtype, np.float64, np.complex128):
        dt = np.result_type(wide, dtype)
        b = (B if np.dtype(wide).kind == "c" else B.real).astype(wide)
        for x in (b, b[:, 0]):
            y = M.solve(torch.from_numpy(x.copy())).numpy()
            assert y.dtype == dt
            np.testing.assert_allclose(y, exact.solve(x), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tensors", [False, True])
def test_complex_result_in_a_real_solve(kind, tensors):
    A = matrix()
    rows = layout(60)
    D = distribute(A, rows)

    class Rotate:
        def __init__(self, a):
            pass

        def solve(self, b):
            return 1j * b

    if tensors:
        torch = pytest.importorskip("torch")
        D = device_operator(A, rows)[0]
    M = KINDS[kind](D, Rotate)
    b = rows.random(3)
    with pytest.raises(TypeError, match="complex values in a real solve"):
        M.solve(torch.from_numpy(b) if tensors else b)
    z = M.solve(torch.from_numpy(b + 0j) if tensors else b + 0j)
    assert np.asarray(z).dtype == np.complex128


@pytest.mark.parametrize("counts", ["even", "first", "last"])
@pytest.mark.parametrize("solver", ["pcg", "fgmres"])
def test_mixed_precision(solver, counts):
    """si.mixed goes into the local solvers. All processes refuse it around the whole one."""
    A = fd3d(6, 6, 6).tocsr()
    n, method = A.shape[0], {"pcg": si.fsai0, "fgmres": si.ilu0}[solver]
    rows = dist.RowLayout.from_global_size(n, COMM)
    if counts != "even":
        rows = dist.RowLayout([n * (r == (0 if counts == "first" else SIZE - 1)) for r in range(SIZE)], COMM)
    D = dist.matrix(A[rows.rows], layout=rows)
    full = np.random.default_rng(0).standard_normal(n)
    b, steps = rows.local(full), []
    for local in (method, lambda B: si.mixed(method(B.astype(np.float32)))):
        norms: list = []
        P = dist.block_jacobi(D, local)
        x, info = getattr(si, solver)(D, b, M=P, tol=1e-9, callback=norms.append)
        assert info == 0
        assert np.linalg.norm(full - A @ rows.allgather(x)) <= 1.001e-9 * np.linalg.norm(full)
        steps.append(len(norms))
    assert abs(steps[0] - steps[1]) <= 1
    for whole in (P, dist.ras(D, method)):
        with pytest.raises(TypeError, match="local solvers"):
            si.mixed(whole)
