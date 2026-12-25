"""Parallel setup: nested dissection by pieces, separator chains, the native permutation.

Every schedule here changes only which thread computes a row, never the arithmetic,
so factors, solves and orderings must equal the serial ones bit for bit.
"""
import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
from schurilu import parallel
from schurilu._operators import csr
from schurilu.utils import fd3d

THREADS = (1, 2, 4)


@pytest.fixture
def threads():
    before = torch.get_num_threads()

    def each(values=THREADS):
        for t in values:
            torch.set_num_threads(t)
            yield t

    try:
        yield each
    finally:
        torch.set_num_threads(before)


def _pattern(A) -> tuple[np.ndarray, np.ndarray]:
    ptr, cols, _ = csr(A, np.float64)
    return ptr, cols


def _graphs():
    line = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(90, 90))
    yield "fd3d", fd3d(20, 17, 9)
    yield "lap2d", sparse.kronsum(line, line, format="csr")
    rng = np.random.default_rng(3)
    R = sparse.random(3000, 3000, density=4 / 3000, random_state=rng, format="csr")
    yield "random", (R + R.T + sparse.eye(3000)).tocsr()
    yield "blocks", sparse.block_diag([fd3d(8, 8, 8)] * 5 + [sparse.eye(40)], format="csr")
    yield "empty", sparse.csr_matrix((0, 0))
    yield "one", sparse.csr_matrix(np.eye(1))
    yield "diagonal", sparse.eye(700, format="csr")


@pytest.mark.parametrize("name, A", list(_graphs()))
@pytest.mark.parametrize("leaf", [8, 64])
def test_nested_dissection_matches_serial(name, A, leaf, threads):
    A = A.tocsr()
    expected = si.nested_dissection(A, leaf_size=leaf, backend="cpp")
    ptr, cols = _pattern(A)
    for _ in threads((1, 2, 3, 4)):
        got = parallel._runtime.nested_dissection(ptr, cols, A.shape[0], leaf)
        assert got.dtype == np.int64
        np.testing.assert_array_equal(got, expected)


def test_nd_ordering_uses_the_serial_permutation(threads):
    A = fd3d(18, 18, 18)
    nB = A.shape[0] - 300
    expected = si.nested_dissection(A[:nB, :nB], leaf_size=64, backend="cpp")
    for _ in threads():
        M = parallel.ilu0(A, nB=nB, ordering="nd")
        np.testing.assert_array_equal(M.p[:nB], expected)
        np.testing.assert_array_equal(M.p[nB:], np.arange(nB, A.shape[0]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_permute_matches_scipy(dtype, threads):
    rng = np.random.default_rng(5)
    for n in (0, 1, 9, 4000):
        A = sparse.random(n, n, density=min(1.0, 6 / max(n, 1)), random_state=rng,
                          format="csr").astype(dtype)
        A = (A + sparse.eye(n, dtype=dtype)).tocsr()
        A.sum_duplicates()
        A.sort_indices()
        p = rng.permutation(n)
        R = A[p][:, p].tocsr()
        R.sort_indices()
        for _ in threads():
            B = parallel._permute(A, p)
            assert B.dtype == R.dtype and B.has_sorted_indices
            np.testing.assert_array_equal(B.indptr, R.indptr)
            np.testing.assert_array_equal(B.indices, R.indices)
            np.testing.assert_array_equal(B.data, R.data)


@pytest.mark.parametrize("p", [[0, 0, 1], [0, 1, 3], [0, 1]])
def test_permute_rejects_bad_permutations(p):
    A = sparse.eye(3, format="csr")
    ptr, cols, values = csr(A, np.float64)
    with pytest.raises(ValueError):
        parallel._runtime.permute(ptr, cols, values, 3, np.asarray(p, dtype=np.int64))


def _factors_equal(f, g):
    np.testing.assert_array_equal(f.D, g.D)
    assert (f.n_pivot_replaced, f.first_pivot_replaced) == (g.n_pivot_replaced, g.first_pivot_replaced)
    for name in ("L", "U", "S"):
        X, Y = getattr(f, name), getattr(g, name)
        if X is None:
            assert Y is None
            continue
        np.testing.assert_array_equal(X.indptr, Y.indptr)
        np.testing.assert_array_equal(X.indices, Y.indices)
        np.testing.assert_array_equal(X.data, Y.data)


def _nd(A, nB):
    p = np.concatenate((si.nested_dissection(A[:nB, :nB], leaf_size=64, backend="cpp"),
                        np.arange(nB, A.shape[0])))
    B = A[p][:, p].tocsr()
    B.sort_indices()
    return B


FILL = [
    ("ilut", dict(droptol=0.01, lfil=8)),
    ("ilut", dict(droptol=0.001, lfil=20, modified=True)),
    ("iluk", dict(lfil=1)),
    ("iluk", dict(lfil=2, modified=True)),
]


@pytest.mark.parametrize("name, kw", FILL)
@pytest.mark.parametrize("schur", [False, True])
def test_separator_chains_match_serial(name, kw, schur, threads):
    A = fd3d(24, 24, 24)
    A.data[::7] *= 1.3  # make it nonsymmetric
    n = A.shape[0]
    nB = n - 500 if schur else n
    B = _nd(A, nB)
    groups, chains, heights, rows = parallel._runtime._subdomains(*_pattern(B), n, nB)
    assert groups >= 3 and chains > 3 and heights >= 3 and rows > 0
    ref = getattr(si, name)(B, nB=nB, backend="cpp", **kw)
    b = np.cos(np.arange(n))
    X = np.column_stack([b, np.sin(np.arange(n))])
    x_ref = ref.solve(b)
    X_ref = np.column_stack([ref.solve(X[:, k].copy()) for k in range(X.shape[1])])
    for t in threads():
        M = getattr(parallel, name)(B, nB=nB, **kw)
        if t > 1:
            assert M.setup_widths and M.setup_widths[0].size
        _factors_equal(M.factor, ref)
        np.testing.assert_array_equal(M(b), x_ref)
        np.testing.assert_array_equal(M(X), X_ref)
        # The serial factor through the parallel solve (its own chain schedule).
        P = parallel.prepare(ref, readonly=False)
        np.testing.assert_array_equal(P(b), x_ref)


def _forest(seed=0):
    """Three trees whose separators, run chain by chain, would form too long a path:
    a path, a Y (two branches joined by a long stem) and another path."""
    rng = np.random.default_rng(seed)
    blocks = []

    def path(m):
        return sparse.diags([rng.uniform(-1, -0.5, m - 1), rng.uniform(3, 4, m),
                             rng.uniform(-1, -0.5, m - 1)], [-1, 0, 1], format="lil")

    blocks.append(path(5000))
    b, stem = 1500, 2000
    Y = sparse.block_diag([path(b), path(b), path(stem)], format="lil")
    Y[2 * b, b - 1] = Y[b - 1, 2 * b] = -0.5
    Y[2 * b, 2 * b - 1] = Y[2 * b - 1, 2 * b] = -0.25
    blocks.append(Y)
    blocks.append(path(5000))
    return sparse.block_diag(blocks, format="csr")


@pytest.mark.parametrize("name, kw", FILL)
def test_forest_of_trees_matches_serial(name, kw, threads):
    A = _forest()
    n = A.shape[0]
    assert parallel._runtime._subdomains(*_pattern(A), n, n) == (3, 0, 0, 0)
    ref = getattr(si, name)(A, backend="cpp", **kw)
    b = np.linspace(-1, 1, n)
    x_ref = ref.solve(b)
    for t in threads():
        M = getattr(parallel, name)(A, **kw)
        _factors_equal(M.factor, ref)
        np.testing.assert_array_equal(M(b), x_ref)
        np.testing.assert_array_equal(parallel.prepare(ref, readonly=False)(b), x_ref)


def test_small_or_single_tree_has_no_subdomains():
    line = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(6000, 6000), format="csr")
    assert parallel._runtime._subdomains(*_pattern(line), 6000, 6000) == (0, 0, 0, 0)
    small = fd3d(10, 10, 10)
    assert parallel._runtime._subdomains(*_pattern(small), 1000, 1000) == (0, 0, 0, 0)


def test_row_pool_survives_many_factorizations(threads):
    # Rows live in per-thread blocks keyed by the factorization; reusing threads across
    # factorizations (and growing past one block) must not mix storage.
    A = _nd(fd3d(20, 20, 20), 8000)
    ref = si.iluk(A, lfil=3, backend="cpp")
    for _ in threads((4, 2, 4)):
        for _ in range(3):
            _factors_equal(parallel.iluk(A, lfil=3).factor, ref)


def _line(m):
    return sparse.diags([-1.0, 2.5, -1.0], [-1, 0, 1], shape=(m, m), format="csr")


def _empty_rows():
    A = fd3d(18, 18, 18).tolil()
    A[[5, 700, 3000], :] = 0
    return A.tocsr()


CORNERS = [
    ("empty", lambda: sparse.csr_matrix((0, 0)), lambda n: 0),
    ("one", lambda: sparse.csr_matrix(np.array([[2.0]])), lambda n: n),
    ("one_all_schur", lambda: sparse.csr_matrix(np.array([[2.0]])), lambda n: 0),
    ("empty_rows", _empty_rows, lambda n: n),
    ("empty_rows_partial", _empty_rows, lambda n: n - 400),
    ("all_schur", lambda: fd3d(18, 18, 18), lambda n: 0),
    ("one_tree", lambda: _line(10000), lambda n: n),
    ("two_trees", lambda: sparse.block_diag([_line(5000)] * 2, format="csr"), lambda n: n),
    ("small_trees", lambda: sparse.block_diag([_line(1300)] * 4, format="csr"), lambda n: n),
    ("identity", lambda: sparse.eye(6000, format="csr"), lambda n: n),
]


@pytest.mark.parametrize("label, make, part", CORNERS, ids=[c[0] for c in CORNERS])
@pytest.mark.parametrize("ordering", ["wavefront", "nd", "multicolor"])
def test_corner_cases_match_serial(label, make, part, ordering, threads):
    A = make()
    n = A.shape[0]
    nB = part(n)
    b = np.cos(np.arange(n))
    for name, kw in (("ilut", dict(droptol=1e-2, lfil=10)), ("iluk", dict(lfil=1)), ("ilu0", {})):
        first = None
        for _ in threads():
            with np.errstate(all="ignore"), pytest.warns() if label.startswith("empty_rows") else _nothing():
                M = getattr(parallel, name)(A, nB=nB, ordering=ordering, **kw)
            if first is None:
                B = A[M.p][:, M.p].tocsr()
                B.sort_indices()
                with np.errstate(all="ignore"), pytest.warns() if label.startswith("empty_rows") else _nothing():
                    ref = getattr(si, name)(B, nB=nB, backend="cpp", **kw)
                first = M.p
            np.testing.assert_array_equal(M.p, first)
            _factors_equal(M.factor, ref)
            if n:
                x = M(b)
                np.testing.assert_array_equal(x[M.p], ref.solve(b[M.p]))


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
