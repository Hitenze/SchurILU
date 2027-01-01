"""MPI row contracts, including single-rank failure injection."""

import faulthandler
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu.distributed import RowLayout, RowOperator, as_row_operator


COMM = MPI.COMM_WORLD
RANK = COMM.rank
SIZE = COMM.size


@pytest.mark.parametrize("n", [0, 1, 11])
@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64, np.complex128])
def test_collect_rows(n, dtype):
    rows = RowLayout.from_global_size(n)
    assert rows.n == n
    assert rows.start == n * RANK // SIZE
    assert rows.stop == n * (RANK + 1) // SIZE
    assert rows.compatible(RowLayout.from_local_size(rows.nloc, comm=COMM))
    full = np.arange(n * 6).reshape(n, 6).astype(dtype)
    for arr in (full[:, 0], full[:, :0], full[:, :1], full[:, ::2]):
        local = rows.local(arr)
        assert not np.shares_memory(local, arr)
        assert local.flags.c_contiguous
        assert local.dtype == dtype
        np.testing.assert_array_equal(local, arr[rows.rows])
        root = SIZE - 1
        gathered = rows.gather(local, root=root)
        if RANK == root:
            np.testing.assert_array_equal(gathered, arr)
        else:
            assert gathered is None
        np.testing.assert_array_equal(rows.scatter(gathered, root=root), local)
        np.testing.assert_array_equal(rows.allgather(local), arr)


def test_random_and_reductions():
    rows = RowLayout.from_local_size(RANK + 1)
    assert rows.counts == tuple(range(1, SIZE + 1))
    assert rows.offsets[-1] == SIZE * (SIZE + 1) // 2
    for k in (None, 0, 1, 7):
        shape = rows.n if k is None else (rows.n, k)
        rng = np.random.default_rng(41)
        np.testing.assert_array_equal(rows.random(41, k), rng.random(shape)[rows.rows])
    x = rows.random(9, 2) + 2j * rows.random(4, 2)
    y = rows.random(21) + 1j
    X = rows.allgather(x)
    Y = rows.allgather(y)
    np.testing.assert_allclose(rows.dot(x, y), X.conj().T @ Y)
    np.testing.assert_allclose(rows.dot(y, y), np.vdot(Y, Y))
    np.testing.assert_allclose(rows.norm(x), np.linalg.norm(X))
    np.testing.assert_allclose(rows.column_norms(x), np.linalg.norm(X, axis=0))
    np.testing.assert_allclose(rows.norm(y), np.linalg.norm(Y))
    assert rows.max(RANK) == SIZE - 1
    assert rows.sum(True) == SIZE
    assert rows.sum(RANK + 1) == rows.n
    assert rows.norm(np.zeros(rows.nloc)) == 0
    for scale in (1e-280, 1e280):
        np.testing.assert_allclose(rows.column_norms(x * scale) / scale, np.linalg.norm(X, axis=0))


def test_scaled_norm_with_underflow_traps():
    rows = RowLayout.from_global_size(2)
    v = rows.local(np.array([1., 1.e-200j]))
    X = np.column_stack([v, v*1.e100])
    with np.errstate(under="raise"):
        assert rows.norm(v) == 1.
        np.testing.assert_array_equal(rows.column_norms(X), [1., 1.e100])


@pytest.mark.parametrize("sparse", [False, True])
def test_rectangular_with_empty_partitions(sparse):
    rows = RowLayout.from_global_size(1)
    cols = RowLayout.from_global_size(7)
    matrix = np.arange(7)[None, :] + 1j
    part = matrix[rows.rows]
    A = RowOperator.from_local_matrix(rows, sp.csr_matrix(part) if sparse else part,
                                      column_layout=cols)
    assert A.shape == matrix.shape
    assert A.dtype == matrix.dtype
    x = np.arange(7.)
    y = np.array([3j])
    np.testing.assert_allclose(A @ cols.local(x), rows.local(matrix @ x))
    for B in (y, y[:, None], np.column_stack([y, -y])):
        np.testing.assert_allclose(A.H @ rows.local(B), cols.local(matrix.conj().T @ B))
        np.testing.assert_allclose(A.T @ rows.local(B), cols.local(matrix.T @ B))
    np.testing.assert_allclose(A.rmatvec(rows.local(y)), cols.local(matrix.conj().T @ y))
    np.testing.assert_allclose(A.rmatmat(rows.local(y[:, None])), cols.local(matrix.conj().T @ y[:, None]))
    with pytest.raises(ValueError, match="identical"):
        as_row_operator(A)


def test_matrix_free():
    rows = RowLayout.from_global_size(9)
    buf = np.zeros(rows.nloc)

    def product(x):
        buf[:] = 2 * x
        return buf

    A = RowOperator(rows, product, rmatvec=product)
    assert as_row_operator(A) is A
    B = rows.random(1, 3)
    old = B.copy()
    np.testing.assert_array_equal(A.matmat(B), 2 * B)
    np.testing.assert_array_equal(A.T @ B[:, :1], 2 * B[:, :1])
    np.testing.assert_array_equal(A.H @ B[:, :0], B[:, :0])
    np.testing.assert_array_equal(A.matvec(B[:, 0]), 2 * B[:, 0])
    np.testing.assert_array_equal(old, B)
    duck = SimpleNamespace(layout=rows, shape=A.shape, dtype=float, matvec=product)
    np.testing.assert_array_equal(as_row_operator(duck) @ B, 2 * B)
    duck2 = SimpleNamespace(layout=rows, shape=A.shape, dtype=float, __matmul__=lambda x: 3*x)
    np.testing.assert_array_equal(as_row_operator(duck2) @ B, 3 * B)
    no_reverse = RowOperator(rows, product)
    with pytest.raises(NotImplementedError):
        no_reverse.rmatvec(B[:, 0])
    with pytest.raises(NotImplementedError):
        _ = no_reverse.T


def test_subcommunicator():
    group = COMM.Split(RANK % 2, key=SIZE-RANK)
    try:
        rows = RowLayout.from_local_size(group.rank, group)
        assert rows.n == group.size * (group.size - 1) // 2
        assert rows.sum(1) == group.size
        assert rows.max(group.rank) == group.size - 1
        A = RowOperator(rows, lambda x: x)
        with pytest.raises(ValueError, match="comm"):
            as_row_operator(A, comm=COMM)
        rows.require_same(RANK % 2)
    finally:
        group.Free()


def test_bad_arguments():
    rows = RowLayout.from_global_size(7)
    with pytest.raises(ValueError, match="row count"):
        RowLayout([1] * (SIZE - 1))
    with pytest.raises(OverflowError):
        RowLayout.from_global_size(np.iinfo(np.intp).max + 1)
    with pytest.raises(TypeError, match="communicator"):
        RowLayout.from_global_size(1, comm=True)
    with pytest.raises(ValueError, match="intracommunicator"):
        RowLayout.from_global_size(1, comm=MPI.COMM_NULL)
    with pytest.raises(ValueError, match="root"):
        rows.gather(rows.random(), root=SIZE)
    with pytest.raises(TypeError, match="dtype"):
        rows.allgather(np.full(rows.nloc, "test"))
    with pytest.raises(TypeError, match="real"):
        rows.max(2j)
    with pytest.raises(ValueError, match="matrix"):
        rows.column_norms(rows.random())
    with pytest.raises(ValueError, match="finite"):
        rows.norm(np.full(rows.nloc, np.inf))
    with pytest.raises(ValueError, match="scatter"):
        rows.scatter(None)
    with pytest.raises(TypeError, match="dtype"):
        RowOperator(rows, lambda x: x, dtype=bool)
    with pytest.raises(TypeError, match="callable"):
        RowOperator(rows, None)
    with pytest.raises(ValueError, match="rmatvec"):
        RowOperator(rows, lambda x: x, rmatmat=lambda x: x)
    with pytest.raises(ValueError, match="matrix shape"):
        RowOperator.from_local_matrix(rows, np.zeros((rows.nloc, rows.n + 1)))


def test_one_rank_throws():
    rows = RowLayout.from_global_size(2 * SIZE)
    fail = RANK == SIZE-1
    with pytest.raises(TypeError, match=f"rank {SIZE-1}"):
        RowLayout.from_local_size(True if fail else 2)
    with pytest.raises(ValueError, match=f"rank {SIZE-1}"):
        rows.agree(ValueError("injected") if fail else None)
    with pytest.raises(ValueError, match="local rows"):
        RowOperator(rows, lambda x: x) @ np.ones(1 if fail else 2)
    with pytest.raises(ValueError, match="result shape"):
        RowOperator(rows, lambda x: x[:-1] if fail else x) @ rows.random()
    with pytest.raises(ValueError, match="finite"):
        RowOperator(rows, lambda x: x * (np.nan if fail else 1.)) @ rows.random()
    with pytest.raises(TypeError, match="complex"):
        RowOperator(rows, lambda x: x * 1j if fail else x) @ rows.random()
    with pytest.raises(TypeError, match="RowLayout"):
        A = RowOperator(rows, lambda x: x)
        as_row_operator(None if fail else A)

    def bad(x):
        if fail:
            raise ArithmeticError("injected")
        return x
    with pytest.raises(RuntimeError, match="injected"):
        RowOperator(rows, bad) @ rows.random(0, 3)

    # All ranks have escaped the failed operations and can communicate again.
    assert rows.sum(1) == SIZE


@pytest.mark.skipif(SIZE < 2, reason="requires distinct ranks")
def test_rank_disagreements():
    rows = RowLayout.from_global_size(7)
    with pytest.raises(ValueError, match="same on all ranks"):
        RowLayout.from_global_size(12 + RANK)
    with pytest.raises(ValueError, match="same on all ranks"):
        rows.gather(rows.random(), root=RANK)
    with pytest.raises(ValueError, match="same on all ranks"):
        rows.allgather(rows.random(0, RANK + 2))
    with pytest.raises(ValueError, match="same on all ranks"):
        rows.sum(np.zeros(RANK + 1))
    with pytest.raises(ValueError, match="same on all ranks"):
        RowOperator(rows, lambda x: x, dtype=np.float32 if RANK else np.float64)
    with pytest.raises(ValueError, match="different collective stages"):
        rows.agree(None, stage=str(RANK))
    with pytest.raises(ValueError, match="same on all ranks"):
        RowOperator(rows, lambda x: x) @ rows.random(3, RANK+1)


@pytest.mark.skipif(SIZE < 2, reason="requires distinct ranks")
def test_transfers_reject_different_partitions_of_the_same_global_size():
    rows = RowLayout.from_local_size(2)
    counts = list(rows.counts)
    counts[0] -= 1
    counts[-1] += 1
    other = RowLayout(counts)
    mixed = other if RANK else rows
    full = np.arange(rows.n)
    with pytest.raises(ValueError, match="same on all ranks"):
        mixed.scatter(full if not RANK else None)
    with pytest.raises(ValueError, match="same on all ranks"):
        mixed.gather(mixed.local(full))
    with pytest.raises(ValueError, match="same on all ranks"):
        mixed.allgather(mixed.local(full))
    np.testing.assert_array_equal(rows.allgather(rows.scatter(full if not RANK else None)), full)


@pytest.mark.skipif(SIZE < 2, reason="requires distinct ranks")
def test_reductions_reject_mismatched_columns_with_equal_result_shapes():
    rows = RowLayout.from_global_size(1)
    v, X = rows.random(1), rows.random(2, 2)
    with pytest.raises(ValueError, match="same on all ranks"):
        rows.norm(X if RANK else X[:, :1])
    x, y = (v, X) if RANK else (X, v)
    with pytest.raises(ValueError, match="same on all ranks"):
        rows.dot(x, y)
    assert rows.sum(1) == SIZE


@pytest.mark.skipif(SIZE < 3, reason="needs two ranks with other sizes")
@pytest.mark.parametrize("root", [None, 1])
def test_partitions_that_differ_only_on_other_ranks(root):
    rows = RowLayout.from_local_size(2)
    counts = list(rows.counts)
    counts[1] -= 1
    counts[2] += 1
    other = RowLayout(counts)
    mixed = other if RANK == 0 else rows
    x = rows.local(np.arange(rows.n))
    with pytest.raises(ValueError, match="same on all ranks"):
        mixed.allgather(x) if root is None else mixed.gather(x, root)
    np.testing.assert_array_equal(rows.allgather(x), np.arange(rows.n))


def test_exception_without_a_readable_message():
    class Unreadable(Exception):
        def __str__(self):
            raise ValueError("cannot format")

    def fail(x):
        if RANK == SIZE - 1:
            raise Unreadable
        return x

    rows = RowLayout.from_local_size(1)
    with pytest.raises(RuntimeError, match=rf"rank {SIZE - 1} \(Unreadable\)"):
        RowOperator(rows, fail) @ rows.random()
    assert rows.sum(1) == SIZE


@pytest.mark.parametrize("dtype", [bool, np.int8, np.uint8, np.int32, np.uint32, np.int64,
                                   np.float32, np.float64])
def test_reductions_match_numpy(dtype):
    rows = RowLayout.from_local_size(1)
    top = 1 if dtype is bool else np.finfo(dtype).max/8 if dtype(0).dtype.kind == "f" \
        else np.iinfo(dtype).max
    full = np.array([[top, r % 2, 1] for r in range(SIZE)]).astype(dtype)
    for mine, values in ((full[RANK], full), (full[RANK, 0], full[:, 0])):
        for reduce, reference in ((rows.sum, np.sum), (rows.max, np.max)):
            out = reduce(mine)
            np.testing.assert_array_equal(out, reference(values, axis=0))
            assert out.dtype == reference(values, axis=0).dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_maximum_with_nan(dtype):
    rows = RowLayout.from_local_size(1)
    for r in range(SIZE):
        x = np.full(3, -np.inf, dtype=dtype)
        if RANK == r:
            x[:] = [np.nan, -1., -np.inf]
        out = rows.max(x)
        np.testing.assert_array_equal(out, [np.nan, -1., -np.inf])
        assert out.dtype == dtype and np.isnan(rows.max(x[0]))


def test_norm_of_an_array_that_can_be_called():
    """np.poly1d is an array of its coefficients, and not a function that computes one."""
    rows = RowLayout.from_local_size(2)
    want = 5 * np.sqrt(rows.size)
    np.testing.assert_allclose(rows.norm(np.poly1d([3., 4.])), want)
    np.testing.assert_allclose(rows.column_norms(np.poly1d([3., 4.]).coeffs[:, None]), [want])


def test_any_function_can_compute_an_argument():
    rows = RowLayout.from_local_size(2)
    x = np.array([3., 4.])
    want = 5 * np.sqrt(rows.size)
    np.testing.assert_allclose(rows.norm(partial(np.array, [3., 4.])), want)
    np.testing.assert_allclose(rows.norm(x.copy), want)
    assert rows.sum(x.sum) == 7 * rows.size

    class Table:
        def __getitem__(self, i):
            return np.arange(rows.n)

        def __call__(self):
            return self[0]

    np.testing.assert_array_equal(rows.local(Table()), np.arange(rows.start, rows.stop))


def test_exception_with_attributes_of_its_own():
    """Its look-up can raise anything. The other processes still hear of the failure."""
    class Failure(Exception):
        def __getattr__(self, name):
            return vars(self)[name]

    rows = RowLayout.from_local_size(1)
    with pytest.raises(RuntimeError, match="Failure.*on purpose"):
        rows.agree(Failure("on purpose") if RANK == SIZE - 1 else None)
    with pytest.raises(RuntimeError, match="Failure.*on purpose"):
        rows.agree(type("Failure", (Exception,), {"__dict__": None})("on purpose")
                   if RANK == SIZE - 1 else None)


@pytest.mark.skipif(SIZE == 1, reason="needs several processes")
def test_function_for_an_argument_can_communicate():
    """It can also fail on one process before that."""
    rows = RowLayout.from_local_size(1)
    last = RANK == SIZE - 1
    faulthandler.dump_traceback_later(60, exit=True)    # if the processes wait for each other
    for collect in (rows.allgather, rows.gather, rows.sum, rows.norm):
        collect(lambda: np.array([rows.sum(1.)]))
        with pytest.raises(RuntimeError, match="ZeroDivisionError"):
            collect(lambda: 1 / 0 if last else np.array([rows.sum(1.)]))
    faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("name", ["matvec", "matmat"])
def test_replaced_product_keeps_the_adjoint(name):
    rows = RowLayout.from_local_size(2)
    A = np.random.default_rng(1).random((rows.n, rows.n))
    op = RowOperator.from_local_matrix(rows, A[rows.rows])
    product = getattr(RowOperator, name)
    op.__class__ = type("Derived", (RowOperator,), {name: lambda self, x: product(self, x)})
    B = rows.random(2, 3)
    H = as_row_operator(op).H
    np.testing.assert_allclose(H @ B, (A.T @ rows.allgather(B))[rows.rows])
    np.testing.assert_allclose(H @ B[:, 0], (A.T @ rows.allgather(B[:, 0]))[rows.rows])
    np.testing.assert_allclose(H.H @ B, A[rows.rows] @ rows.allgather(B))


def test_equal_metadata_with_other_bytes():
    rows = RowLayout.from_local_size(1)
    word = "".join(["a", "b"])
    pair = (word, word) if RANK else (word, "".join(["a", "b"]))
    keys = ["x", "y"] if RANK else ["y", "x"]
    rows.require_same({k: [pair, float("nan"), np.arange(3.)] for k in keys})
    rows.require_same(SimpleNamespace(x=np.arange(3.)))
    if SIZE > 1:
        for value in (RANK, float(RANK), 1 if RANK else 1., 1 if RANK else True,
                      np.arange(2.) + (RANK == 1), {"x": min(RANK, 1)}, [0]*(1 + min(RANK, 1)),
                      SimpleNamespace(x=np.arange(2.) + (RANK == 1))):
            with pytest.raises(ValueError, match="same on all ranks"):
                rows.require_same(value)
    assert rows.sum(1) == SIZE
