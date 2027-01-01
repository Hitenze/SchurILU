"""Collective quadrature and sampled increments, including empty partitions."""
import faulthandler
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.linalg import splu

pytest.importorskip("mpi4py")
from mpi4py import MPI

import schurilu as si
from schurilu import _operators
from schurilu import distributed as dist
from schurilu.distributed import _layout, _messages, _statistics


def problem(n=17, dtype=np.float64):
    r = dist.RowLayout.from_global_size(n)
    gen = np.random.default_rng(42)
    C = gen.normal(size=(n, 3))
    b = gen.normal(size=n)
    if np.dtype(dtype).kind == "c":
        C = C + 1j * gen.normal(size=C.shape)
        b = b - 1j*b[::-1]
    A = (C @ C.conj().T / n + np.diag(np.linspace(1., 4., n))).astype(dtype)
    op = dist.RowOperator.from_local_matrix(r, r.local(A))
    return r, A, op, b.astype(dtype)


@pytest.mark.parametrize("reorth", [0, 2, None])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128, np.complex64])
def test_every_prefix(dtype, reorth):
    rows, a, op, b = problem(dtype=dtype)
    p = np.linspace(2., .5, rows.n).astype(dtype)
    inv = p[rows.rows]
    actual = dist.lanczos_tridiagonal(op, b[rows.rows], lambda v: v / inv, 7, reorth=reorth)
    expected = si.lanczos_tridiagonal(a, b, lambda v: v / p, 7, reorth=reorth)
    assert actual.reason == "steps" and actual.steps == 7 and actual.backend == "mpi"
    eps = 2000*np.finfo(dtype).eps
    np.testing.assert_allclose(actual.d, expected.d, rtol=eps)
    np.testing.assert_allclose(actual.e, expected.e, rtol=eps)
    np.testing.assert_allclose(actual.weight, np.vdot(b, b/p).real, rtol=eps)
    for k in range(1, 8):
        np.testing.assert_allclose(actual.quadrature(np.log, k), expected.quadrature(np.log, k),
                                   rtol=eps, atol=eps)


@pytest.mark.parametrize("n", [1, 3, 19])
@pytest.mark.parametrize("shape", ["vector", "column", "block"])
def test_increments(n, shape):
    rows, a, op, b = problem(n)
    if shape == "block":
        b = np.column_stack([b, b*0., b[::-1], b])
    elif shape == "column":
        b = b[:, None]
    params = dict(base=1, maxiter=7, depths=[7, 3, 7, 6], tol=1.e-10,
                  probabilities=[1, 1, 2, 4, 8, 9])
    ref = si.pcg_snapshots(a, b, **params)
    got = dist.pcg_snapshots(op, b[rows.rows], **params)
    np.testing.assert_array_equal(got.samples, ref.samples)
    np.testing.assert_array_equal(got.steps, ref.steps)
    np.testing.assert_array_equal(got.info, ref.info)
    np.testing.assert_array_equal(got.prob, ref.prob)
    np.testing.assert_allclose(got.x_base, ref.x_base[rows.rows], atol=5.e-13)
    np.testing.assert_allclose(got.x_diff, ref.x_diff[:, rows.rows], atol=5.e-13)
    np.testing.assert_allclose(got.x_prev, ref.x_prev[:, rows.rows], atol=5.e-13)
    np.testing.assert_allclose(got.estimate(), ref.estimate()[rows.rows], atol=5.e-12)


def test_one_step_with_preconditioner():
    r = dist.RowLayout.from_global_size(2)
    p = np.array([1., 4.])[r.rows]
    op = dist.RowOperator(r, lambda x: p*x)
    b = np.array([2., -1.])[r.rows]
    result = dist.lanczos_tridiagonal(op, b, lambda x: x/p, 5)
    assert result.steps == 1 and result.reason == "invariant_subspace"
    np.testing.assert_allclose(result.quadrature(np.sqrt), 4.25)
    data = dist.pcg_snapshots(op, b, lambda x: x/p, base=1, maxiter=10, nsamples=7, tol=1.e-9)
    np.testing.assert_allclose(data.estimate(), b/p)
    np.testing.assert_array_equal(data.x_diff, 0.)
    late = dist.pcg_snapshots(op, b, base=1, maxiter=500, depths=[400, 500])
    assert np.all(late.steps <= 3) and np.all(late.info == 0)
    np.testing.assert_allclose(late.x_prev[1], b/p, rtol=1.e-14)
    np.testing.assert_array_equal(late.x_diff, 0.)


@pytest.mark.parametrize("dtype,large,small", [(np.float32, 1.e30, 1.e-30),
                                               (np.float64, 1., 1.e-200),
                                               (np.float64, 1.e100, 1.e-300)])
def test_normalization_with_underflow_traps(dtype, large, small):
    rows = dist.RowLayout.from_global_size(2)
    b = rows.local(np.array([large, small], dtype=dtype))
    A = dist.RowOperator(rows, np.copy, dtype=dtype)
    with np.errstate(under="raise"):
        _, status = dist.pcg(A, b, maxiter=0)
        assert status == 1
        # A strict residual check must recover the tiny component after
        # normalization of the initial direction rounded it to zero.
        x, status = dist.pcg(A, b, tol=0., maxiter=3)
        assert status == 0
        np.testing.assert_array_equal(x, b)
        result = dist.lanczos_tridiagonal(A, b, m=1)
        np.testing.assert_allclose(result.d, [1.], rtol=5*np.finfo(dtype).eps)


def test_bad_inputs_collective():
    r, a, op, b = problem(6)
    v = r.local(b)
    with pytest.raises(ValueError, match="nonzero"):
        dist.lanczos_tridiagonal(op, 0*v)
    with pytest.raises(ValueError, match="positive"):
        dist.lanczos_tridiagonal(op, v, lambda x: -x)
    with pytest.raises(ValueError, match="m"):
        dist.lanczos_tridiagonal(op, v, m=0 if not r.rank else 3)
    with pytest.raises(ValueError, match="depths"):
        dist.pcg_snapshots(op, v, base=1, maxiter=3, depths=[1 if not r.rank else 2])
    if r.size > 1:
        with pytest.raises(ValueError, match="sampled depths"):
            dist.pcg_snapshots(op, v, base=0, maxiter=8, depths=[r.rank+1])


@pytest.mark.parametrize("dtype,marker", [(float, False), (np.dtype(float), np.bool_(False))])
def test_statistics_preserve_operator_declarations(dtype, marker):
    rows = dist.RowLayout.from_global_size(3)
    op = SimpleNamespace(layout=rows, shape=(3, 3), dtype=dtype, matvec=np.copy,
                         is_symmetric=True if rows.rank else marker)
    with pytest.raises(ValueError, match="Hermitian"):
        dist.pcg_snapshots(op, rows.random(3), base=0, maxiter=1)
    with pytest.raises(ValueError, match="Hermitian"):
        dist.lanczos_tridiagonal(op, rows.random(3), m=1)
    A = dist.RowOperator(rows, np.copy)
    with pytest.raises(ValueError, match="Hermitian"):
        dist.lanczos_tridiagonal(A, rows.random(3), M=op, m=1)
    assert rows.sum(1) == rows.size


@pytest.mark.parametrize("run", [dist.pcg, dist.lanczos_tridiagonal])
def test_preconditioner_collective_contract(run):
    rows = dist.RowLayout.from_global_size(3)
    A = dist.RowOperator.from_local_matrix(rows, rows.local(np.eye(3)))
    b = rows.random(61)
    other = dist.RowLayout.from_global_size(4)
    for key, value in [("shape", (3, 4)), ("column_layout", other)]:
        bad = SimpleNamespace(layout=rows, solve=np.copy, **{key: value})
        with pytest.raises(ValueError, match="preconditioner"):
            run(A, b, M=bad if not rows.rank else A)
    if rows.size > 1:
        # Equal block capabilities do not imply equal communication. The
        # matrix adapter gathers rows while these identity actions do not.
        for kw in ({}, {"layout": rows}):
            local = SimpleNamespace(accepts_blocks=True, solve=np.copy, **kw)
            with pytest.raises(ValueError, match="same on all ranks"):
                run(A, b, M=local if rows.rank else A)
    assert rows.sum(1) == rows.size


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_reject_nonhermitian_energy(dtype):
    r = dist.RowLayout.from_global_size(2)
    x = np.ones(r.nloc, dtype=dtype)
    op = dist.RowOperator(r, lambda b: (1.+1.j)*b, dtype=dtype)
    with pytest.raises(ValueError, match="Hermitian"):
        dist.lanczos_tridiagonal(op, x, m=1)
    with pytest.raises(ValueError, match="Hermitian"):
        dist.lanczos_tridiagonal(op, x, M=lambda b: (1.+.6j)*b, m=1)
    if not r.rank:
        op.is_hermitian = False
    with pytest.raises(ValueError, match="Hermitian"):
        dist.lanczos_tridiagonal(op, x, m=1)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("wrap", [np.asarray, csr_matrix])
def test_explicit_rows_that_are_not_hermitian(dtype, wrap):
    # The quadratic forms of a large random skew part average out.
    n = 50
    X, Y = np.random.default_rng(1).normal(size=(2, n, n))
    H = X @ X.T/n + np.eye(n)
    skew = 1j*(Y + Y.T)*np.linalg.norm(H)/np.linalg.norm(Y + Y.T)
    rows = dist.RowLayout.from_global_size(n)
    b = np.ones(rows.nloc, dtype=dtype)
    eye = dist.RowOperator(rows, np.copy, dtype=dtype)
    for size, fails in ((.03, True), (.02, False)):
        local = wrap((H + size*skew).astype(dtype)[rows.rows])
        op = dist.RowOperator.from_local_matrix(rows, local)
        calls = (lambda: dist.lanczos_tridiagonal(op, b, m=3),
                 lambda: dist.lanczos_tridiagonal(eye, b, M=op, m=3))
        for call in calls:
            if fails:
                with pytest.raises(ValueError, match="must be Hermitian"):
                    call()
            else:
                call()


@pytest.mark.parametrize("dtype,condition", [(np.complex64, 1e7), (np.complex128, 1e15)])
def test_solves_with_ill_conditioned_matrices(dtype, condition):
    n = 60
    rows = dist.RowLayout.from_global_size(n)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        Q = np.linalg.qr(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))[0]
        A = (Q*np.geomspace(1./condition, 1., n)) @ Q.conj().T
        A = ((A + A.conj().T)/2).astype(dtype)
        lu = splu(csc_matrix(A))
        b = (rng.normal(size=n) + 1j*rng.normal(size=n)).astype(dtype)

        def solve(x):
            return lu.solve(np.concatenate(rows.comm.allgather(x)).astype(dtype))[rows.rows]
        op = dist.RowOperator.from_local_matrix(rows, A[rows.rows])
        t = dist.lanczos_tridiagonal(op, b[rows.rows], M=solve, m=20)
        ritz = eigh_tridiagonal(t.d, t.e, eigvals_only=True)
        np.testing.assert_allclose(ritz, 1., atol=20.*condition*np.finfo(dtype).eps)
        inverse = dist.RowOperator(rows, solve, dtype=dtype)
        dist.lanczos_tridiagonal(inverse, b[rows.rows], m=20)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_forms_in_small_eigenspaces(dtype):
    # The products are rounding errors with an arbitrary phase.
    n = 30
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))[0]
    A = ((Q[:, 1:]*np.linspace(-1., 1., n-1)) @ Q[:, 1:].conj().T).astype(dtype)
    P = ((Q*np.r_[1.e-4, np.linspace(1., 2., n-1)]) @ Q.conj().T).astype(dtype)
    b = Q[:, :1].astype(dtype)
    rows = dist.RowLayout.from_global_size(n)
    op = dist.RowOperator.from_local_matrix(rows, A[rows.rows])
    inverse = dist.RowOperator.from_local_matrix(rows, P[rows.rows])
    eps = np.finfo(dtype).eps
    for M in (None, inverse):
        t = dist.lanczos_tridiagonal(op, b[rows.rows, 0], M=M, m=1)
        assert abs(t.d[0]) < 100*eps
    broken = dist.RowOperator.from_local_matrix(rows, P[rows.rows]*dtype(1.+1.j))
    with pytest.raises(ValueError, match="Hermitian"):
        dist.lanczos_tridiagonal(broken, b[rows.rows, 0] + 1., m=3)


@pytest.mark.parametrize("wrap", [np.asarray, csr_matrix])
@pytest.mark.parametrize("scale", [1., 5.e-324, 1.e308])
def test_hermitian_check_with_extreme_rows(wrap, scale):
    n = 4
    rows = dist.RowLayout.from_global_size(n)
    for skew in (0., 1.):
        A = np.diag([1., 1., 1.e-200, 1.e-200]).astype(complex)
        A[0, 1], A[1, 0] = 1.j*skew, 1.j*skew
        op = dist.RowOperator.from_local_matrix(rows, wrap(rows.local(A*scale)))
        v = np.full(rows.nloc, .5)
        with np.errstate(under="raise"):
            if skew:
                with pytest.raises(ValueError, match="A must be Hermitian"):
                    dist.lanczos_tridiagonal(op, v, m=1)
            elif scale == 1.:
                np.testing.assert_allclose(dist.lanczos_tridiagonal(op, v, m=1).d, .5)
    assert rows.sum(1) == rows.size


def test_hermitian_check_adds_duplicates():
    """Large duplicates that cancel do not hide a small matrix that is not Hermitian."""
    rows = dist.RowLayout.from_global_size(4)
    first = rows.start
    A = csr_matrix((np.tile([10. + .1j, -9.], rows.nloc), np.repeat(np.arange(first, rows.stop), 2),
                    2 * np.arange(rows.nloc + 1)), shape=(rows.nloc, rows.n))
    for X in (A, A.toarray()):
        with pytest.raises(ValueError, match="A must be Hermitian"):
            dist.lanczos_tridiagonal(dist.RowOperator.from_local_matrix(rows, X), rows.random(1), m=2)


def test_arithmetic_traps_on_one_rank():
    # Rows of very different size underflow in the global scale on some ranks only.
    rows = dist.RowLayout.from_global_size(8)
    d = np.linspace(1., 2., 8)[rows.rows]
    b = np.geomspace(1., 1.e-300, 8)[rows.rows]
    seen = []

    def product(x):
        seen.append(np.geterr()["under"])
        return d.reshape((-1,) + (1,)*(x.ndim-1)) * x
    A = dist.RowOperator(rows, product, matmat=product)
    B = np.column_stack([b, b[::-1], np.sqrt(b)])
    with np.errstate(all="raise"):
        for method in ("pseudo", "block"):
            X, info = dist.pcg(A, B, method=method, tol=1.e-12)
            np.testing.assert_array_equal(info, 0)
        dist.lanczos_tridiagonal(A, b, m=5)
        dist.lanczos_tridiagonal(A, b + 0j, M=lambda v: v, m=5)
        assert rows.norm(b) >= 0
    assert set(seen) == {"raise"}


class Counted(np.ndarray):
    """An array whose operations run out of memory at a given count. So do its results."""
    calls = limit = 0

    @classmethod
    def count(cls):
        cls.calls += 1
        if cls.calls == cls.limit:
            raise MemoryError("no room")

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        self.count()
        if out is not None:
            kwargs["out"] = tuple(np.asarray(x) for x in out)
        y = getattr(ufunc, method)(*[np.asarray(x) if isinstance(x, Counted) else x
                                     for x in inputs], **kwargs)
        return out[0] if out is not None else np.asarray(y).view(Counted)

    def copy(self, order="C"):
        self.count()
        return super().copy(order)

    def astype(self, *args, **kwargs):
        self.count()
        return super().astype(*args, **kwargs)


def counted(func):
    return lambda *args, **kwargs: func(*args, **kwargs).view(Counted)


class CountedNumpy:
    """NumPy with functions that are counted, unless they write into a given array."""
    random = SimpleNamespace(PCG64=np.random.PCG64, Generator=lambda bits: SimpleNamespace(
        random=counted(np.random.Generator(bits).random)))

    def __getattr__(self, name):
        value = getattr(np, name)
        if isinstance(value, type) or not callable(value) or name == "copyto":
            return value

        def call(*args, **kwargs):
            if kwargs.get("out") is None:
                Counted.count()
            return value(*args, **kwargs)
        return call


class CountedOperator(dist.RowOperator):
    def matvec(self, x):
        return super().matvec(np.asarray(x)).view(Counted)


@pytest.fixture
def no_hang():
    """End the process if the ranks wait for each other."""
    faulthandler.dump_traceback_later(120, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("kind", ["matrix", "inverse", "rounding", "dense rows", "sparse rows"])
def test_failure_of_any_vector_operation(kind, monkeypatch, no_hang):
    """Every rank raises the error, also if A and M communicate."""
    n = 12
    rows = dist.RowLayout.from_global_size(n)
    Q = np.linalg.qr(np.random.default_rng(3).normal(size=(n, 2*n)).view(complex))[0]
    A = (Q*np.linspace(1., 2., n)) @ Q.conj().T
    if kind == "rounding":    # an imaginary form, compared with the errors of three more products
        A = 1j*np.eye(n)
    b = Q @ np.ones(n)

    def product(x):
        return A[rows.rows] @ np.concatenate(rows.comm.allgather(np.asarray(x)))
    op = CountedOperator(rows, product, dtype=complex)
    if kind == "dense rows":
        op._local_rows = A[rows.rows].view(Counted)
    elif kind == "sparse rows":
        op._local_rows = csr_matrix(A[rows.rows])
        op._local_rows.data = op._local_rows.data.view(Counted)

    def inverse(x):
        return x + product(x)
    monkeypatch.setattr(_statistics, "rhs", counted(_statistics.rhs))
    monkeypatch.setattr(_statistics, "checked", lambda *args, **kwargs: counted(
        _operators.checked(*args, **kwargs)))
    for module in (_operators, _statistics):
        monkeypatch.setattr(module, "np", CountedNumpy())
    for name, func in (("_Packed", _messages._Packed), ("_unpack", _messages._unpack),
                       ("bytearray", bytearray)):
        def run_out(*args, func=func):
            Counted.count()
            return func(*args)
        monkeypatch.setattr(_messages, name, run_out, raising=False)

    def run(limit):
        Counted.calls, Counted.limit = 0, limit if rows.rank == rows.size-1 else 0
        dist.lanczos_tridiagonal(op, b[rows.rows], M=inverse if kind == "inverse" else None, m=3)
    if kind == "rounding":
        with pytest.raises(ValueError, match="Hermitian"):
            run(0)
    else:
        run(0)
    total = rows.comm.allgather(Counted.calls)[-1]
    assert total > 5
    for limit in range(1, total+1):
        with pytest.raises(MemoryError, match="no room"):
            run(limit)
        rows.comm.Barrier()


@pytest.mark.parametrize("name", ["max", "norm", "column_norms", "sum", "dot"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex64, bool])
def test_failure_after_a_reduction(name, dtype, monkeypatch, no_hang):
    """A rank that runs out of memory between or after reductions would leave the others there."""
    rows = dist.RowLayout.from_global_size(12)
    X = (rows.random(1, 4) - .5).astype(dtype)
    if name == "max":
        X = X.real[0:0].max(axis=0, initial=rows.rank) if dtype is not bool else np.ones(4, bool)
    args = (X, X) if name == "dot" else (X,)
    call = getattr(rows, name)
    expected = call(*args)
    monkeypatch.setattr(_layout, "np", CountedNumpy())

    def run(limit):
        Counted.calls, Counted.limit = 0, limit if rows.rank == rows.size-1 else 0
        return call(*args)
    np.testing.assert_array_equal(run(0), expected)
    for limit in range(1, rows.comm.allgather(Counted.calls)[-1] + 1):
        with pytest.raises(MemoryError, match="no room"):
            run(limit)
        rows.comm.Barrier()


def test_hermitian_check_with_a_pending_receive(no_hang):
    # Large blocks travel in messages of their own. The caller waits for any message.
    n = 40
    rows = dist.RowLayout.from_global_size(n)
    X = np.random.default_rng(2).normal(size=(n, 2*n)).view(complex)
    A = X + X.conj().T
    op = dist.RowOperator.from_local_matrix(rows, A[rows.rows])
    b = rows.random(1)
    expected = si.lanczos_tridiagonal(A, rows.allgather(b), m=3)
    comm, received = rows.comm, np.zeros(1 << 14)
    pending = comm.Irecv(received, MPI.ANY_SOURCE, MPI.ANY_TAG)
    T = dist.lanczos_tridiagonal(op, b, m=3)
    sent = comm.Isend(np.array([rows.rank + 1.]), (rows.rank + 1) % rows.size, 5)
    pending.Wait()
    sent.Wait()
    np.testing.assert_allclose(T.d, expected.d, rtol=1e-12)
    assert received[0] == (rows.rank - 1) % rows.size + 1


@pytest.mark.parametrize("name", ["abs", "square"])
def test_failure_inside_a_norm(name, monkeypatch, no_hang):
    rows = dist.RowLayout.from_global_size(9)
    x = rows.random(1, 2)

    def fail(*args, **kwargs):
        raise MemoryError("no room")
    if rows.rank == rows.size-1:
        monkeypatch.setattr(np, name, fail)
    for norm in (rows.norm, rows.column_norms):
        with pytest.raises(MemoryError, match="no room"):
            norm(x)
    monkeypatch.undo()
    assert rows.sum(1) == rows.size


def test_hermitian_check_stays_apart_from_the_caller(monkeypatch):
    # Large blocks travel in messages of their own.
    rows, _, op, b = problem(dtype=np.complex128)
    monkeypatch.setattr(_messages, "PIECE", 64 * rows.size)
    comm, received = MPI.COMM_WORLD, np.zeros(1 << 12)
    pending = comm.Irecv(received, MPI.ANY_SOURCE, MPI.ANY_TAG)
    T = dist.lanczos_tridiagonal(op, b[rows.rows], None, 3)
    sent = comm.Isend(np.array([rows.rank + 1.]), (rows.rank + 1) % rows.size, 5)
    pending.Wait()
    sent.Wait()
    assert T.steps == 3
    assert received[0] == (rows.rank - 1) % rows.size + 1
