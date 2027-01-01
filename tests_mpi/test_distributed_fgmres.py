"""Run with one, two or four MPI ranks and a launcher timeout."""
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

import schurilu as si
from schurilu import distributed as dist
from schurilu.distributed import RowLayout, RowOperator, pcg, pcg_snapshots
from schurilu.utils import fd3d

COMM = MPI.COMM_WORLD


def on_tensors(rows, A):
    """The local rows as a distributed matrix that takes and returns tensors."""
    torch = pytest.importorskip("torch")

    class Tensors:
        tensors = True

        def __init__(self, A, device="cpu"):
            A = sp.csr_matrix(A)
            self._matrix, self.shape, self.dtype = A, A.shape, A.dtype
            self.device = torch.device(device)
            self.product = torch.sparse_csr_tensor(
                torch.from_numpy(A.indptr), torch.from_numpy(A.indices), torch.from_numpy(A.data),
                size=A.shape, device=self.device)

        def __matmul__(self, x):
            dtype = torch.promote_types(self.product.dtype, x.dtype)
            return self.product.to(dtype) @ x.to(dtype)

    return dist.matrix(Tensors(A), layout=rows), torch.from_numpy


KINDS = pytest.mark.parametrize("wrap", [
    lambda rows, A: (RowOperator.from_local_matrix(rows, A), np.asarray),
    lambda rows, A: (dist.matrix(A, layout=rows), np.asarray), on_tensors],
    ids=["callback", "matrix", "tensors"])


def convection(shape=(7, 6, 5), dtype=float):
    A = fd3d(*shape)
    n = A.shape[0]
    A = sp.csr_matrix(A + sp.diags([np.full(n - 1, .8)], [1]))
    if np.dtype(dtype).kind == "c":
        A = A + 1j * sp.diags([np.full(n - 1, .3)], [-1])
    return sp.csr_matrix(A).astype(dtype)


def right_sides(n, k, dtype, seed=3):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, k))
    if np.dtype(dtype).kind == "c":
        B = B + 1j * rng.standard_normal((n, k))
    return B.astype(dtype)


@KINDS
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_same_steps_as_serial(dtype, wrap):
    A = convection(dtype=dtype)
    n = A.shape[0]
    rows = RowLayout.from_global_size(n)
    op, to = wrap(rows, A[rows.rows])
    d = A.diagonal()
    dl = to(d[rows.rows])
    B = right_sides(n, 3, dtype)
    B[:, 1] = 0
    x0 = np.zeros_like(B)
    x0[:, 2] = 1
    tol = 1e-5 if np.finfo(dtype).eps > 1e-8 else 1e-10
    for M, local in ((None, None), (lambda v: v / d, lambda v: v / dl)):
        for j in range(3):
            serial, history = [], []
            y, expected = si.fgmres(A, B[:, j], x0[:, j], M, tol=tol, restart=9,
                                    callback=serial.append)
            x, info = si.fgmres(op, to(rows.local(B[:, j])), to(rows.local(x0[:, j])), local,
                                tol=tol, restart=9, callback=history.append)
            assert type(x) is type(dl) and np.asarray(x).dtype == y.dtype
            assert info == expected == 0 and isinstance(info, int)
            assert len(history) == len(serial) and all(isinstance(h, float) for h in history)
            np.testing.assert_allclose(history, serial, rtol=1e-2 if tol > 1e-8 else 1e-5)
            full = rows.allgather(np.asarray(x))
            assert np.linalg.norm(B[:, j] - A @ full) <= 1.01 * tol * np.linalg.norm(B[:, j])


@KINDS
def test_several_right_sides_match_separate_solves(wrap):
    A = convection()
    n = A.shape[0]
    rows = RowLayout.from_global_size(n)
    op, to = wrap(rows, A[rows.rows])
    B = right_sides(n, 4, float) * [1, 1e-200, 0, 1e200]
    tol = [1e-10, 1e-3, 1e-6, 1e-8]
    history = []
    X, info = si.fgmres(op, to(rows.local(B)), tol=tol, restart=6, callback=history.append)
    np.testing.assert_array_equal(info, 0)
    assert X.shape == (rows.nloc, 4)
    steps = []
    for j in range(4):
        separate = []
        x, _ = si.fgmres(op, to(rows.local(B[:, j])), tol=tol[j], restart=6,
                         callback=separate.append)
        steps.append(len(separate))
        scale = max(abs(B[:, j]).max(), 1e-300)
        np.testing.assert_allclose(np.asarray(X[:, j]) / scale, np.asarray(x) / scale, atol=1e-13)
    assert len(history) == max(steps) and len(set(steps)) == 4
    X, info = si.fgmres(op, to(rows.local(B[:, :0])))
    assert X.shape == (rows.nloc, 0) and info.shape == (0,)
    X, info = si.solve(op, to(rows.local(B[:, :1])), solver="fgmres", maxiter=7, tol=0)
    assert X.shape == (rows.nloc,) and info == 7
    X, info = si.fgmrez(op, to(rows.local(B[:, :1])), tol=1e-8)
    assert info == 0 and "complex128" in str(X.dtype)


@KINDS
@pytest.mark.parametrize("empty_first", [False, True])
def test_empty_ranks_and_small_systems(empty_first, wrap):
    for n in (0, 1, 2, 5):
        counts = [0] * COMM.size
        counts[-1 if empty_first else 0] = n
        rows = RowLayout(counts)
        A = sp.csr_matrix(np.diag(np.arange(1., n + 1)) + np.diag(np.ones(max(n - 1, 0)), 1)
                          if n else np.zeros((0, 0)))
        op, to = wrap(rows, A[rows.rows])
        b = np.arange(1., n + 1)
        x, info = si.fgmres(op, to(rows.local(b)), tol=1e-12, restart=50)
        assert info == 0
        np.testing.assert_allclose(A @ rows.allgather(np.asarray(x)), b, atol=1e-10)
        x, info = si.fgmres(op, to(rows.local(b)), maxiter=0)
        assert info == (1 if n else 0) and not np.asarray(x).any()


@KINDS
def test_breakdown_and_singular_systems(wrap):
    n = 8
    rows = RowLayout.from_global_size(n)
    b = np.arange(1., n + 1)
    history = []
    op, to = wrap(rows, sp.csr_matrix(3 * np.eye(n))[rows.rows])
    x, info = si.fgmres(op, to(rows.local(b)), callback=history.append)
    assert info == 0 and len(history) == 1
    np.testing.assert_allclose(np.asarray(x), rows.local(b) / 3)
    # A cyclic shift makes no progress before step n.
    history.clear()
    op, to = wrap(rows, sp.csr_matrix(np.roll(np.eye(n), 1, axis=0))[rows.rows])
    e = to(rows.local(np.eye(n)[0]))
    x, info = si.fgmres(op, e, callback=history.append)
    assert info == 0 and len(history) == n
    x, info = si.fgmres(op, e, restart=3, maxiter=10)
    assert info == 10
    # Consistent and inconsistent singular systems.
    A = np.diag(np.arange(0., n))
    op, to = wrap(rows, sp.csr_matrix(A)[rows.rows])
    x, info = si.fgmres(op, to(rows.local(A @ b)), tol=1e-10)
    assert info == 0
    x, info = si.fgmres(op, to(rows.local(b)), tol=1e-10, maxiter=30)
    assert info == 30 and np.isfinite(np.asarray(x)).all()


@KINDS
def test_unsolved_column_returns_its_best_iterate(wrap):
    """The first is solvable. For the second A is singular, and later cycles are rounding errors."""
    n = 20
    A = np.triu(np.random.default_rng(3).standard_normal((n, n)), 1)
    B = np.random.default_rng(4).standard_normal((n, 2))
    B[:, 0] = A[:, 1]
    rows = RowLayout.from_global_size(n)
    op, to = wrap(rows, sp.csr_matrix(A)[rows.rows])
    history = []
    X, info = si.fgmres(op, to(rows.local(B)), tol=1e-9, restart=n, maxiter=60,
                        callback=history.append)
    norms = rows.column_norms(rows.local(B) - np.asarray(op @ X))
    start = np.linalg.norm(B, axis=0)
    assert info[1] == 60 and norms[1] <= start[1] * (1 + 1e-12)
    assert max(h[1] for h in history) > start[1]
    X, same = si.fgmres(op, to(rows.local(B)), tol=1e-9, restart=n, maxiter=60)
    np.testing.assert_array_equal(info, same)
    assert rows.column_norms(rows.local(B) - np.asarray(op @ X))[1] <= start[1] * (1 + 1e-12)


@KINDS
def test_unsolvable_column_beside_a_solvable_one(wrap):
    """A projection. The second x can grow without end while its residual looks small."""
    n = 200
    A = np.eye(n) - 1 / n
    rows = RowLayout.from_global_size(n)
    op, to = wrap(rows, sp.csr_matrix(A)[rows.rows])
    for seed in range(4):
        b = np.random.default_rng(seed).standard_normal(n)
        B = np.column_stack([A @ b, b])
        X, info = si.fgmres(op, to(rows.local(B)))
        assert info[0] == 0 < info[1]
        X = rows.allgather(np.asarray(X)).astype(np.longdouble)
        norms = np.sqrt(((B - A.astype(np.longdouble) @ X)**2).sum(axis=0))
        assert (norms <= [1e-6 * np.linalg.norm(B[:, 0]), 1.1 * np.linalg.norm(b)]).all()


@pytest.mark.parametrize("dtype,steps", [(np.float32, 2), (np.float64, 3)])
def test_column_stops_when_its_residual_has_grown_by_1_over_eps(dtype, steps):
    """The products of the residuals differ from those of the steps by a factor of -1e6."""
    rows = RowLayout.from_global_size(9)
    calls, history = [], []

    def product(x):
        calls.append(1)
        return x if len(calls) % 2 else -1e6 * x

    b = rows.random(1).astype(dtype)
    op = RowOperator(rows, product, dtype=dtype)
    x, info = si.fgmres(op, b, restart=1, callback=history.append)
    assert info == len(history) == steps and not x.any()
    np.testing.assert_allclose(history[-1], rows.norm(b), rtol=1e-6)    # that of x


@pytest.mark.parametrize("dtype,power", [(np.float64, -290), (np.float64, 290),
                                         (np.complex128, 250), (np.float32, 30)])
def test_products_near_the_limits_of_the_dtype(dtype, power):
    A = convection((5, 4, 3), dtype)
    n = A.shape[0]
    rows = RowLayout.from_global_size(n)
    factor = np.dtype(dtype).type(10.) ** power
    op = RowOperator(rows, lambda x: (A[rows.rows] @ rows.allgather(x)) * factor, dtype=dtype)
    b = right_sides(n, 1, dtype)[:, 0]
    tol = 1e-4 if dtype == np.float32 else 1e-9
    x, info = si.fgmres(op, rows.local(b * factor), tol=tol)
    assert info == 0
    np.testing.assert_allclose(A @ rows.allgather(x), b, atol=100 * tol)


@KINDS
@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
@pytest.mark.parametrize("dtype,factor", [("f", 5e37), ("f", 1e-40), ("d", 2e307), ("d", 1e-305)])
def test_entries_near_the_limits_of_the_dtype(dtype, factor, solver, wrap):
    plain = fd3d(4, 4, 3)
    A = sp.csr_matrix(plain * factor, dtype=dtype)
    rows = RowLayout.from_global_size(A.shape[0])
    op, to = wrap(rows, A[rows.rows])
    x = np.random.default_rng(0).random(A.shape[0]) / 2
    b = (plain @ x * factor).astype(dtype)
    y, info = getattr(si, solver)(op, to(rows.local(b)), tol=1e-4 if dtype == "f" else 1e-9)
    assert info == 0
    np.testing.assert_allclose(rows.allgather(np.asarray(y)), x, atol=1e-2)


def test_product_beyond_the_working_precision():
    rows = RowLayout.from_global_size(6)
    op = RowOperator(rows, lambda x: x * 1e200)
    with pytest.raises(ValueError, match="beyond float32"):
        si.fgmres(op, np.ones(rows.nloc, dtype=np.float32))


@KINDS
@pytest.mark.parametrize("where", ["preconditioner", "product", "callback", "nan"])
def test_failure_on_one_rank_is_raised_on_all(where, wrap):
    A = convection()
    n = A.shape[0]
    rows = RowLayout.from_global_size(n)
    op, to = wrap(rows, A[rows.rows])
    calls = []
    last = rows.rank == rows.size - 1

    def fail(x):
        calls.append(1)
        if last and len(calls) == 4:
            raise IndexError("on purpose")
        return x

    options = {}
    if where == "preconditioner":
        options["M"] = fail
    elif where == "callback":
        options["callback"] = fail
    elif where == "nan":
        options["M"] = lambda x: x * (np.nan if last else 1.)
    if where == "product":
        class Late(type(op)):
            """A product that communicates and then raises on the failing rank only."""
            __module__ = RowOperator.__module__

            def product(self, x):
                y = type(op).__mro__[1].product(self, x) if hasattr(self, "_halo") else self @ x
                return fail(y)
        op.__class__ = Late
    for columns in (None, 2):
        calls.clear()
        with pytest.raises(ValueError if where == "nan" else IndexError,
                           match=f"rank {rows.size - 1 if where != 'nan' else ''}"):
            si.fgmres(op, to(rows.random(5, columns)), **options)
    assert rows.sum(1) == rows.size


@pytest.mark.parametrize("columns", [None, 3])
@pytest.mark.parametrize("where", ["raises", "nan", "storage"])
def test_failure_around_a_collective_preconditioner(where, columns, monkeypatch):
    """All ranks apply M to every column, also after a failure on one of them."""
    from schurilu.krylov import _shared
    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op = dist.matrix(A[rows.rows])
    last = rows.rank == rows.size - 1
    calls = []

    def solve(x):
        calls.append(1)
        y = rows.local(rows.allgather(x)) / 6
        if last and len(calls) == 2 and where == "raises":
            raise IndexError("on purpose")
        return y * np.nan if last and len(calls) == 2 and where == "nan" else y

    direction = _shared._Cycle.direction

    def store(self):
        if where == "storage" and last and calls:
            raise MemoryError("on purpose")
        return direction(self)

    monkeypatch.setattr(_shared._Cycle, "direction", store)
    M = SimpleNamespace(layout=rows, shape=A.shape, solve=solve)
    error = {"raises": IndexError, "nan": ValueError, "storage": MemoryError}[where]
    with pytest.raises(error):
        si.fgmres(op, rows.random(5, columns), M=M)
    assert rows.max(len(calls)) == len(calls)


@pytest.mark.parametrize("solver,columns", [
    ("fgmres", None), ("fgmres", 3), ("pcg", None), ("pcg", 3)])
def test_failed_allocation_does_not_keep_a_rank_out(solver, columns, monkeypatch):
    """Vector copies on the way to M and the projected problems, also those of later cycles."""
    from schurilu import _operators
    from schurilu.krylov import _shared
    A = fd3d(6, 5, 4)
    rows = RowLayout.from_global_size(A.shape[0])
    op = dist.matrix(A[rows.rows])
    b = rows.random(5, columns)
    last = rows.rank == rows.size - 1
    restart = 12
    calls, fail = [], []

    class Numpy:
        """NumPy with a failing allocation of a vector or of a projected problem."""

        def __getattr__(self, name):
            return getattr(np, name)

        def count(self, size):
            if size >= restart:
                calls.append(1)
                if last and len(calls) in fail:
                    raise MemoryError("on purpose")

        def array(self, x, *args, **options):
            self.count(np.size(x))
            return np.array(x, *args, **options)

        def empty(self, shape, *args, **options):
            self.count(np.prod(shape))
            return np.empty(shape, *args, **options)

        def zeros(self, shape, *args, **options):
            self.count(np.prod(shape))
            return np.zeros(shape, *args, **options)

    monkeypatch.setattr(_operators, "np", Numpy())
    monkeypatch.setattr(_shared, "np", Numpy())
    M = SimpleNamespace(layout=rows, shape=A.shape,
                        solve=lambda x: rows.local(rows.allgather(x)) / 6)
    options = {"restart": restart} if solver == "fgmres" else {}

    def solve():
        calls.clear()
        return si.solve(op, b, M=M, solver=solver, tol=1e-10, maxiter=30, **options)[0]

    solve()
    for number in range(1, rows.max(len(calls)) + 1):
        fail[:] = [number]
        try:
            solve()
            failed = 0
        except MemoryError:
            failed = 1
        assert rows.sum(failed) in (0, rows.size)


@pytest.mark.parametrize("solver,dtype", [
    ("fgmres", np.float32), ("pcg", np.float32), ("pcg", np.complex64)])
@pytest.mark.parametrize("wrap", [RowOperator.from_local_matrix,
                                  lambda rows, A: dist.matrix(A, layout=rows)])
def test_residual_of_an_adjoint_is_in_double_precision(solver, dtype, wrap):
    """In single precision the first residual looks like zero."""
    rows = RowLayout.from_global_size(5)
    A = sp.csr_matrix(3 * np.eye(5, dtype=dtype))
    op = wrap(rows, A[rows.rows])
    b = np.ones(rows.nloc, dtype=np.float32)
    x0 = b / np.float32(3)
    for D in (op, op.H, op.T, op.H.T):
        for start in (None, x0):
            assert getattr(si, solver)(D, b, start, tol=1e-12, maxiter=5)[1] == 5
            assert getattr(si, solver)(D, b, start, tol=1e-6, maxiter=5)[1] == 0


@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
def test_adjoint_of_a_subclass_on_one_rank(solver):
    """All ranks have to agree on the precision of its products."""
    class Rows(RowOperator):
        pass

    rows = RowLayout.from_global_size(6)
    A = sp.csr_matrix(3 * np.eye(6, dtype=np.float32))
    op = (Rows if rows.rank == 0 else RowOperator).from_local_matrix(rows, A[rows.rows])
    b = np.ones(rows.nloc, dtype=np.float32)
    for D in (op.H, op.T, op.H.H):
        x, info = getattr(si, solver)(D, b, b, tol=1e-5)
        assert info == 0
        np.testing.assert_allclose(x, b / 3, rtol=1e-5)


@KINDS
def test_unknowns_in_different_units(wrap):
    """With M = C^-1 the steps for T C are those for T. No column may stop early."""
    n = 40
    T = sp.diags([-np.ones(n - 1), np.full(n, 2.01), -np.ones(n - 1)], [-1, 0, 1]).tocsr()
    rows = RowLayout.from_global_size(n)
    b = np.zeros(n)
    b[3] = 1
    steps = []
    for unit in (1., 1e-40):
        C = np.where(np.arange(n) < 9, 1., unit)
        op, to = wrap(rows, sp.csr_matrix(T @ sp.diags([C], [0]))[rows.rows])
        c = to(rows.local(C))
        seen = []
        info = si.fgmres(op, to(rows.local(b)), M=lambda v: v / c, tol=1e-6, restart=4,
                         maxiter=1500, callback=seen.append)[1]
        assert info == 0
        steps.append(len(seen))
    assert abs(steps[1] - steps[0]) <= 4


@pytest.mark.parametrize("columns", [None, 3])
@pytest.mark.parametrize("solver", ["fgmres", "pcg"])
def test_failure_of_packing_is_raised_on_all(solver, columns, monkeypatch):
    A = fd3d(6, 5, 4)
    rows = RowLayout.from_global_size(A.shape[0])
    op = dist.matrix(A[rows.rows])
    b = rows.random(1, columns)
    pack, calls = op._halo.pack, []

    def full(x):
        calls.append(1)
        if rows.rank == rows.size - 1 and len(calls) == 4:
            raise MemoryError("on purpose")
        pack(x)

    monkeypatch.setattr(op._halo, "pack", full)
    options = {"method": "pseudo"} if columns else {}
    with pytest.raises(MemoryError, match="on purpose"):
        si.solve(op, b, solver=solver, **options)
    assert rows.max(len(calls)) == len(calls)
    calls.extend([1] * 4)
    assert not np.any(si.solve(op, b, solver=solver, **options)[1])


@pytest.mark.parametrize("columns,solver,method", [
    (None, "fgmres", "pseudo"), (2, "fgmres", "pseudo"),
    (None, "pcg", "pseudo"), (2, "pcg", "pseudo"), (4, "pcg", "block")])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("lasting", [False, True])
def test_failure_of_any_vector_operation(solver, method, columns, dtype, lasting, monkeypatch):
    """One rank runs out of memory in one operation, or from there on.

    All ranks still make the same calls, with the same dtype.
    """
    from schurilu.krylov._vectors import Vectors
    A = fd3d(4, 4, 3).astype(dtype)
    rows = RowLayout.from_global_size(A.shape[0])
    op = dist.matrix(A[rows.rows])
    b, x0 = (rows.random(seed, columns).astype(dtype) for seed in (1, 2))
    if method == "block":    # dependent residuals
        b[:, 1], x0[:, 1] = b[:, 0], x0[:, 0]
        b[:, 2], x0[:, 2] = 1e-3 * b[:, 3] + b[:, 0], 1e-3 * x0[:, 3] + x0[:, 0]
    given = b.copy()
    calls, fail, kinds = [], [0], set()

    def scale(x):
        kinds.update(rows.comm.allgather(x.dtype.str))
        x /= 6      # M may overwrite its argument
        return x

    M = SimpleNamespace(layout=rows, solve=scale)

    def counted(plain):
        def operation(*args, **kwargs):
            calls.append(1)
            if len(calls) == fail[0] or lasting and 0 < fail[0] < len(calls):
                raise MemoryError("on purpose")
            return plain(*args, **kwargs)
        return operation

    attempt = Vectors.attempt

    def attempted(self, func, *args, default=None):
        local = func.__name__ not in ("user", "call")    # A and M complete their messages
        return attempt(self, counted(func) if local else func, *args, default=default)

    monkeypatch.setattr(Vectors, "attempt", attempted)

    for name in ("add_scaled", "assign", "cast", "columns", "combine", "copy", "dots", "factors",
                 "finite", "host", "largest", "products", "put", "scale", "square", "squares",
                 "stack", "take", "zeros_like"):
        monkeypatch.setattr(Vectors, name, staticmethod(counted(getattr(Vectors, name))))

    def solve():
        calls.clear()
        return si.solve(op, b, x0, M=M, solver=solver, method=method, tol=1e-3, maxiter=3)[0]

    x = solve()
    total = rows.max(len(calls))
    assert total > 50
    raised = 0
    for number in range(1, total + 1):
        fail[0] = number if rows.rank == rows.size - 1 else 0
        try:
            y = solve()
        except MemoryError as error:
            assert "on purpose" in str(error)
            raised += 1
        else:    # after the last reduction
            np.testing.assert_array_equal(x, y)
        assert rows.max(raised) == raised
        np.testing.assert_array_equal(b, given)
    assert len(kinds) == 1
    assert raised > total - 5


def test_attribute_of_a_subclass_named_product():
    class Named(RowOperator):
        product = "of another kind"

    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op = Named(rows, lambda x: A[rows.rows] @ rows.allgather(x))
    assert si.fgmres(op, rows.random(1))[1] == 0


def test_floating_point_errors_reach_all_ranks():
    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op = RowOperator.from_local_matrix(rows, A[rows.rows])

    def inverse(x):
        return np.asarray(x) / (0. if rows.rank == 0 else 1.)

    with np.errstate(all="raise"):
        with pytest.raises(FloatingPointError, match="rank 0"):
            si.fgmres(op, rows.random(1), M=inverse)
        x, info = si.fgmres(op, rows.random(1) * 1e-160, tol=1e-10)
        assert info == 0


def test_options_are_checked_on_all_ranks():
    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op = RowOperator.from_local_matrix(rows, A[rows.rows])
    b = rows.random(1)
    B = rows.random(1, 3)
    first = rows.rank == 0
    if rows.size > 1:
        with pytest.raises(ValueError, match="FGMRES options must be the same"):
            si.fgmres(op, b, restart=5 if first else 6)
        with pytest.raises(ValueError, match="FGMRES options must be the same"):
            si.fgmres(op, b, M=None if first else np.copy)
    for bad, error, text in (
            ({"restart": 0 if first else 5}, ValueError, "restart"),
            ({"maxiter": 2.5}, ValueError, "maxiter"),
            ({"callback": 3}, TypeError, "callable"),
            ({"tol": -1.}, ValueError, "tol"),
            ({"method": "best"}, ValueError, "method"),
            ({"deflation": "all"}, ValueError, "deflation"),
            ({"x0": b[:-1] if len(b) else np.ones(3)}, ValueError, "x0"),
            ({"M": SimpleNamespace(shape=(3, 3), solve=np.copy)}, ValueError, "shape")):
        with pytest.raises(error, match=text):
            si.fgmres(op, b, **bad)
    with pytest.raises(ValueError, match="local rows"):
        si.fgmres(op, np.ones(rows.nloc + 1))
    if rows.size > 1:
        with pytest.raises(NotImplementedError, match='use method="pseudo"'):
            si.fgmres(op, B, method="block")
        with pytest.raises(NotImplementedError, match="block_size"):
            si.fgmres(op, B, block_size=4)
    for kind in (np.float64, float, "float64"):
        assert si.fgmres(op, b, M=SimpleNamespace(dtype=kind, solve=np.copy))[1] == 0
    # As in the serial solver, one column has nothing to share.
    x, info = si.fgmres(op, b, method="block", block_size=4)
    assert info == 0


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_block_method_on_one_process(dtype):
    # Separate recurrences with restarts do not converge here.
    m = 40
    T = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(m, m))
    I = sp.identity(m)
    A = sp.csr_matrix(sp.kron(I, T) + sp.kron(T, I) - .15 * sp.identity(m * m), dtype=dtype)
    B = right_sides(m * m, 8, dtype)
    rows = RowLayout.from_global_size(m * m, MPI.COMM_SELF)
    M = si.ilu0(A)
    solver = si.fgmrez if np.dtype(dtype).kind == "c" else si.fgmres
    op = dist.matrix(A, layout=rows)
    X, info = solver(op, B, M=M, tol=1e-8, method="block")
    assert not info.any()
    assert (rows.column_norms(B - op @ X) <= 1.01e-8 * rows.column_norms(B)).all()
    for options in ({"block_size": 4}, {"deflation": "restart"}):
        X, info = solver(op, B, M=M, tol=1e-8, maxiter=60, **options)
        Y, same = solver(A, B, M=M, tol=1e-8, maxiter=60, **options)
        np.testing.assert_array_equal(info, same)
        np.testing.assert_allclose(X, Y, atol=1e-6 * abs(Y).max())


def one_process(A):
    return RowOperator.from_local_matrix(RowLayout.from_global_size(len(A), MPI.COMM_SELF), A)


@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("columns", [None, 2])
def test_block_method_uses_products_of_a_factor(columns, backend):
    """A Nystrom factor has both products and solves."""
    rows = RowLayout.from_global_size(6, MPI.COMM_SELF)
    K = si.kernels.matrix(rows.random(1, 2), noise=1., layout=rows)
    P = si.kernels.nystrom(K, rank=3)
    b = rows.random(2, columns)
    x, info = si.fgmres(P, b, tol=1e-10, method="block", backend=backend)
    assert not np.any(info)
    np.testing.assert_allclose(P @ x, b, rtol=1e-8)


@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("wrap", [one_process, lambda A: dist.matrix(A, MPI.COMM_SELF)])
def test_block_method_checks_residuals_in_double_precision(wrap, backend):
    n = 60
    A = np.diag(np.full(n, 3.3)) - np.eye(n, k=1) - np.eye(n, k=-1)
    B = np.eye(n, 2, dtype=np.float32)
    X, info = si.fgmres(wrap(A.astype(np.float32)), B, tol=1e-10, maxiter=40, method="block", backend=backend)
    true = np.linalg.norm(B - A.astype(np.float32).astype(float) @ X, axis=0)
    assert info.all() and (true > 1e-10).all()    # out of reach in single precision


def test_block_method_keeps_the_products_of_one_process():
    widths = []

    def product(x):
        widths.append(np.shape(x)[1:])
        return 2 * x

    rows = RowLayout.from_global_size(8, MPI.COMM_SELF)
    A = RowOperator(rows, product, matmat=product)
    X, info = si.fgmres(A, np.eye(8), method="block", maxiter=2)
    assert not info.any() and X.tolist() == (.5 * np.eye(8)).tolist()
    assert widths and set(widths) == {(8,)}
    # The dtype of M as a type, and one column of a singular system.
    M = SimpleNamespace(dtype=complex, solve=lambda x: 1j * x)
    X, info = si.fgmres(A, np.eye(8)[:, :2], M=M, method="block")
    np.testing.assert_allclose(X, .5 * np.eye(8)[:, :2])
    S, b = np.array([[1., 2.], [2., 4.]]), np.array([2., 1.])
    x, info = si.fgmres(one_process(S), b, maxiter=4, method="block")
    assert info and np.linalg.norm(b - S @ x) <= np.linalg.norm(b)


def test_errors_of_the_block_method_on_one_process():
    """One column gets the checks and the error messages of the distributed solver."""
    A, b = one_process(np.eye(2)), np.ones(2)
    for error, match, options in (
            (ValueError, "must be real", {"tol": 1 + 1j}),
            (TypeError, "callback must be callable", {"callback": 3, "maxiter": 0}),
            (ValueError, r"shape \(2, 2\)", {"M": SimpleNamespace(shape=(3, 3), solve=np.copy)})):
        with pytest.raises(error, match=match):
            si.fgmres(A, b, method="block", **options)


@pytest.mark.parametrize("solver", ["pcg", "fgmres"])
def test_error_in_a_preconditioner_is_named_once(solver):
    rows = RowLayout.from_global_size(6)
    op = RowOperator(rows, np.copy)

    def M(v):
        raise KeyError("missing")

    with pytest.raises(RuntimeError) as error:
        getattr(si, solver)(op, np.ones(rows.nloc), M=M)
    assert str(error.value) == f"{solver.upper()} preconditioner failed on rank 0 (KeyError): 'missing'"


@pytest.mark.parametrize("solver", ["pcg", "fgmres"])
def test_options_that_one_process_cannot_read(solver):
    rows = RowLayout.from_local_size(2)
    A = RowOperator(rows, np.copy)
    method = np.array(["auto", "block"]) if rows.rank == rows.size - 1 else "auto"
    with pytest.raises(ValueError):
        getattr(si, solver)(A, np.ones((2, 2)), method=method)
    assert rows.sum(1) == rows.size


@pytest.mark.parametrize("solver", ["pcg", "fgmres"])
def test_local_preconditioners_of_different_types(solver):
    """All processes work in the largest precision of any of them."""
    rows = RowLayout.from_local_size(2)
    A = RowOperator(rows, np.copy, dtype=np.float32)
    kinds = [np.copy, SimpleNamespace(dtype=None, solve=np.copy),
             SimpleNamespace(dtype=np.complex64, solve=np.copy), None]
    for last in kinds[1:3]:
        M = last if rows.rank == rows.size - 1 else np.copy
        x, info = getattr(si, solver)(A, np.ones(2, np.float32), M=M)
        assert info == 0
        np.testing.assert_allclose(x, 1, rtol=1e-6)
        assert len(set(rows.comm.allgather(x.dtype.str))) == 1


def test_preconditioners_get_blocks():
    A = convection()
    n = A.shape[0]
    rows = RowLayout.from_global_size(n)
    op = RowOperator.from_local_matrix(rows, A[rows.rows])
    B = rows.random(8, 3)
    widths = []

    def solve(x):
        widths.append(np.shape(x))
        return x / 6

    si.fgmres(op, B, M=SimpleNamespace(accepts_blocks=True, solve=solve), maxiter=2)
    assert widths == [(rows.nloc, 3)] * 2
    widths.clear()
    si.fgmres(op, B, M=solve, maxiter=2)
    assert widths == [(rows.nloc,)] * 6
    # A factor of the diagonal block, the inverse on one rank.
    block = A[rows.rows][:, rows.rows]
    history = []
    X, info = si.fgmres(op, B, M=si.ilut(block, 0., n), tol=1e-10, callback=history.append)
    np.testing.assert_array_equal(info, 0)
    assert rows.size > 1 or len(history) == 1
    assert (rows.column_norms(op @ X - B) <= 1e-9 * rows.column_norms(B)).all()
    # The exact inverse as a distributed operator.
    whole = si.ilut(A, 0., n)
    M = SimpleNamespace(layout=rows, shape=(n, n), accepts_blocks=True,
                        solve=lambda X: rows.local(whole.solve(rows.allgather(X))))
    history.clear()
    X, info = si.fgmres(op, B, M=M, tol=1e-10, callback=history.append)
    np.testing.assert_array_equal(info, 0)
    assert len(history) == 1


@KINDS
def test_more_than_eight_columns(wrap):
    """Without a callback 8 columns advance together. The solutions are the same."""
    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op, to = wrap(rows, A[rows.rows])
    B = to(rows.random(4, 10))
    widths = []

    def solve(X):
        widths.append(X.shape[1])
        return X / 6

    M = SimpleNamespace(accepts_blocks=True, solve=solve)
    X, info = si.fgmres(op, B, M=M, tol=1e-8, maxiter=100)
    np.testing.assert_array_equal(info, 0)
    assert widths[0] == 8 and widths[-1] <= 2
    widths.clear()
    Y, info = si.fgmres(op, B, M=M, tol=1e-8, maxiter=100, callback=lambda norms: None)
    np.testing.assert_array_equal(info, 0)
    assert widths[0] == 10
    np.testing.assert_allclose(np.asarray(X), np.asarray(Y), atol=1e-12)


def test_local_preconditioners_of_different_kinds():
    """A rank can have a factor that takes blocks and another one a function."""
    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op = dist.matrix(A[rows.rows], layout=rows)
    B = rows.random(8, 3)
    block = A[rows.rows][:, rows.rows]
    factor = si.ilut(block, 0., A.shape[0])
    X, info = si.fgmres(op, B, M=factor if rows.rank % 2 else factor.solve, tol=1e-10)
    np.testing.assert_array_equal(info, 0)
    assert (rows.column_norms(op @ X - B) <= 1e-9 * rows.column_norms(B)).all()


def test_reductions_per_step(monkeypatch):
    from schurilu.krylov import _vectors
    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op = RowOperator.from_local_matrix(rows, A[rows.rows])
    calls = []
    reduce = _vectors.Vectors.reduce

    def counted(self, values, maximum=False):
        calls.append(np.size(values))
        return reduce(self, values, maximum)

    monkeypatch.setattr(_vectors.Vectors, "reduce", counted)
    counts = []
    for steps in (10, 20):
        for columns in (None, 5):
            calls.clear()
            si.fgmres(op, rows.random(3, columns), tol=0, restart=30, maxiter=steps)
            counts.append(len(calls))
    assert counts[0] == counts[1] and counts[2] == counts[3]
    assert 20 <= counts[2] - counts[0] <= 30


@pytest.mark.parametrize("method", ["pseudo", "block"])
def test_products_of_the_user(method):
    """Methods of a derived class, and an @ that takes one vector."""
    if MPI.COMM_WORLD.size > 1 and method == "block":
        pytest.skip("needs one process")
    rows = RowLayout.from_local_size(2)
    d = np.array([2., 3.])

    class Derived(RowOperator):
        def matvec(self, x):
            return d * x

        def matmat(self, X):
            return d[:, None] * X

    op = RowOperator.from_local_matrix(rows, np.eye(rows.n)[rows.rows])
    op.__class__ = Derived

    class Product:
        layout, shape, dtype = rows, (rows.n, rows.n), float

        def __matmul__(self, x):
            return d * x

    for A in (op, Product()):
        x, info = si.fgmres(A, np.ones((2, 2)), method=method)
        assert not info.any()
        np.testing.assert_allclose(x, [[1 / 2] * 2, [1 / 3] * 2], rtol=1e-12)


def test_residual_with_a_replaced_adjoint():
    """The residual still uses the stored rows, in double precision."""
    rows = RowLayout.from_local_size(2)
    S = np.array([[1048577, -1048576], [-1048576, 1048577]], np.float32)
    A = np.kron(np.eye(rows.size, dtype=np.float32), S)
    op = RowOperator.from_local_matrix(rows, A[rows.rows])

    class Derived(RowOperator):
        def rmatvec(self, x):
            return super().rmatvec(x)

    op.__class__ = Derived
    b = np.full(2, 1.375, np.float32)
    for solver in (pcg, si.fgmres):
        x = solver(op, b, np.full(2, 1.33, np.float32), tol=1e-5, maxiter=4)[0]
        assert np.linalg.norm(b - S.astype(float) @ x) <= 1e-4 * np.linalg.norm(b)


def test_checks_per_application_of_a_preconditioner():
    """A function that works on local rows needs none. One that communicates is checked."""
    from schurilu.distributed._layout import _nested
    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op = dist.matrix(A[rows.rows], layout=rows)
    inner = dist.matrix(A[rows.rows], layout=rows)
    op @ rows.random(3, 8)    # the first product allocates its buffers
    counts = {}
    for name, M in (("none", None), ("local", lambda x: x / 3), ("shared", lambda x: inner @ x)):
        for steps in (5, 15):
            before = _nested.checks
            si.fgmres(op, rows.random(3, 8), M=M, tol=0, restart=30, maxiter=steps)
            counts[name, steps] = _nested.checks - before
    added = {name: counts[name, 15] - counts[name, 5] for name in ("none", "local", "shared")}
    assert added["none"] == added["local"]
    assert added["shared"] >= added["none"] + 10 * 8


def test_decisions_do_not_depend_on_the_processor(monkeypatch):
    """hypot and BLAS may round differently on some ranks. The step counts must not use them."""
    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op = dist.matrix(A[rows.rows])
    b = rows.random(4)
    if rows.rank == 0:
        hypot = np.hypot
        monkeypatch.setattr(np, "hypot", lambda x, y: hypot(x, y) * 1.5)
    for tol in np.logspace(-3, -9, 40):
        x, info = si.fgmres(op, b, tol=tol, restart=12)
        assert info == 0


def test_tensor_as_local_preconditioner():
    torch = pytest.importorskip("torch")
    A = convection()
    rows = RowLayout.from_global_size(A.shape[0])
    op, to = on_tensors(rows, A[rows.rows])
    inverse = torch.linalg.inv(to(op.diag.toarray()))
    x, info = si.fgmres(op, to(rows.random(4)), M=inverse, tol=1e-9)
    assert info == 0
    with pytest.raises(ValueError, match="shape"):
        si.fgmres(op, to(rows.random(4)), M=torch.eye(rows.nloc + 1, dtype=torch.float64))
    with pytest.raises(NotImplementedError, match="NumPy arrays"):
        pcg_snapshots(op, to(rows.random(4)), base=2, maxiter=4)


def test_pcg_dispatches_to_the_distributed_solver():
    A = fd3d(6, 5, 4)
    rows = RowLayout.from_global_size(A.shape[0])
    op = RowOperator.from_local_matrix(rows, A[rows.rows])
    for columns, method in ((None, "auto"), (3, "auto"), (3, "pseudo")):
        b = rows.random(2, columns)
        x, info = pcg(op, b, tol=1e-9, method=method)
        y, same = si.pcg(op, b, tol=1e-9, method=method)
        z, _ = si.solve(op, b, solver="pcg", tol=1e-9, method=method)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x, z)
        np.testing.assert_array_equal(info, same)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_pcg_on_tensors(dtype):
    A = sp.csr_matrix(fd3d(6, 5, 4), dtype=dtype)
    n = A.shape[0]
    if np.dtype(dtype).kind == "c":
        A = A + sp.diags([np.full(n - 1, .5j), np.full(n - 1, -.5j)], [1, -1], dtype=dtype)
    A = sp.csr_matrix(A)
    rows = RowLayout.from_global_size(n)
    op, to = on_tensors(rows, A[rows.rows])
    host = dist.matrix(A[rows.rows], layout=rows)
    B = rows.local(right_sides(n, 3, dtype) * np.array([1, 0, 1e-15], dtype=dtype))
    tol = 1e-4 if np.finfo(dtype).eps > 1e-8 else 1e-10
    for M in (None, lambda v: v / 7):
        one, two = [], []
        X, info = si.pcg(op, to(B), M=M, tol=tol, callback=one.append)
        Y, same = si.pcg(host, B, M=M, tol=tol, method="pseudo", callback=two.append)
        assert X.dtype == to(B).dtype
        np.testing.assert_array_equal(info, 0)
        np.testing.assert_array_equal(info, same)
        assert len(one) == len(two)
        np.testing.assert_allclose(one, two, rtol=2e-2)
        assert (rows.column_norms(B - host @ X.numpy())
                <= 1.1 * tol * rows.column_norms(B)).all()
    x, info = si.pcg(op, to(B[:, 0]), M=lambda v: -v)
    assert info == -1
    with pytest.raises(NotImplementedError, match="block"):
        si.pcg(op, to(B), method="block")
    with pytest.raises(TypeError, match="torch tensor"):
        si.pcg(op, B)
