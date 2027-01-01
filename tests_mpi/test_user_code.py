"""Operators, preconditioners and callbacks of the user in every function on distributed rows.

CALLS lists the functions. Each one runs with operators of several kinds, with every call of user
code failing on one process, and with processes that own no rows.
"""

import faulthandler
from functools import partial, wraps
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

import schurilu as si
from schurilu import distributed as dist
from schurilu import kernels
from schurilu.utils import fd3d

from .guard import Guard, together

COMM = Guard(MPI.COMM_WORLD)
RANK, SIZE = COMM.rank, COMM.size
LAST = SIZE - 1
several = pytest.mark.skipif(SIZE == 1, reason="needs several processes")


@pytest.fixture(autouse=True)
def no_hang():
    """End the program if point-to-point messages wait for each other."""
    faulthandler.dump_traceback_later(60, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


class User:
    """Counts the calls of user code and fails in one of them on one process."""

    def __init__(self):
        self.calls = self.fail = 0
        self.reuse = self.column = False
        self.memory = {}

    def point(self):
        self.calls += 1
        if self.calls == self.fail:
            raise KeyError("on purpose")

    def code(self, func):
        """func as the user would write it, with a point of failure before and after it."""
        def call(x, *args):
            self.point()
            if self.column and np.ndim(x) == 2:
                raise TypeError("one column only")
            y = func(x, *args)
            self.point()
            if self.reuse and y is not None:
                out = self.memory.setdefault((id(func), y.shape, y.dtype.str), np.empty_like(y))
                out[...] = y
                return out
            return y
        return call


# Operators with the products of a given one.
def callbacks(A, user):
    return dist.RowOperator(A.layout, user.code(A.matvec), rmatvec=user.code(A.H.matvec),
                            dtype=A.dtype)


def block_callbacks(A, user):
    return dist.RowOperator(A.layout, user.code(A.matvec), matmat=user.code(A.matmat),
                            rmatvec=user.code(A.H.matvec), dtype=A.dtype)


def own_object(A, user):
    return SimpleNamespace(layout=A.layout, shape=A.shape, dtype=A.dtype,
                           matvec=user.code(A.matvec))


def subclass(A, user):
    product = user.code(A.matvec)

    class Rows(dist.RowOperator):
        def matvec(self, x):
            return product(x)

        def matmat(self, X):
            return np.stack([product(x).copy() for x in X.T], 1)

        def __matmul__(self, x):
            return self.matvec(x) if x.ndim == 1 else self.matmat(x)

    return Rows(A.layout, A.matvec, rmatvec=A.H.matvec, dtype=A.dtype)


def replaced(A, user):
    A.matvec = user.code(A.matvec)
    A.matmat = lambda X: np.stack([A.matvec(x).copy() for x in X.T], 1)
    return A


def replaced_matvec(A, user):
    """matmat stays that of the matrix, which does not go with the new matvec."""
    A.matvec = user.code(A.matvec)
    return A


def derived_matvec(A, user):
    product = user.code(A.matvec)

    class Rows(type(A)):
        @wraps(dist.RowOperator.matvec)
        def matvec(self, x):
            return product(x)

    A.__class__ = Rows
    return A


OPERATORS = {f.__name__: f for f in (callbacks, block_callbacks, own_object, subclass, replaced,
                                     replaced_matvec, derived_matvec)}


# Preconditioners with the solve of a given one.
def function(M, user):
    return user.code(M.solve)


def local_object(M, user):
    return SimpleNamespace(solve=user.code(M.solve))


def distributed_object(M, user):
    return SimpleNamespace(layout=M.layout, shape=M.shape, solve=user.code(M.solve))


def replaced_solve(M, user):
    M.solve = user.code(M.solve)
    return M


def derived_solve(M, user):
    solve = user.code(M.solve)

    class Solver(type(M)):
        def solve(self, x):
            return solve(x)

    M = dist.block_jacobi(M.A, si.ilu0)
    M.__class__ = Solver
    return M


def product_as_solve(M, user):
    """A method of this package that communicates and takes one column."""
    return SimpleNamespace(solve=dist.RowOperator(M.layout, user.code(M.solve)).matvec)


INVERSES = {f.__name__: f for f in (function, local_object, distributed_object, replaced_solve,
                                    derived_solve, product_as_solve)}


class Problem:
    """A matrix on distributed rows, right-hand sides and user code that has the same values."""

    def __init__(self, operator=None, inverse=None, counts=None, n=48):
        self.user = user = User()
        A = sp.csr_matrix(fd3d(4, 4, n // 16))
        rows = dist.RowLayout.from_global_size(n, COMM) if counts is None else \
            dist.RowLayout(counts, COMM)
        self.rows = rows
        self.local = A[rows.rows]
        self.A = dist.matrix(self.local, layout=rows)
        self.M = dist.block_jacobi(self.A, si.ilu0)
        self.M.A = self.A
        self.b, self.B = rows.random(1), rows.random(2, 3)
        self.X = rows.random(3, 2)
        if inverse:
            self.M = INVERSES[inverse](self.M, user)
        if operator:
            self.A = OPERATORS[operator](self.A, user)
        self.callback = user.code(lambda x: None)


def solver(solve, columns=False, **options):
    def call(p):
        x, info = solve(p.A, p.B if columns else p.b, M=p.M, callback=p.callback, tol=1e-6,
                        maxiter=3, **options)
        return x, info
    return call


def lanczos(p):
    T = dist.lanczos_tridiagonal(p.A, p.b, M=p.M, m=3)
    return np.ravel(p.b), T.d, T.e


def snapshots(p):
    S = dist.pcg_snapshots(p.A, p.b, p.M, base=2, maxiter=3, nsamples=2, seed=1)
    return S.x_base, S.steps


CALLS = {
    "pcg": solver(si.pcg),
    "dist.pcg": solver(dist.pcg),
    "pcg, pseudo": solver(si.pcg, True, method="pseudo"),
    "pcg, block": solver(si.pcg, True, method="block"),
    "fgmres": solver(si.fgmres),
    "fgmres, columns": solver(si.fgmres, True),
    "fgmrez": solver(si.fgmrez),
    "solve": solver(partial(si.solve, solver="pcg")),
    "lanczos_tridiagonal": lanczos,
    "pcg_snapshots": snapshots,
}


def gathered(p, results):
    """The first result has local rows."""
    x, *rest = results
    return [p.rows.allgather(x), *rest]


def check_failures(run, user, ranks=(LAST,), always=True):
    """Fail in each call of user code. All processes raise, or none if run can go on."""
    user.calls = 0
    _, errors = together(run)
    assert not errors, errors
    calls = COMM.allgather(user.calls)
    assert min(calls) > 0
    for rank in ranks:
        for number in range(1, calls[rank] + 1):
            user.calls, user.fail = 0, number if RANK == rank else 0
            _, errors = together(run)
            assert errors or not always, number
            assert all("on purpose" in e for e in errors or []), errors
    user.fail = 0


@pytest.mark.parametrize("operator,inverse", [
    *((name, None) for name in OPERATORS), *((None, name) for name in INVERSES)])
@pytest.mark.parametrize("name", CALLS)
def test_failure_on_one_process(name, operator, inverse):
    p = Problem(operator, inverse)
    check_failures(lambda: CALLS[name](p), p.user, sorted({0, LAST}))


@pytest.mark.parametrize("behaviour", ["reuse", "column"])
@pytest.mark.parametrize("operator,inverse", [
    *((name, None) for name in OPERATORS), *((None, name) for name in INVERSES)])
@pytest.mark.parametrize("name", CALLS)
def test_user_object_gives_the_same_result(name, operator, inverse, behaviour):
    """Also if its output memory is reused, or if it takes one column only."""
    if behaviour == "column" and operator == "block_callbacks":
        pytest.skip("matmat takes blocks")
    want = CALLS[name](Problem())
    p = Problem(operator, inverse)
    setattr(p.user, behaviour, True)
    got, errors = together(lambda: CALLS[name](p))
    assert not errors, errors
    assert p.user.calls > 0
    for x, y in zip(got, want):
        np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-13)


# Every process has rows, all rows are on one process, or a process between others has none.
LAYOUTS = {"first": lambda n: [n] + [0] * LAST, "last": lambda n: [0] * LAST + [n],
           "gap": lambda n: [n - LAST + 1, 0] + [1] * (LAST - 1) if LAST else [n]}


def layout_of(name, n=48):
    return LAYOUTS[name](n)


@several
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("operator,inverse", [("subclass", "distributed_object"),
                                              ("callbacks", "function")])
@pytest.mark.parametrize("name", CALLS)
def test_processes_without_rows(name, operator, inverse, layout):
    """The result does not depend on the layout, and a failure still reaches every process."""
    def run(counts):
        p = Problem(operator, inverse, counts)
        p.M = jacobi(p)    # does not depend on the layout
        return p, lambda: CALLS[name](p)

    p, call = run(None)
    want = gathered(p, call())
    p, call = run(layout_of(layout))
    got, errors = together(call)
    assert not errors, errors
    for x, y in zip(gathered(p, got), want):
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12)
    check_failures(call, p.user, sorted({0, LAST}))


def jacobi(p):
    d = 6. + p.rows.random(4)
    return SimpleNamespace(layout=p.rows, shape=(p.rows.n,) * 2,
                           solve=p.user.code(lambda x: (x.T / d).T))


# Factorizations and kernel functions of the user.
class Factor:
    """A solver of the user for the rows of one process."""

    def __init__(self, A, user):
        self.solve = user.code(si.ilu0(A).solve)


def factored(user, build):
    def method(A):
        user.point()
        return build(A)
    return method


FACTORS = {
    "own class": lambda user: factored(user, lambda A: Factor(A, user)),
    "function": lambda user: factored(user, lambda A: user.code(si.ilu0(A).solve)),
    "replaced solve": lambda user: factored(user, lambda A: replaced_solve(si.ilu0(A), user)),
}
SCHWARZ = {"block_jacobi": dist.block_jacobi, "ras": dist.ras, "schur": dist.schur}


@pytest.mark.parametrize("behaviour", ["reuse", "column"])
@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("name", SCHWARZ)
def test_factorization_of_the_user(name, factor, behaviour):
    p = Problem()
    if name == "schur" and factor != "own class":
        pytest.skip("needs the factors")
    setattr(p.user, behaviour, True)

    def run():
        M = SCHWARZ[name](p.A, FACTORS[factor](p.user))
        return M.solve(p.b).copy(), M.solve(p.B).copy()

    want = SCHWARZ[name](p.A, FACTORS[factor](User()))
    got, errors = together(run)
    assert not errors, errors
    for x, b in zip(got, (p.b, p.B)):
        np.testing.assert_allclose(x, want.solve(b), rtol=1e-12)
    # Schur tries the factors of its interior unknowns and can do without them.
    check_failures(run, p.user, sorted({0, LAST}), always=name != "schur")


BUILDS = {
    "matrix": lambda K: K,
    "cached": lambda K: K.cached(max_bytes=10**7),
    "nystrom": lambda K: kernels.nystrom(K, 6),
    "fsai": lambda K: kernels.fsai(K, 3),
    "afn": lambda K: kernels.afn(K, 6, neighbors=3),
    "AFN": lambda K: kernels.AFN(K, 6, neighbors=3),
    "h2": lambda K: kernels.h2(K, leaf_size=8, sample_size=16),
    "hss": lambda K: kernels.hss(K, leaf_size=8, sample_size=16),
}


@pytest.mark.parametrize("name", BUILDS)
def test_kernel_function_fails_on_one_process(name):
    p = Problem()

    def gaussian(x, y, length_scale):
        p.user.point()
        return np.exp(-((x[:, None] - y[None]) ** 2).sum(-1) / length_scale ** 2)

    def run():
        kind = kernels.CustomKernel(gaussian, symmetric=True, smoothness=0, name="user")
        P = BUILDS[name](kernels.matrix(p.X, kind=kind, layout=p.rows, length_scale=.3, noise=.1))
        return P @ p.b, P @ p.B

    check_failures(run, p.user)


def other_matrix(change):
    def apply(p, q):
        q.A = change(q.A, q.user)
    return apply


def other_solver(change):
    def apply(p, q):
        q.M = change(q.M, q.user)
    return apply


def blocks_too(M, user):
    return SimpleNamespace(solve=M.solve, accepts_blocks=True)


def other_vectors(change):
    def apply(p, q):
        q.b, q.B = change(q.b), change(q.B)
    return apply


def nan(x):
    x[0] = np.nan
    return x


# What one process passes instead.
CHANGES = {
    "no M": other_solver(lambda M, user: None),
    "M.solve": other_solver(lambda M, user: M.solve),
    "accepts_blocks": other_solver(blocks_too),
    **{f.__name__: other_solver(f) for f in INVERSES.values()},
    **{f.__name__: other_matrix(f) for f in OPERATORS.values()},
    "float32": other_vectors(lambda x: x.astype(np.float32)),
    "list": other_vectors(lambda x: x.tolist()),
    "column": other_vectors(lambda x: x.reshape(len(x), -1)[:, :1]),
    "short": other_vectors(lambda x: x[:-1]),
    "NaN": other_vectors(nan),
    "no callback": lambda p, q: setattr(q, "callback", None),
}


@several
@pytest.mark.parametrize("what", CHANGES)
@pytest.mark.parametrize("name", CALLS)
def test_one_process_passes_something_else(name, what):
    """All processes raise, or the result is right."""
    want = CALLS[name](Problem())
    p, q = Problem(), Problem()
    CHANGES[what](p, q)
    got, errors = together(lambda: CALLS[name](q if RANK == LAST else p))
    if not errors and what != "no M":
        for x, y in zip(got, want):
            np.testing.assert_allclose(x, y, rtol=1e-6)


@several
@pytest.mark.parametrize("name", CALLS)
def test_processes_disagree_on_blocks(name):
    """Every process makes the same calls. One with a local M for blocks would make fewer."""
    d = 6. + np.arange(48) % 5

    def run(blocks):
        p = Problem()
        mine = d[p.rows.rows]
        p.M = SimpleNamespace(solve=lambda x: (x.T / mine).T, accepts_blocks=blocks)
        return CALLS[name](p)

    want = run(False)
    got, errors = together(lambda: run(RANK == LAST))
    assert not errors, errors
    for x, y in zip(got, want):
        np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("name", CALLS)
def test_flag_of_a_derived_operator_that_raises_on_one_process(name):
    class Rows(type(Problem().A)):
        def matvec(self, x):
            return super().matvec(x)

        @property
        def is_symmetric(self):
            if RANK == LAST:
                raise KeyError("on purpose")
            return True

    p = Problem()
    p.A.__class__ = Rows
    _, errors = together(lambda: CALLS[name](p))
    assert errors and all("on purpose" in e for e in errors), errors


ATTRIBUTES = ["solve", "matvec", "matmat", "__call__", "accepts_blocks", "dtype", "shape", "layout",
              "column_layout", "is_symmetric", "is_hermitian"]


# Without the layout of A nobody knows the communicator.
@pytest.mark.parametrize("which,attribute", [
    (which, name) for which in "AM" for name in ATTRIBUTES if (which, name) != ("A", "layout")])
@pytest.mark.parametrize("name", CALLS)
def test_attribute_that_raises_on_one_process(name, which, attribute):
    p = Problem()
    plain = {"A": p.A, "M": p.M}[which]
    given = {"matvec": p.A.matvec}
    if which == "M":
        given = {attribute if attribute in ("matvec", "__call__") else "solve": p.M.solve}
    given.update(layout=p.rows, shape=plain.shape, dtype=plain.dtype, is_symmetric=True,
                 is_hermitian=True)

    def get(self):
        if RANK == LAST:
            raise KeyError("on purpose")
        if attribute not in given:
            raise AttributeError(attribute)
        return given[attribute]

    members = {k: property(lambda self, v=v: v) for k, v in given.items()}
    setattr(p, which, type("Object", (), {**members, attribute: property(get)})())
    _, errors = together(lambda: CALLS[name](p))
    assert all("on purpose" in e for e in errors or []), errors
