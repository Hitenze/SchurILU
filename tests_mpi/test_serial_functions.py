"""Serial functions raise on every rank for an operator with rows on several processes."""
import faulthandler
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, aslinearoperator

pytest.importorskip("mpi4py")
from mpi4py import MPI

import schurilu as si
from schurilu import distributed as dist
from schurilu.eigen.linalg._trlanczos import SequentialSpace

COMM = MPI.COMM_WORLD
CALLS = {
    "planczos": lambda A, b, M: si.planczos(A, b, M, 5),
    "lanczos_tridiagonal": lambda A, b, M: si.lanczos_tridiagonal(A, b, M, 5),
    "pcg_snapshots": lambda A, b, M: si.pcg_snapshots(A, b, M, base=1, maxiter=5),
    "pcg": lambda A, b, M: si.pcg(A, b, M=M),
    "fgmres": lambda A, b, M: si.fgmres(A, b, M=M),
    "fgmrez": lambda A, b, M: si.fgmrez(A, b, M=M),
}


@pytest.fixture(autouse=True)
def no_hang():
    """End the process if the ranks wait for each other."""
    faulthandler.dump_traceback_later(120, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def problem(owner):
    """A matrix with all rows on one rank. The local rows look like a whole matrix there."""
    n = 20
    A = csr_matrix(diags([-np.ones(n-1), 3.*np.ones(n), -np.ones(n-1)], [-1, 0, 1]))
    rows = dist.RowLayout.from_local_size(n if COMM.rank == owner else 0, COMM)
    local = A if COMM.rank == owner else csr_matrix((0, 0))
    return dist.matrix(A[rows.rows], layout=rows), local, rows.random(1)


def fails_everywhere(match, func, *args):
    with pytest.raises(TypeError, match=match):
        func(*args)
    COMM.Barrier()


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
@pytest.mark.parametrize("owner", sorted({0, COMM.size-1}))
@pytest.mark.parametrize("name", list(CALLS))
def test_distributed_operator_in_a_serial_function(name, owner):
    A, local, b = problem(owner)
    call = CALLS[name]
    if name in ("planczos", "lanczos_tridiagonal", "pcg_snapshots"):    # the solvers take A
        fails_everywhere("A is distributed", call, A, b, None)
    fails_everywhere("A is distributed", call, A.matvec, b, None)
    fails_everywhere("M is distributed", call, local, b, A)
    fails_everywhere("M is distributed", call, local, b, A.matvec)


class Forwarded:
    """A function that passes on the attributes of the method in it, such as __self__."""

    def __init__(self, method):
        self.method = method

    def __getattr__(self, name):
        return getattr(self.method, name)

    def __call__(self, x):
        return self.method(x)


WRAPPERS = {
    "method": lambda f, n: f,
    "partial": lambda f, n: partial(f),
    "matvec": lambda f, n: SimpleNamespace(matvec=f),
    "LinearOperator": lambda f, n: LinearOperator((n, n), matvec=f, dtype=float),
    "matvec of a LinearOperator": lambda f, n: LinearOperator((n, n), matvec=f, dtype=float).matvec,
    "scaled": lambda f, n: 2 * LinearOperator((n, n), matvec=f, dtype=float),
    "sum and adjoint": lambda f, n: (aslinearoperator(np.eye(n)) + LinearOperator(
        (n, n), matvec=f, rmatvec=f, dtype=float).H),
    "matmat": lambda f, n: LinearOperator((n, n), matvec=np.copy, matmat=f, dtype=float),
    "forwarded": lambda f, n: Forwarded(f),
    "solve": lambda f, n: SimpleNamespace(solve=f),
    "solve of a sum": lambda f, n: SimpleNamespace(
        solve=(aslinearoperator(np.eye(n)) + LinearOperator((n, n), matvec=f, dtype=float)).matvec),
    "solve of mixed": lambda f, n: si.mixed(LinearOperator((n, n), matvec=f, dtype=float)),
    "solve of a partial": lambda f, n: SimpleNamespace(solve=partial(f)),
}


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
@pytest.mark.parametrize("wrapper", WRAPPERS)
@pytest.mark.parametrize("name", [*CALLS, "arnoldi"])
def test_distributed_method_in_another_object(name, wrapper):
    """One process has no rows and would be done at once, while the other waits in a product."""
    A, local, b = problem(0)
    op = WRAPPERS[wrapper](A.matvec, len(b))
    if name == "arnoldi":
        if "solve" not in wrapper:
            fails_everywhere("matvec is distributed", si.arnoldi, op, len(b), 3)
        return
    if "solve" not in wrapper:
        fails_everywhere("A is distributed", CALLS[name], op, b, None)
    fails_everywhere("M is distributed", CALLS[name], local, b, op)


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
@pytest.mark.parametrize("wrapper", WRAPPERS)
@pytest.mark.parametrize("name", ["pcg", "fgmres"])
def test_method_of_another_layout(name, wrapper):
    """A has the rows of one process and M those of all."""
    A, local, b = problem(0)
    alone = dist.matrix(local, comm=MPI.COMM_SELF)
    with pytest.raises(ValueError, match="layout must match"):
        CALLS[name](alone, b, WRAPPERS[wrapper](A.matvec, len(b)))
    COMM.Barrier()


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
def test_function_around_a_distributed_product():
    """Serial functions on complete vectors may call distributed products in step."""
    A, _, _ = problem(0)
    rows = A.layout
    full = np.diag(np.full(rows.n, 3.)) - np.eye(rows.n, k=1) - np.eye(rows.n, k=-1)
    b = np.random.default_rng(1).random(rows.n)
    x, info = si.pcg(lambda x: rows.allgather(A @ rows.local(x)), b, tol=1e-10)
    assert info == 0
    np.testing.assert_allclose(x, np.linalg.solve(full, b), rtol=1e-8)


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
def test_distributed_operator_in_arnoldi():
    A, _, b = problem(0)
    fails_everywhere("matvec is distributed", si.arnoldi, A, len(b), 3)
    fails_everywhere("matvec is distributed", si.arnoldi, A.matvec, len(b), 3)


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
def test_distributed_operator_in_extreme():
    A, _, _ = problem(0)
    fails_everywhere("distributed", si.eigen.extreme, A, 2)


EIGEN = {
    "trlan": lambda f, n: si.eigen.trlan(f, n, 2),
    "trlan with a serial space": lambda f, n: si.eigen.trlan(
        f, n, 1, space=SequentialSpace(n, np.random.default_rng(0))),
    "extreme": lambda f, n: si.eigen.extreme(LinearOperator((n, n), matvec=f, dtype=float), 1),
    "extreme, lobpcg": lambda f, n: si.eigen.extreme(
        LinearOperator((n, n), matvec=f, dtype=float), 1, method="lobpcg"),
    "extreme, M": lambda f, n: si.eigen.extreme(
        np.eye(n), 1, M=LinearOperator((n, n), matvec=f, dtype=float)),
    "extreme, preconditioner": lambda f, n: si.eigen.extreme(
        np.eye(n), 1, preconditioner=LinearOperator((n, n), matvec=f, dtype=float)),
    "near": lambda f, n: si.eigen.near(f, 2, 5., n=n, solve_shift=lambda z, b: b),
    "near hermitian": lambda f, n: si.eigen.near(f, 2, 5., n=n, hermitian=True,
                                                 solve_shift=lambda z, b: b),
    "spectrum_bounds": lambda f, n: si.eigen.spectrum_bounds(f, n=n),
}


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
@pytest.mark.parametrize("owner", sorted({0, COMM.size-1}))
@pytest.mark.parametrize("wrapper", [w for w in WRAPPERS if "solve" not in w])
@pytest.mark.parametrize("name", list(EIGEN))
def test_distributed_product_in_a_serial_eigensolver(name, wrapper, owner):
    A, _, b = problem(owner)
    fails_everywhere("distributed", EIGEN[name], WRAPPERS[wrapper](A.matvec, len(b)), len(b))


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
def test_distributed_mass_matrix_with_a_local_solve():
    A, local, b = problem(0)
    M = SimpleNamespace(shape=local.shape, dtype=float, matvec=A.matvec, solve=np.copy)
    for call in (lambda: si.eigen.near(local, 2, 5., M=M, solve_shift=lambda z, b: b),
                 lambda: si.eigen.extreme(local, 1, M=M)):
        with pytest.raises((TypeError, ValueError), match="distributed|nonempty"):
            call()
        COMM.Barrier()


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
@pytest.mark.parametrize("owner", sorted({0, COMM.size-1}))
@pytest.mark.parametrize("name", ["pcg", "fgmres", "fgmrez"])
def test_distributed_preconditioner_of_a_tensor(name, owner):
    torch = pytest.importorskip("torch")
    A, local, b = problem(owner)
    tensors = torch.from_numpy(local.toarray()), torch.from_numpy(b.copy())
    for M in (A, A.matvec, partial(A.matvec), SimpleNamespace(solve=A.matvec)):
        fails_everywhere("M is distributed", CALLS[name], *tensors, M)


@pytest.mark.skipif(COMM.size > 1, reason="needs one process")
@pytest.mark.parametrize("wrapper", ["method", "partial", "LinearOperator", "matvec of a LinearOperator",
                                     "forwarded"])
def test_eigensolvers_with_the_product_of_one_process(wrapper):
    S = diags([-np.ones(39), 3.*np.ones(40), -np.ones(39)], [-1, 0, 1]).tocsr()
    D, w = dist.matrix(S), np.linalg.eigvalsh(S.toarray())
    for f in (D.matvec, D):
        op = WRAPPERS[wrapper](f, 40) if f is not D else D
        r = si.eigen.near(op, 2, 5., n=40,
                          solve_shift=lambda z, b: np.linalg.solve(S.toarray() - z*np.eye(40), b))
        np.testing.assert_allclose(r.eigenvalues, w[-2:])
        low, high = si.eigen.spectrum_bounds(op, n=40)[:2]
        assert low < w[0] + 1e-12 and high > w[-1] - 1e-12
    np.testing.assert_allclose(si.eigen.extreme(D, 2).eigenvalues, w[:2])


def test_operator_of_one_process():
    A, local, b = problem(0)
    A = dist.matrix(local, comm=MPI.COMM_SELF)
    if len(b):
        np.testing.assert_allclose(si.planczos(A, b, m=5), si.planczos(local, b, m=5))
        want, got = [si.lanczos_tridiagonal(op, b, m=5) for op in (local, A)]
        np.testing.assert_allclose(got.d, want.d)
        x, info = si.pcg(local, b, M=dist.matrix(csr_matrix(np.eye(len(b))), comm=MPI.COMM_SELF))
        assert info == 0
