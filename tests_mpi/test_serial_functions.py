"""Serial functions raise on every rank for an operator with rows on several processes."""
import faulthandler

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

pytest.importorskip("mpi4py")
from mpi4py import MPI

import schurilu as si
from schurilu import distributed as dist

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


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
def test_distributed_operator_in_arnoldi():
    A, _, b = problem(0)
    fails_everywhere("matvec is distributed", si.arnoldi, A, len(b), 3)
    fails_everywhere("matvec is distributed", si.arnoldi, A.matvec, len(b), 3)


EIGEN = {
    "trlan": lambda f, n: si.eigen.trlan(f, n, 2),
    "near": lambda f, n: si.eigen.near(f, 2, 5., n=n, solve_shift=lambda z, b: b),
    "near hermitian": lambda f, n: si.eigen.near(f, 2, 5., n=n, hermitian=True,
                                                 solve_shift=lambda z, b: b),
    "spectrum_bounds": lambda f, n: si.eigen.spectrum_bounds(f, n=n),
}


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
@pytest.mark.parametrize("owner", sorted({0, COMM.size-1}))
@pytest.mark.parametrize("name", list(EIGEN))
def test_distributed_product_in_a_serial_eigensolver(name, owner):
    A, _, b = problem(owner)
    fails_everywhere("distributed", EIGEN[name], A.matvec, len(b))


@pytest.mark.skipif(COMM.size == 1, reason="needs several processes")
@pytest.mark.parametrize("owner", sorted({0, COMM.size-1}))
@pytest.mark.parametrize("name", ["pcg", "fgmres"])
def test_distributed_preconditioner_of_a_tensor(name, owner):
    torch = pytest.importorskip("torch")
    A, local, b = problem(owner)
    tensors = torch.from_numpy(local.toarray()), torch.from_numpy(b.copy())
    for M in (A, A.matvec):
        fails_everywhere("M is distributed", CALLS[name], *tensors, M)


def test_operator_of_one_process():
    A, local, b = problem(0)
    A = dist.matrix(local, comm=MPI.COMM_SELF)
    if len(b):
        np.testing.assert_allclose(si.planczos(A, b, m=5), si.planczos(local, b, m=5))
        want, got = [si.lanczos_tridiagonal(op, b, m=5) for op in (local, A)]
        np.testing.assert_allclose(got.d, want.d)
        x, info = si.pcg(local, b, M=dist.matrix(csr_matrix(np.eye(len(b))), comm=MPI.COMM_SELF))
        assert info == 0
