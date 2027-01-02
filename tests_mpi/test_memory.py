"""One process runs out of memory in any allocation of vectors. All processes raise."""

import importlib.util
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mpi4py")

from schurilu import distributed as dist
from schurilu import eigen, kernels
from schurilu import ilu0

from .guard import SIDE, together
from .test_user_code import CALLS, LAST, RANK, Problem, no_hang    # noqa: F401


@pytest.fixture(scope="module")
def memory(tmp_path_factory):
    """A module that makes NumPy allocations fail."""
    source = Path(__file__).with_name("allocfail.c")
    # Every process builds its own, since they can run on machines without common files.
    path = tmp_path_factory.mktemp("allocfail") / f"allocfail{RANK}.so"
    compiler = (sysconfig.get_config_var("CC") or "cc").split()
    built = False
    try:
        subprocess.run([*compiler, "-shared", "-fPIC", "-w",
                        f"-I{sysconfig.get_paths()['include']}", f"-I{np.get_include()}",
                        str(source), "-o", str(path)], check=True, capture_output=True)
        built = True
    except (OSError, subprocess.CalledProcessError) as exc:
        print(exc, getattr(exc, "stderr", ""), file=sys.stderr)
    if not all(SIDE.allgather(built)):
        pytest.skip("needs a C compiler and the Python headers")
    spec = importlib.util.spec_from_file_location("allocfail", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUILDS = {
    "matrix": lambda p: dist.matrix(p.local, layout=p.rows) @ p.b,
    "block_jacobi": lambda p: dist.block_jacobi(p.A, ilu0).solve(p.B),
    "ras": lambda p: dist.ras(p.A, ilu0).solve(p.B),
    "schur": lambda p: dist.schur(p.A, ilu0).solve(p.B),
    "adjoint": lambda p: p.A.H @ p.B,
    "norms": lambda p: (p.rows.norm(p.b), p.rows.column_norms(p.B), p.rows.dot(p.b, p.b)),
    "kernel matrix": lambda p: kernels.matrix(p.X, layout=p.rows, noise=.1) @ p.B,
    "nystrom": lambda p: kernels.nystrom(kernels.matrix(p.X, layout=p.rows, noise=.1), 20).solve(p.b),
    "fsai": lambda p: kernels.fsai(kernels.matrix(p.X, layout=p.rows, noise=.1), 5).solve(p.b),
}


def check_allocations(memory, p, call, threshold):
    _, errors = together(lambda: call(p))
    assert not errors, errors
    memory.arm(threshold, 0)
    call(p)
    total = SIDE.bcast(memory.disarm(), root=LAST)
    assert total
    for number in range(1, total + 1):
        memory.arm(threshold if RANK == LAST else sys.maxsize, number)
        try:
            together(lambda: call(p))
        finally:
            memory.disarm()


@pytest.mark.parametrize("name", [*CALLS, *BUILDS])
def test_allocation_fails_on_one_process(name, memory):
    p = Problem(n=1600)
    check_allocations(memory, p, CALLS.get(name) or BUILDS[name], 4 * p.rows.nloc)


@pytest.mark.parametrize("vectors, call", [
    (4, lambda A: eigen.extreme(A, 1, which="LA")),
    (4, lambda A: eigen.extreme(A, 4, which="LA", m=6)),
    (12, lambda A: eigen.eigs(A, 3, which="LM", m=12))], ids=["extreme", "restarts", "eigs"])
def test_basis_does_not_fit_on_one_process(vectors, call, memory):
    p = Problem(n=1600)
    check_allocations(memory, p, lambda p: call(p.A), 8 * vectors * p.rows.nloc)
