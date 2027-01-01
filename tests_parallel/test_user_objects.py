"""Operators and preconditioners with methods that the user replaced, in every serial function.

FACTORS lists the preconditioners and CALLS the functions. A function that looks past a replaced
method gives the result of the original one.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

import schurilu as si
from schurilu import parallel as sip
from schurilu.utils import fd3d

N = 36
RNG = np.random.default_rng(3)
b, B = RNG.random(N), RNG.random((N, 3))


def matrix(A=None):
    return sp.csr_matrix(fd3d(4, 3, 3) if A is None else A)


def eigenvalues(T):
    return T if isinstance(T, np.ndarray) else np.concatenate([T.d, T.e])


CALLS = {
    "pcg": lambda A, M, b: si.pcg(A, b, M=M, tol=1e-9)[0],
    "pcg, pseudo": lambda A, M, b: si.pcg(A, wide(b), M=M, tol=1e-9, method="pseudo")[0],
    "pcg, block": lambda A, M, b: si.pcg(A, wide(b), M=M, tol=1e-9, method="block")[0],
    "fgmres": lambda A, M, b: si.fgmres(A, b, M=M, tol=1e-9, maxiter=5)[0],
    "fgmres, pseudo": lambda A, M, b: si.fgmres(A, wide(b), M=M, maxiter=5, method="pseudo")[0],
    "fgmres, block": lambda A, M, b: si.fgmres(A, wide(b), M=M, maxiter=5, method="block")[0],
    "fgmrez": lambda A, M, b: si.fgmrez(A, b, M=M, maxiter=5)[0],
    "solve": lambda A, M, b: si.solve(A, b, M=M, solver="pcg", maxiter=5)[0],
    "planczos": lambda A, M, b: eigenvalues(si.planczos(A, b, M, 6)),
    "lanczos_tridiagonal": lambda A, M, b: eigenvalues(si.lanczos_tridiagonal(A, b, M, 6)),
    "pcg_snapshots": lambda A, M, b: si.pcg_snapshots(A, b, M, base=2, maxiter=5).estimate(),
    "arnoldi": lambda A, M, b: si.arnoldi(A if M is None else M.solve, N, 6, v0=b)[1],
}
TENSORS = ["pcg", "pcg, pseudo", "fgmres", "fgmres, pseudo", "fgmrez", "solve"]


def wide(b):
    return torch.from_numpy(B) if isinstance(b, torch.Tensor) else B


FACTORS = {
    "ilu0": si.ilu0, "iluk": si.iluk, "ilut": si.ilut, "ilutp": si.ilutp, "iluc": si.iluc,
    "fsai0": si.fsai0, "superlu": si.superlu, "arms": si.arms,
    "GeMSLR": lambda A: si.GeMSLR(A, nlev=2, k=2),
    "sip.ilu0": sip.ilu0, "sip.iluk": sip.iluk, "sip.ilut": sip.ilut, "sip.fsai0": sip.fsai0,
    "sip.prepare": lambda A: sip.prepare(si.ilu0(A)),
    "mixed": lambda A: si.mixed(si.ilu0(A)),
}


class Scale:
    """The user's method divides by 5. It reuses its output, or takes one column only."""

    def __init__(self, behaviour):
        self.behaviour, self.memory, self.calls = behaviour, {}, 0

    def __call__(self, x):
        self.calls += 1
        if self.behaviour == "column" and x.ndim == 2:
            raise TypeError("one column only")
        y = x / 5
        if self.behaviour == "reuse":
            out = self.memory.setdefault((y.shape, str(y.dtype), type(y)), y * 0)
            out[...] = y
            return out
        return y


def replaced(op, name, method):
    setattr(op, name, method)
    return op


def derived(op, name, method):
    op.__class__ = type("Derived", (type(op),), {name: lambda self, x: method(x)})
    return op


KINDS = {f.__name__: f for f in (replaced, derived)}


@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("behaviour", ["reuse", "column"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("factor", FACTORS)
def test_solve_of_the_user(factor, kind, behaviour, backend):
    A = matrix()
    for name, call in CALLS.items():
        want = call(A, SimpleNamespace(solve=lambda x: x / 5), b)
        method = Scale(behaviour)
        with si.use_backend(backend):
            M = KINDS[kind](FACTORS[factor](A), "solve", method)
            got = call(A, M, b)
        assert method.calls, name
        np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("behaviour", ["reuse", "column"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("factor", ["sip.ilu0", "sip.fsai0", "sip.prepare", "mixed"])
def test_solve_of_the_user_on_tensors(factor, kind, behaviour):
    A = matrix()
    G = torch.sparse_csr_tensor(torch.from_numpy(A.indptr), torch.from_numpy(A.indices),
                                torch.from_numpy(A.data), size=A.shape)
    for name in TENSORS:
        want = CALLS[name](A, SimpleNamespace(solve=lambda x: x / 5), b)
        method = Scale(behaviour)
        M = KINDS[kind](FACTORS[factor](A), "solve", method)
        got = CALLS[name](G, M, torch.from_numpy(b))
        assert method.calls, name
        np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-12, err_msg=name)
