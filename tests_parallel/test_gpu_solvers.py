"""PCG and FGMRES on an Apple GPU against the solvers on the CPU."""
import functools
import os
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
from scipy import sparse
from scipy.sparse.linalg import splu

import schurilu as si
import schurilu.parallel as sip
from schurilu.gpu import _krylov
from schurilu.gpu._csr import power2
from schurilu.mixed import Mixed
from schurilu.utils import fd3d

from test_gpu_kernels import no_mps

pytestmark = no_mps
METHODS: Any = {"pcg": si.fsai0, "fgmres": si.ilu0}
both = pytest.mark.parametrize("solver", ["pcg", "fgmres"])


def rhs(n, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


def matrix(A):
    return sip.SpMV(A.astype(np.float32), device="mps")


def tensor(v):
    return torch.from_numpy(np.asarray(v, np.float32)).to("mps")


def array(x):
    return x.cpu().numpy().astype(np.float64)


def error(A, x, b):
    return np.linalg.norm(b - A @ x) / np.linalg.norm(b)


def grid(n):
    return fd3d(n, n, n)


def ill_conditioned(n=12, ratio=1e6):
    """Diffusion on a grid with coefficients between 1 and ratio."""
    D, I = sparse.diags([np.ones(n), -np.ones(n)], [0, -1], shape=(n + 1, n)), sparse.eye(n)
    D = sparse.vstack([sparse.kron(sparse.kron(X, Y), Z) for X, Y, Z in ((D, I, I), (I, D, I), (I, I, D))])
    k = ratio ** np.random.default_rng(3).random(D.shape[0])
    return sparse.csr_matrix(D.T @ sparse.diags(k) @ D)


def canceling():
    """A and x with A x = [1, 1, 1, 1, 1], where the first row has the terms 2**54, 2**26 and 1."""
    s, t = 2.**27, 2.**13
    A = np.diag([0, 1 / t, 1, 1 / t, 1 / s])
    A[0] = [s, t, 1, -t, -s]
    return sparse.csr_matrix(A), np.array([s, t, 1, t, s])


@both
@pytest.mark.parametrize("tol", [1e-3, 1e-8, 1e-12])
def test_double_results(solver, tol):
    A = fd3d(18, 17, 16)
    b, solve, method = rhs(A.shape[0]), getattr(si, solver), METHODS[solver]
    norms: list = []
    x, info = solve(A, b, M=si.mixed(method(matrix(A))), tol=tol, callback=norms.append)
    assert info == 0 and x.dtype == np.float64 and x.shape == b.shape
    assert error(A, x, b) <= 1.001 * tol
    np.testing.assert_allclose(norms[-1], np.linalg.norm(b - A @ x), rtol=1e-2)
    expected: list = []
    solve(A, b, M=method(A), tol=tol, callback=expected.append)
    assert abs(len(norms) - len(expected)) <= 3 + .25 * len(expected)


@both
def test_duplicate_entries(solver):
    """A can hold an entry in parts. An Apple GPU gets their sums in single precision."""
    A = grid(6)
    parts = (np.repeat(A.data / 2, 2), np.repeat(A.indices, 2), 2 * A.indptr)
    b, M = rhs(216), si.mixed(METHODS[solver](matrix(A)))
    x, info = getattr(si, solver)(sparse.csr_matrix(parts, shape=A.shape), b, M=M, tol=1e-10)
    assert info == 0 and error(A, x, b) <= 1.001e-10


@both
@pytest.mark.parametrize("values,total", [
    (np.array([True, True]), 2), (np.array([100, 100], np.int8), 200),
    (np.array([2**24, 1, -2**24, 1], np.float32), 2)])
def test_duplicates_in_a_narrow_type(solver, values, total):
    """They are added in double precision, as on the CPU."""
    zeros = np.zeros(len(values), int)
    A = sparse.coo_matrix((values, (zeros, zeros)), shape=(1, 1))
    M = si.mixed(METHODS[solver](matrix(sparse.eye(1, format="csr"))))
    x, info = getattr(si, solver)(A, np.ones(1), M=M, tol=1e-6)
    assert info == 0 and abs(total * x[0] - 1) <= 1e-6


@both
@pytest.mark.parametrize("tol", [1e-2, 1e-5])
@pytest.mark.parametrize("preconditioned", [True, False])
def test_single_results(solver, tol, preconditioned):
    A = fd3d(18, 17, 16)
    G, b, solve = matrix(A), rhs(A.shape[0]).astype(np.float32), getattr(si, solver)
    M = METHODS[solver](G) if preconditioned else None
    norms: list = []
    x, info = solve(G, tensor(b), M=M, tol=tol, callback=norms.append)
    assert info == 0 and x.dtype == torch.float32 and x.device == G.device and x.shape == b.shape
    assert error(A, array(x), b) <= 1.001 * tol
    np.testing.assert_allclose(norms[-1], np.linalg.norm(b - A @ array(x)), rtol=1e-2)
    expected: list = []
    M = METHODS[solver](A) if preconditioned else None
    solve(A, b, M=M, tol=tol, callback=expected.append)
    assert abs(len(norms) - len(expected)) <= 3 + .25 * len(expected)


@both
def test_vectors_do_not_change(solver):
    A = grid(8)
    G, b, x0 = matrix(A), tensor(rhs(512)), tensor(rhs(512, 1))
    before = b.clone(), x0.clone()
    M = METHODS[solver](G)

    def overwrites(r):
        z = M.solve(r)
        r.zero_()
        return z

    x, info = getattr(si, solver)(G, b, x0=x0, M=overwrites, tol=1e-4)
    assert info == 0 and error(A, array(x), array(b)) < 1.001e-4
    assert torch.equal(b, before[0]) and torch.equal(x0, before[1])


@both
def test_starting_vector(solver):
    A = grid(10)
    G, b, solve = matrix(A), rhs(1000), getattr(si, solver)
    M = METHODS[solver](G)
    good = splu(A.tocsc()).solve(b)
    norms: list = []
    x, info = solve(A, b, x0=good, M=si.mixed(M), tol=1e-10, callback=norms.append)
    assert info == 0 and not norms and np.array_equal(x, good)
    y, info = solve(G, tensor(b), x0=tensor(good), M=M, tol=1e-4, callback=norms.append)
    assert info == 0 and not norms and torch.equal(y, tensor(good))
    solve(G, tensor(b), M=M, tol=1e-4, callback=norms.append)
    steps = len(norms)
    norms.clear()
    solve(G, tensor(b), x0=tensor(1e30 * rhs(1000, 2)), M=M, tol=1e-4, callback=norms.append)
    assert len(norms) == steps    # no digit of b is left in b - A x0, so x starts from zero
    for start in (good + 1e-3 * rhs(1000, 2), 1e4 * rhs(1000, 2)):
        x, info = solve(A, b, x0=start, M=si.mixed(M), tol=1e-9)
        assert info == 0 and error(A, x, b) <= 1.001e-9
        y, info = solve(G, tensor(b), x0=tensor(start), M=M, tol=1e-4)
        assert info == 0 and error(A, array(y), b) <= 1.001e-4


@both
def test_zero_right_hand_side(solver):
    A = grid(6)
    G, solve = matrix(A), getattr(si, solver)
    M = METHODS[solver](G)
    x, info = solve(A, np.zeros(216), M=si.mixed(M))
    assert info == 0 and not x.any()
    y, info = solve(G, torch.zeros(216, device="mps"), M=M)
    assert info == 0 and not y.any()
    y, info = solve(G, torch.zeros(216, device="mps"), x0=tensor(rhs(216)), M=M, atol=1e-3)
    assert info == 0 and np.linalg.norm(A @ array(y)) <= 1.01e-3


@both
@pytest.mark.parametrize("maxiter", [0, 1, 7, 12])
def test_iteration_limit(solver, maxiter):
    A = grid(16)
    G, b, solve = matrix(A), rhs(4096), getattr(si, solver)
    M = METHODS[solver](G)
    expected: list = []
    solve(A, b, M=METHODS[solver](A), tol=1e-12, maxiter=maxiter, callback=expected.append)
    options = dict(tol=1e-12, maxiter=maxiter)
    for run in (lambda f: solve(A, b, M=si.mixed(M), callback=f, **options),
                lambda f: solve(G, tensor(b), M=M, callback=f, **options)):
        norms: list = []
        x, info = run(norms.append)
        assert info == max(maxiter, 1) and len(norms) == maxiter
        np.testing.assert_allclose(norms, expected, rtol=1e-2)
        x = array(x) if isinstance(x, torch.Tensor) else x
        assert np.any(x) == (maxiter > 0)


@pytest.mark.parametrize("restart", [1, 4, 30])
def test_restarts(restart):
    A = grid(12)
    G, b = matrix(A), rhs(1728)
    M, counts = si.ilu0(G), []
    for op, vector, P in ((A, b, si.ilu0(A)), (A, b, si.mixed(M)), (G, tensor(b), M)):
        norms: list = []
        x, info = si.fgmres(op, vector, M=P, tol=1e-4, restart=restart, callback=norms.append)
        assert info == 0
        counts.append(len(norms))
    assert max(counts) <= 1.1 * min(counts) + 2


def test_absolute_tolerance():
    A = grid(10)
    G, b = matrix(A), rhs(1000)
    M = si.fsai0(G)
    x, info = si.pcg(A, b, M=si.mixed(M), tol=0, atol=1e-7)
    assert info == 0 and 1e-9 < np.linalg.norm(b - A @ x) <= 1.001e-7
    y, info = si.pcg(G, tensor(b), M=M, tol=0, atol=1e-2)
    assert info == 0 and 1e-4 < np.linalg.norm(b - A @ array(y)) <= 1.001e-2


@both
def test_ill_conditioned(solver):
    """Double precision is reached far beyond the accuracy of single precision."""
    A = ill_conditioned()
    b = rhs(1728)
    x, info = getattr(si, solver)(A, b, M=si.mixed(METHODS[solver](matrix(A))), tol=1e-10, maxiter=20000)
    assert info == 0 and error(A, x, b) <= 1.001e-10


def test_long_cycle():
    """The basis stays orthogonal, else this takes 600 steps without convergence."""
    A = ill_conditioned()
    b, diagonal = rhs(1728), tensor(1 / A.diagonal())
    norms: list = []
    x, info = si.fgmres(matrix(A), tensor(b), M=lambda r: diagonal * r, tol=1e-3, restart=200,
                        callback=norms.append)
    assert info == 0 and error(A, array(x), b) <= 1.01e-3 and len(norms) < 180


@both
@pytest.mark.parametrize("ratio", [1, 1e4])
def test_limit_of_single_precision(solver, ratio):
    """An unreachable tolerance ends the solve early, with about the best x that float32 can hold."""
    A = ill_conditioned(16, ratio).astype(np.float32).astype(np.float64)
    G, b = matrix(A), rhs(4096).astype(np.float32)
    best = splu(A.tocsc()).solve(b.astype(np.float64)).astype(np.float32)
    norms: list = []
    x, info = getattr(si, solver)(G, tensor(b), M=METHODS[solver](G), tol=1e-12, maxiter=5000,
                                  callback=norms.append)
    assert 0 < info == len(norms) < 150
    assert error(A, array(x), b) < 1.5 * error(A, best.astype(np.float64), b)
    np.testing.assert_allclose(norms[-1], np.linalg.norm(b - A @ array(x)), rtol=1e-2)


@both
def test_inexact_powers(solver, monkeypatch):
    """The powers that torch.ldexp multiplies by on an Apple GPU can be a little off 2**k."""
    k = np.arange(-126, 128)
    powers = power2(torch.from_numpy(k).to("mps"), torch.float32)
    assert (powers.cpu().numpy() == np.ldexp(np.float32(1), k)).all()
    P, b = si.mixed(METHODS[solver](matrix(grid(8)))), tensor(1e-3 * rhs(512))
    expected, exact = P(b), torch.ldexp
    monkeypatch.setattr(torch, "ldexp", lambda x, k: exact(x, k) * (1 - 2. ** -23))
    assert (P(b) == expected).all()
    test_limit_of_single_precision(solver, 1)


def test_float32_arrays():
    A = grid(10).astype(np.float32)
    b = rhs(1000).astype(np.float32)
    x, info = si.pcg(A, b, M=si.mixed(si.fsai0(matrix(A))), tol=1e-5)
    assert info == 0 and x.dtype == np.float32
    assert error(A.astype(np.float64), x.astype(np.float64), b) <= 1.001e-5


@both
def test_float32_arrays_at_the_iteration_limit(solver):
    """info counts the steps, also if the last one reaches the accuracy of x in float32."""
    A = grid(12).astype(np.float32)
    b, M = rhs(1728).astype(np.float32), si.mixed(METHODS[solver](matrix(A)))
    for maxiter in range(15, 31):
        norms: list = []
        x, info = getattr(si, solver)(A, b, M=M, tol=1e-12, maxiter=maxiter, callback=norms.append)
        assert 0 < info == len(norms) <= maxiter


@both
@pytest.mark.parametrize("size", [1e-30, 1e-12, 1e12, 1e30])
def test_scaling(solver, size):
    """The sizes of A, M and b do not matter as long as float32 holds the solution."""
    A, b, solve = grid(9), rhs(729), getattr(si, solver)
    S = sparse.csr_matrix(size * A)
    G = matrix(S)
    M = METHODS[solver](G)
    for c in (1e-150, 1., 1e150):
        x, info = solve(S, c * b, M=si.mixed(M), tol=1e-9)
        assert info == 0 and error(S, x, c * b) <= 1.001e-9
    y, info = solve(G, tensor(size * b), M=M, tol=1e-4)
    assert info == 0 and error(S, array(y), size * b) <= 1.001e-4


@both
def test_solution_beyond_float32(solver):
    """x overflows in float32, or underflows to zero."""
    A = sparse.csr_matrix(1e-25 * grid(8))
    G, b = matrix(A), 1e20 * rhs(512)
    M = METHODS[solver](G)
    x, info = getattr(si, solver)(A, b, M=si.mixed(M), tol=1e-9)
    assert info == 0 and error(A, x, b) <= 1.001e-9
    with pytest.raises(ValueError, match="too large for float32"):
        getattr(si, solver)(G, tensor(b), M=M, tol=1e-4)
    G = matrix(1e50 * A)
    x, info = getattr(si, solver)(G, tensor(1e-40 * b), M=METHODS[solver](G), tol=1e-4)
    assert info != 0 and not x.any()


def test_breakdown():
    A = grid(8)
    shifted = sparse.csr_matrix(A - 2 * sparse.eye(512))
    G, b = matrix(shifted), rhs(512)
    _, expected = si.pcg(shifted, b, tol=1e-10)
    assert expected < 0
    norms: list = []
    for run in (lambda: si.pcg(shifted, b, M=si.mixed(si.fsai0(matrix(A))), callback=norms.append),
                lambda: si.pcg(G, tensor(b), callback=norms.append),
                lambda: si.pcg(matrix(A), tensor(b), M=lambda r: -r, callback=norms.append)):
        norms.clear()
        x, info = run()
        assert info < 0 and len(norms) == -info
        assert np.isfinite(array(x) if isinstance(x, torch.Tensor) else x).all()


def test_singular_matrix():
    """A graph Laplacian with a right-hand side in its range and with one outside of it."""
    n = 400
    A = sparse.diags([-np.ones(n - 1), np.r_[1, 2 * np.ones(n - 2), 1], -np.ones(n - 1)], [-1, 0, 1],
                     format="csr")
    G, b = matrix(A), rhs(n)
    b -= b.mean()
    x, info = si.pcg(G, tensor(b), tol=1e-3, maxiter=4000)
    assert info == 0 and error(A, array(x), b) <= 1.001e-3
    for solver in ("pcg", "fgmres"):
        x, info = getattr(si, solver)(G, tensor(b + 1), tol=1e-3, maxiter=2000)
        assert info != 0


def test_solver_on_the_cpu_goes_on(monkeypatch):
    """Without progress on the GPU the solver on the CPU continues with x and the step count."""
    monkeypatch.setattr(_krylov, "_PATIENCE", 0)
    A = grid(12)
    b, M = rhs(1728), si.mixed(si.fsai0(matrix(A)))
    norms: list = []
    x, info = si.pcg(A, b, M=M, tol=1e-10, callback=norms.append)
    assert info == 0 and error(A, x, b) <= 1.001e-10 and len(norms) < 60
    norms.clear()
    x, info = si.pcg(A, b, M=M, tol=1e-15, maxiter=20, callback=norms.append)
    assert info == len(norms) == 20


class Script:
    """Cycles with given norms and changes, for A = 1 and vectors of one entry."""

    drop, patience, setbacks = .1, 1000., 2.

    def __init__(self, b, *cycles, fresh=True, rounding=0.):
        self.b, self.cycles, self.fresh, self.rounding = b, list(cycles), fresh, rounding
        self.forgets = 0

    def run(self, r, norm, exponent, goal, limit, report):
        self.goal = goal
        steps, norm, change = self.cycles.pop(0)
        report([norm] * (steps - 1))
        return _krylov._Cycle(change, steps, norm, fresh=self.fresh)

    def residual(self, x):
        r = self.b - x
        return r, abs(r), 0, self.rounding

    def add(self, x, d, exponent):
        return x + d

    def returned(self, x, norm, exponent):
        return np.hypot(norm, self.rounding), exponent

    def forget(self):
        self.forgets += 1

    def solve(self, tol, limit=100):
        norms: list = []
        x, info, used = _krylov._iterate(self, self, 0., lambda exponent: tol, limit, norms.append)
        assert len(norms) == used and np.isclose(norms[-1], self.returned(x, abs(self.b - x), 0)[0])
        return x, info, used


def test_cycles_with_wrong_residuals():
    """The search direction is dropped where a cycle misses the true residual by more than 2%."""
    good = Script(1., (5, .1, .9), (5, .01, .09))
    assert good.solve(.0101)[1:] == (0, 10) and good.forgets == 0
    drifts = Script(1., (5, .1, .85), (5, .01, .14))
    assert drifts.solve(.0101)[1:] == (0, 10) and drifts.forgets == 1


def test_cycles_that_fail():
    worse = Script(1., (5, .1, .9), (5, .01, 7.), (5, .01, 7.), fresh=False)
    norms: list = []
    x, info, used = _krylov._iterate(worse, worse, 0., lambda exponent: 1e-3, 100, norms.append)
    assert (x, info, used) == (.9, None, 15)    # a second try is without the old direction
    worse = Script(1., (5, .1, .9), (5, .01, np.inf))
    assert _krylov._iterate(worse, worse, 0., lambda exponent: 1e-3, 100, None) == (.9, None, 10)
    slow = Script(1., *[(5, .9 ** (i + 1), .9 ** i - .9 ** (i + 1)) for i in range(20)])
    slow.patience = 12
    assert slow.solve(1e-3)[1:] == (None, 15)


def test_cycles_beyond_the_rounding_of_x():
    held = Script(1., (5, .1, .9), (5, .01, .09), (5, .001, .009), rounding=.02)
    assert held.solve(.001)[1:] == (None, 10)
    close = Script(1., (5, .1, .9), (5, .021, .079), (5, .009, .012), rounding=.02)
    assert close.solve(.022)[1:] == (0, 15) and np.isclose(close.goal, .011)
    last = Script(1., (5, .1, .9), (5, .01, .09), rounding=.02)
    assert last.solve(.001, limit=10)[1:] == (10, 10)    # no step is left for another solver


@both
def test_backend_keeps_the_loop_on_the_cpu(monkeypatch, solver):
    def refuse(*args):
        raise AssertionError("ran on the GPU")

    monkeypatch.setattr(_krylov, "corrected", refuse)
    A = grid(8)
    b, M = rhs(512), si.mixed(METHODS[solver](matrix(A)))
    for backend in ("python", "cpp"):
        x, info = getattr(si, solver)(A, b, M=M, tol=1e-9, backend=backend)
        assert info == 0 and error(A, x, b) <= 1.001e-9
    B = np.stack([b, 2 * rhs(512, 1)], axis=1)
    X, block = getattr(si, solver)(A, B, M=M, tol=1e-9)
    assert not block.any() and np.linalg.norm(B - A @ X) <= 1.001e-9 * np.linalg.norm(B)


@both
def test_wrong_inputs(solver):
    A = grid(6)
    G, solve = matrix(A), getattr(si, solver)
    b, M = tensor(rhs(216)), METHODS[solver](G)
    host = METHODS[solver](A.astype(np.float32))
    for args, options, kind, message in (
            ((G, rhs(216)), {}, TypeError, "b must be a torch tensor on mps"),
            ((G, b.cpu()), {}, ValueError, "b must be on mps"),
            ((G, b[:-1]), {}, ValueError, "b must have shape"),
            ((G, torch.stack([b, b], 1)), {}, NotImplementedError, "one right-hand side"),
            ((G, b * float("nan")), {}, ValueError, "b contains NaN"),
            ((G, b.to(torch.complex64)), {}, TypeError, "complex"),
            ((G, b.clone().requires_grad_()), {}, ValueError, "autograd"),
            ((G, b), {"x0": b.cpu()}, ValueError, "x0 must be on mps"),
            ((G, b), {"M": host}, TypeError, "preconditioner must be on mps"),
            ((G, b), {"M": METHODS[solver](matrix(grid(5)))}, ValueError, "shape"),
            ((G, b), {"M": lambda r: r.cpu()}, TypeError, "must return a torch tensor on mps"),
            ((G, b), {"M": lambda r: r[:-1]}, ValueError, "output must have shape"),
            ((G, b), {"M": lambda r: r * float("nan")}, ValueError, "preconditioner returned NaN"),
            ((G, b), {"tol": -1.}, ValueError, "tol must be"),
            ((G, b), {"maxiter": -1}, ValueError, "maxiter"),
            ((G, b), {"method": "one"}, ValueError, "method must be"),
            ((G, b), {"block_size": 0}, ValueError, "block_size must be"),
            ((G, b), {"method": "pseudo", "block_size": 4}, ValueError, "not an option")):
        with pytest.raises(kind, match=message):
            solve(*args, **options)
    x, info = solve(G, b[:, None], M=si.mixed(M), tol=1e-4, method="block", block_size=4)
    assert info == 0 and x.shape == (216,)
    with pytest.raises(TypeError, match="use fgmres"):
        si.fgmrez(G, b)
    with pytest.raises(ValueError, match="deflation must be"):
        si.fgmres(G, b, deflation="one")
    with pytest.raises(NotImplementedError, match="MPS devices have no double precision"):
        solve(torch.eye(216, device="mps"), b)    # only a matrix from sip.SpMV iterates there
    assert si.fgmres(G, b, M=M, tol=1e-4, deflation="rank")[1] == 0


def test_callback_errors_pass_through():
    A = grid(8)
    G = matrix(A)

    def stop(norm):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        si.pcg(G, tensor(rhs(512)), M=si.fsai0(G), callback=stop)


@pytest.mark.parametrize("long", [False, True])
def test_accurate_residual(long):
    """b - A x for x near the solution keeps its digits, also in rows with thousands of entries."""
    n = 3000
    A = sparse.csr_matrix(fd3d(10, 15, 20), dtype=np.float32).tolil()
    if long:
        A[7] = rhs(n).astype(np.float32)
    A = sparse.csr_matrix(A)
    x = rhs(n, 1).astype(np.float32)
    exact = A.astype(np.longdouble) @ x.astype(np.longdouble)
    b = (exact * (1 + 1e-7 * rhs(n, 2))).astype(np.float32)
    r = matrix(A)._csr.subtract_from(tensor(b), tensor(x)).cpu().numpy()
    expected = (b - exact).astype(np.float64)
    np.testing.assert_allclose(r, expected, rtol=0, atol=1e-5 * np.abs(expected).max())


def test_fast_math():
    """The accurate residual does not depend on a switch of PyTorch that allows inexact sums."""
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider",
                             __file__, "-k", "test_accurate_residual or test_limit"],
                            env={**os.environ, "PYTORCH_MPS_FAST_MATH": "1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout


@both
def test_replaced_solve(solver):
    """A solve that the user has replaced is called, and it can overwrite its input."""
    A = grid(8)
    G, b, solve = matrix(A), rhs(512), getattr(si, solver)
    calls: list = []

    def replace(M):
        own = M.solve

        @functools.wraps(own)    # it keeps the name of our module
        def overwrites(r):
            calls.append(None)
            z = own(r)
            r[...] = 0
            return z

        M.solve = overwrites
        return M

    class Derived(Mixed):
        def solve(self, r):
            calls.append(None)
            return super().solve(r)

    derived = Derived(METHODS[solver](G))
    for M in (replace(si.mixed(METHODS[solver](G))), si.mixed(replace(METHODS[solver](G))), derived):
        calls.clear()
        x, info = solve(A, b, M=M, tol=1e-9)
        assert info == 0 and calls and error(A, x, b) <= 1.001e-9
    for M in (replace(si.mixed(METHODS[solver](G))), replace(METHODS[solver](G)), derived):
        calls.clear()
        y, info = solve(G, tensor(b), M=M, tol=1e-4)
        assert info == 0 and calls and error(A, array(y), b) <= 1.001e-4


@both
def test_strided_result_of_the_preconditioner(solver):
    A = grid(8)
    G, b, F = matrix(A), tensor(rhs(512)), METHODS[solver](matrix(A))
    results = []
    for M in (F.solve, lambda r: F.solve(torch.stack((r, r + 1), 1))[:, 0]):
        norms: list = []
        x, info = getattr(si, solver)(G, b, M=M, tol=1e-4, callback=norms.append)
        assert info == 0 and error(A, array(x), array(b)) <= 1.001e-4
        results.append(len(norms))
    assert abs(results[0] - results[1]) <= 1


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("method", [si.ilut, si.ilu0])
def test_rows_in_different_units(seed, method):
    """The first cycle makes the residual larger, and the next ones remove its error."""
    units = sparse.diags(10. ** np.random.default_rng(seed).uniform(-3, 3, 729))
    A, b = sparse.csr_matrix(units @ grid(9)).astype(np.float32), np.ones(729, np.float32)
    M = sip.prepare(method(A), device="mps")
    for tol in (.1, .02):
        x, info = si.fgmres(matrix(A), tensor(b), M=M, tol=tol)
        assert info == 0 and error(A.astype(np.float64), array(x), b) <= 1.001 * tol


@pytest.mark.parametrize("ratio", [1e6, 1e7])
def test_best_x_of_rows_in_different_units(ratio):
    """FGMRES goes on after cycles that make x worse, to about the best x that float32 can hold."""
    d = np.where(np.random.default_rng(0).permutation(1728) < 864, ratio, 1.)
    A = (sparse.diags(d) @ grid(12)).tocsr().astype(np.float32).astype(np.float64)
    G, b = matrix(A), rhs(1728).astype(np.float32)
    best = splu(A.tocsc()).solve(b.astype(np.float64)).astype(np.float32)
    norms: list = []
    x, info = si.fgmres(G, tensor(b), M=si.ilu0(G), callback=norms.append)
    assert 0 < info == len(norms) < 200
    assert error(A, array(x), b) < 2 * error(A, best.astype(np.float64), b) < 1


@both
@pytest.mark.parametrize("start", [None, np.ones(5)])
def test_cancellation_within_a_row(solver, start):
    """The products of the first row are so large that its residual on the GPU is all rounding."""
    t = 2.**-25
    A = np.diag([0, t, t, t, t])
    A[0] = [2.**25, 1, t, -1, -2.**25]
    b = t * np.array([0., 1, 1, 1, 1])
    x, info = getattr(si, solver)(matrix(sparse.csr_matrix(A)), tensor(b), tol=1e-6,
                                  x0=None if start is None else tensor(start))
    assert info != 0 or error(A, array(x), b) <= 1.001e-6


@both
def test_cancellation_beyond_double_precision(solver):
    """A product in double precision also loses the middle term of the first row, which is the residual."""
    A, x = canceling()
    _, info = getattr(si, solver)(matrix(A), tensor([0, 1, 1, 1, 1]), x0=tensor(x), tol=1e-6)
    assert info != 0    # float32 cannot hold the solution


@both
def test_exact_solution_with_cancellation(solver):
    """It is accepted, although a product in double precision misses it."""
    t = 2.**-27
    A = np.array([[2.**27, t, -2.**27], [0, t, 0], [0, 0, t]])
    x, info = getattr(si, solver)(matrix(sparse.csr_matrix(A)), tensor([t, t, t]), x0=tensor([1, 1, 1]),
                                  tol=1e-6)
    assert info == 0 and array(x).tolist() == [1, 1, 1]


@both
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.int16])
def test_final_check_for_narrow_types(solver, dtype):
    """NumPy has no bfloat16. A tolerance below the rounding of the GPU asks for the check."""
    b = torch.ones(3, dtype=dtype, device="mps")
    x, info = getattr(si, solver)(matrix(sparse.eye(3, format="csr")), b, x0=tensor(np.ones(3)), tol=1e-12)
    assert info == 0 and array(x).tolist() == [1, 1, 1]


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_default_dtype_of_pytorch(dtype):
    """It must not decide the precision of a check."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        test_cancellation_within_a_row("fgmres", np.ones(5))
    finally:
        torch.set_default_dtype(before)


@both
def test_replaced_product(solver):
    G = matrix(grid(6))
    G.matvec = lambda x: 2 * x
    with pytest.raises(TypeError, match="product of its own"):
        getattr(si, solver)(G, tensor(rhs(216)))


@both
def test_boolean_matrix(solver):
    A, b = sparse.eye(50, format="csr"), rhs(50)
    x, info = getattr(si, solver)(A.astype(bool), b, M=si.mixed(METHODS[solver](matrix(A))), tol=1e-10)
    assert info == 0 and np.linalg.norm(x - b) <= 1.001e-10 * np.linalg.norm(b)


@both
@pytest.mark.parametrize("size", [1e-37, 1e-39, 1e-42])
def test_small_right_hand_side(solver, size):
    """The GPU takes subnormal numbers for 0, but b and x0 with such entries are not 0."""
    A = sparse.csr_matrix(1e-30 * grid(8)).astype(np.float32)
    G, b = matrix(A), (size * rhs(512)).astype(np.float32)
    x, info = getattr(si, solver)(G, tensor(b), M=METHODS[solver](G), tol=1e-4)
    assert info == 0 and error(A.astype(np.float64), array(x), b.astype(np.float64)) <= 1.001e-4


def test_nothing_is_left_at_exit():
    """With the overloads of Mixed.solve registered at run time, nanobind reported a thread pool left over."""
    run = subprocess.run([sys.executable, "-c", "import schurilu.parallel, schurilu.kernels"],
                         timeout=120, capture_output=True, text=True)
    assert run.returncode == 0 and "leaked" not in run.stderr, run.stderr


@both
@pytest.mark.parametrize("size", [1e-30, 1e-36, 1e-39])
def test_small_start(solver, size):
    """An x0 that solves the system counts as far as the GPU can give it back."""
    A = grid(8)
    G, x0 = matrix(A), (size * rhs(512)).astype(np.float32)
    b = (A @ x0.astype(np.float64)).astype(np.float32)
    steps: list = []
    x, info = getattr(si, solver)(G, tensor(b), x0=tensor(x0), M=METHODS[solver](G), tol=1e-4,
                                  maxiter=100, callback=steps.append)
    if size == 1e-30:
        assert info == 0 and not steps and (array(x) == x0).all()
    assert info != 0 or error(A, array(x), b.astype(np.float64)) <= 1.001e-4


@both
def test_small_solution(solver):
    """The GPU cannot hold a solution below 1.2e-38, and no solve says that it has found one."""
    A = grid(8)
    G, b = matrix(A), (1e-39 * rhs(512)).astype(np.float32)
    x, info = getattr(si, solver)(G, tensor(b), M=METHODS[solver](G), tol=1e-4, maxiter=100)
    assert info != 0 or error(A, array(x), b.astype(np.float64)) <= 1.001e-4


@both
def test_entries_that_the_gpu_loses(solver):
    """An entry of A below 2**-126 of the largest one is 0 on the GPU, so its residual is no proof."""
    A = sparse.csr_matrix(np.diag([2.**100, 2.**-60]).astype(np.float32))
    G, solve = matrix(A), getattr(si, solver)
    x, info = solve(G, tensor([0, 0]), x0=tensor([0, 2.**60]), tol=1e-4)
    assert info != 0 or not (A @ array(x)).any()
    x, info = solve(G, tensor([1, 0]), tol=1e-4)
    assert info == 0 and error(A.astype(np.float64), array(x), np.array([1., 0.])) <= 1.001e-4


@both
@pytest.mark.parametrize("size", [1e-41, 1e-38, 1e37])
def test_range_of_the_preconditioner(solver, size):
    """M applied to a vector near 1 is out of range, but the solution is not."""
    A = sparse.csr_matrix(size * grid(8)).astype(np.float32)
    G, wide = matrix(A), A.astype(np.float64)
    b = wide @ rhs(512)
    M = METHODS[solver](G)
    x, info = getattr(si, solver)(A.astype(np.float64), b, M=si.mixed(M), tol=1e-9)
    assert info == 0 and error(wide, x, b) <= 1.001e-9
    if size > 1:
        y, info = getattr(si, solver)(G, tensor(b), M=M, tol=1e-4)
        assert info == 0 and error(wide, array(y), b) <= 1.001e-4


@both
def test_solution_of_one_unknown_beyond_float32(solver):
    G = matrix(sparse.csr_matrix([[1.3e-29]]))
    with pytest.raises(ValueError, match="too large for float32"):
        getattr(si, solver)(G, tensor([3e15]), tol=1e-4)
