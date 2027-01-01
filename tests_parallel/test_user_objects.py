"""Operators and preconditioners with methods that the user replaced, in every serial function.

FACTORS lists the preconditioners and CALLS the functions. A function that looks past a replaced
method gives the result of the original one.
"""

import functools
import itertools
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import torch

import schurilu as si
from schurilu import gpu
from schurilu import parallel as sip
from schurilu.utils import fd3d

N = 36
RNG = np.random.default_rng(3)
b, B = RNG.random(N), RNG.random((N, 3))


def matrix(A=None):
    return sp.csr_matrix(fd3d(4, 3, 3) if A is None else A)


def eigenvalues(T: Any):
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
    "arnoldi": lambda A, M, b: np.sort(abs(np.linalg.eigvals(
        si.arnoldi(A if M is None else M.solve, N, 6, v0=b)[1]))),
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
    @functools.wraps(getattr(op, name, method), updated=())    # with the module of the original
    def call(x):
        return method(x)

    setattr(op, name, call)
    return op


def derived(op, name, method):
    op.__class__ = type("Derived", (type(op),), {name: method and (lambda self, x: method(x))})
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


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                                reason="needs an NVIDIA GPU"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("behaviour", ["reuse", "column"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("method", [gpu.dense_lu, sip.fsai0])
def test_solve_of_the_user_inside_mixed(method, kind, behaviour, device):
    """For factors that hold tensors."""
    F = method(gpu.GpuMatrix(matrix().astype(np.float32), device=device))
    scale = Scale(behaviour)
    M = si.mixed(KINDS[kind](F, "solve", scale))
    for v in (b, B, B + 1j * B[:, ::-1]):
        np.testing.assert_allclose(M.solve(v), v / 5, rtol=1e-6)
        x = M.solve(torch.from_numpy(v).to(device))
        np.testing.assert_allclose(x.cpu().numpy(), v / 5, rtol=1e-6)
    assert scale.calls


def called(A, method):
    """Another A(x). Python finds it on the class only, and A @ x stays the same."""
    return derived(A, "__call__", method)


def multiplied(A, method):
    return derived(A, "__matmul__", method)


PRODUCTS = {
    "__call__": called, "__matmul__": multiplied,
    "matvec": lambda A, method: derived(A, "matvec", method),
    "A.matvec": lambda A, method: replaced(A, "matvec", method),
    "A.__call__": lambda A, method: replaced(A, "__call__", lambda x: 1 / 0),
    "A.__matmul__": lambda A, method: replaced(A, "__matmul__", lambda x: 1 / 0),
    "no @": lambda A, method: derived(called(A, method), "__matmul__", None),
}
EIGEN = {
    "spectrum_bounds": lambda A, M, b: np.array(si.eigen.spectrum_bounds(A)),
    "spectrum_bounds, hermitian": lambda A, M, b: np.array(si.eigen.spectrum_bounds(A, hermitian=True)),
    "extreme": lambda A, M, b: si.eigen.extreme(A, 2).eigenvalues,
    "to_linear_operator": lambda A, M, b: (A.to_linear_operator() if isinstance(A, sip.SpMV) else A) @ b,
}


@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("behaviour", ["reuse", "column"])
@pytest.mark.parametrize("name,product", [
    *((name, product) for name in CALLS for product in PRODUCTS),
    *((name, product) for name in EIGEN for product in ("__matmul__", "matvec", "A.matvec"))])
def test_product_of_the_user(name, product, behaviour, backend):
    A = matrix()
    call = {**CALLS, **EIGEN}[name]
    method = Scale(behaviour)
    op = PRODUCTS[product](sip.SpMV(A), lambda x: method(5 * (3 * A @ x)))
    used = "A.__" not in product
    with si.use_backend(backend):
        got = call(op, None, b)
    assert bool(method.calls) == used
    np.testing.assert_allclose(got, call(3 * A if used else A, None, b), rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("behaviour", ["reuse", "column"])
@pytest.mark.parametrize("name", ["matvec", "A.matvec", "__call__", "__matmul__", "solve", "M.solve", "M()"])
def test_to_linear_operator_with_a_method_of_the_user(name, behaviour):
    method = Scale(behaviour)
    op: Any
    if name == "M()":
        op = derived(sip.ilu0(matrix()), "__call__", method)
    elif name.endswith("solve"):
        op = (derived if name == "solve" else replaced)(sip.ilu0(matrix()), "solve", method)
    else:
        op = PRODUCTS[name](sip.SpMV(matrix()), method)
    op = op.to_linear_operator()
    for v in (B, b, b[:, None]):
        np.testing.assert_allclose(op @ v, v / 5, rtol=1e-14)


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


def library_matmat(A):
    """The user's matvec, with the block product of another object of this package."""
    from schurilu.gpu import GpuMatrix

    def matvec(x):
        assert x.ndim == 1
        return G @ x

    G = GpuMatrix(A, device="cpu")
    return SimpleNamespace(tensors=True, device="cpu", shape=A.shape, matvec=matvec,
                           matmat=G.matmat, accepts_blocks=True)


def old_matmat(A):
    """A derived class with another matvec. The matmat of its base does not go with it."""
    class Base:
        tensors, device, shape = True, "cpu", A.shape

        def matvec(self, x):
            return dense.to(x.dtype) @ x

        def matmat(self, X):
            return dense.to(X.dtype) @ X

    class Derived(Base):
        def matvec(self, x):
            assert x.ndim == 1
            return 3 * super().matvec(x)

    dense = torch.from_numpy(A.toarray()) / 3
    return Derived()


def replaced_matvec(A):
    from schurilu.gpu import GpuMatrix

    G = GpuMatrix(A / 3, device="cpu")
    product = G.matvec
    return replaced(G, "matvec", lambda x: 3 * product(x))


@pytest.mark.parametrize("name", TENSORS)
@pytest.mark.parametrize("product", [library_matmat, old_matmat, replaced_matvec])
def test_block_product_goes_with_the_matvec(product, name):
    A = matrix()
    A = A + sp.diags(np.arange(N) / 9.)    # a product along the wrong axis differs
    got = CALLS[name](product(A), None, torch.from_numpy(b))
    np.testing.assert_allclose(got, CALLS[name](A, None, b), rtol=1e-7, atol=1e-12)


class Passed(sip.SpMV):
    def __call__(self, x):
        return super().__call__(x)


@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("method", ["pseudo", "block"])
@pytest.mark.parametrize("columns", [None, 2])
@pytest.mark.parametrize("product", ["SciPy", "PyTorch", "check", "overwrite"])
def test_derived_product_for_single_precision_only(product, columns, method, backend):
    """SciPy raises TypeError for float64, PyTorch RuntimeError and this check ValueError,
    one of them after it has written into its input."""
    S = matrix().astype(np.float32)
    lu = sp.linalg.splu(S.tocsc())
    inverse = np.linalg.inv(S.toarray())

    def check(x):
        if x.dtype != np.float32:
            if product == "overwrite":
                x[:] = 0
            raise ValueError("float32 only")
        return inverse @ x

    call = {"SciPy": lu.solve, "check": check, "overwrite": check,
            "PyTorch": lambda x: (torch.from_numpy(inverse) @ torch.from_numpy(x)).numpy()}[product]

    class Inverse(sip.SpMV):
        def __call__(self, x):
            return call(x)

    rhs = np.ones(N if columns is None else (N, columns), np.float32)
    for solve, A in itertools.product((si.pcg, si.fgmres), (Inverse(S), replaced(sip.SpMV(S), "matvec", call))):
        x, info = solve(A, rhs, tol=1e-4, method=method, backend=backend)
        assert not np.any(info)
        np.testing.assert_allclose(x, matrix() @ rhs, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_error_of_a_derived_product(backend):
    class Broken(sip.SpMV):
        def __call__(self, x):
            raise ZeroDivisionError("on purpose")

    for solve in (si.pcg, si.fgmres):
        for dtype in (np.float32, np.float64):
            with pytest.raises(ZeroDivisionError, match="on purpose"):
                solve(Broken(matrix().astype(dtype)), np.ones(N, dtype), backend=backend)


@pytest.mark.parametrize("name", TENSORS)
def test_matmul_of_a_derived_class_on_tensors(name):
    class Product(sip.SpMV):
        tensors, device = True, torch.device("cpu")

        def __matmul__(self, x):
            assert x.ndim == 1
            return d.to(x.dtype) * x

    d = torch.arange(1., N + 1, dtype=torch.float64)
    A = sp.diags(d.numpy()).tocsr()
    got = CALLS[name](Product(A), None, torch.from_numpy(b))
    np.testing.assert_allclose(got, CALLS[name](A, None, b), rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("columns", [1, 2])
def test_residual_of_a_derived_product_is_in_double_precision(columns, backend):
    """Large entries cancel in A @ x, which has no correct digit in single precision."""
    A = np.array([[1048577, -1048576], [-1048576, 1048577]], np.float32)
    b, x0 = (np.full((2, columns), value, np.float32) for value in (1.375, 1.33))
    for solve in (si.pcg, si.fgmres):
        for method in ("pseudo", "block"):
            x, info = solve(Passed(A), b, x0, tol=1e-5, maxiter=4, method=method, backend=backend)
            r = b - A.astype(float) @ x
            assert not np.any(info) and np.linalg.norm(r) <= 1.01e-5 * np.linalg.norm(b.astype(float))


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_schur_solver_given_as_a_method(backend):
    F: Any = si.ilu0(np.eye(2), nB=1, backend=backend)
    G: Any = si.ilu0(np.eye(1), backend=backend)
    T = F.with_schur_solver(G.solve)
    G.solve = lambda x: 2 * x
    np.testing.assert_array_equal(T.solve(np.ones(2)), [1, 1])
    np.testing.assert_array_equal(F.with_schur_solver(G.solve).solve(np.ones(2)), [1, 2])

    class Solver:
        solve = np.eye(1)    # not a method

        def apply(self, x):
            return self.solve @ x

    np.testing.assert_array_equal(F.with_schur_solver(Solver().apply).solve(np.ones(2)), [1, 1])


def test_wrapper_that_passes_on_attributes():
    class Twice:
        def __init__(self, method):
            self.method = method

        def __getattr__(self, name):
            return getattr(self.method, name)

        def __call__(self, x):
            return 2 * self.method(x)

    M: Any = si.fsai0(np.eye(1))
    M.solve = Twice(M.solve)
    np.testing.assert_allclose(si.planczos(np.eye(1), np.ones(1), M=M), [2])
    with pytest.raises(TypeError, match="was replaced"):
        sip.prepare(M)


@pytest.mark.parametrize("readonly", [False, True])
def test_solve_that_was_put_back(readonly):
    F: Any = si.ilu0(2 * np.eye(3))
    solve, F.solve = F.solve, None
    F.solve = solve
    np.testing.assert_array_equal(sip.prepare(F, readonly=readonly).solve(np.ones(3)), np.full(3, .5))


@pytest.mark.parametrize("accepts", [False, True])
def test_linear_operator_passes_blocks_on(accepts):
    class Product(sip.SpMV):
        accepts_blocks = accepts

        def __call__(self, x):
            widths.append(x.shape[1:])
            out = memory.setdefault(x.shape, np.empty(x.shape))
            out[:] = super().__call__(x)
            return out

    widths: Any = []
    memory: Any = {}
    L = Product(matrix()).to_linear_operator()
    np.testing.assert_allclose(L.matmat(B), matrix() @ B)
    assert widths == ([(3,)] if accepts else [()] * 3)
    first, second = L.matmat(B), L.matmat(2 * B)
    np.testing.assert_allclose(second, 2 * first)


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_arnoldi_of_a_matrix_with_a_solve(backend):
    A = replaced(2 * sp.eye(1, format="csr"), "solve", lambda x: x / 2)
    np.testing.assert_allclose(si.arnoldi(A, 1, 1, backend=backend)[1], [[2.]])


def test_class_that_cannot_be_hashed():
    class Meta(type):
        def __eq__(cls, other):
            return cls is other

    class Product(sip.SpMV, metaclass=Meta):
        pass

    assert si.pcg(Product(2 * np.eye(3)), np.ones(3))[0].tolist() == [.5, .5, .5]


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_solve_of_a_sparse_matrix(backend):
    """A matrix with a solve is a solver, and not the product with its entries."""
    def method(S):
        return replaced(sp.csr_matrix(S), "solve", lambda x: 3 * x)

    M = si.GeMSLR(np.eye(2), p=[0, 1], lev_ptr=[0, 1, 2], rank_k=0, block_method=method,
                  last_method=method, backend=backend)
    np.testing.assert_array_equal(M.solve(np.array([1., 2.])), [3., 6.])


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_block_solver_that_reuses_its_output(backend):
    A = sp.csr_matrix(fd3d(4, 3, 3))
    M = si.GeMSLR(A, nlev=2, rank_k=4, backend=backend)
    want = M.solve(b)
    for level in M.levels:
        part = level.get("ilu_B") or level["ilu_C"]
        part.solve = lambda x, solve=part.solve, out=np.empty(part.n): np.add(solve(x), 0, out=out)
    np.testing.assert_allclose(M.solve(b), want, rtol=1e-12)


@pytest.mark.parametrize("plan", [sip.Prepared, sip.prepare])
def test_copied_plan_moves_with_its_own_factor(plan):
    """With readonly=False later changes to the factor do not reach the plan, nor its copies."""
    from schurilu.gpu import _prepare

    F = si.ilu0(matrix(), nB=20)
    G: Any = _prepare.prepare(si.ilu0(matrix(), nB=20), "cpu")
    P = plan(F, readonly=False)
    F.D[:] *= 4
    M: Any = _prepare.prepare(P, "cpu")
    v = torch.from_numpy(b)
    np.testing.assert_allclose(M.solve(v), P.solve(b), rtol=1e-12)
    np.testing.assert_allclose(M.solve(v), G.solve(v), rtol=1e-12)
    assert M.nB == 20 and M.S is not None
    np.testing.assert_allclose(M.back_substitute(*M.eliminate(v)), G.back_substitute(*G.eliminate(v)), rtol=1e-12)


def test_derived_class_names_an_argument_like_the_matrix():
    class Named(sip.SpMV):
        def __init__(self, name, A):
            self.name = name
            super().__init__(A)

    A = matrix()
    np.testing.assert_allclose(Named("example", A=A) @ b, A @ b)
    np.testing.assert_allclose(sip.SpMV(A=A) @ b, A @ b)


def test_preconditioners_of_this_package_get_blocks():
    from schurilu import kernels
    from schurilu._operators import takes_blocks

    K = kernels.matrix(np.linspace(0, 1, 64)[:, None], noise=1.)
    for M in (kernels.nystrom(K, rank=8), kernels.hss(K).factorize(), kernels.fsai(K),
              si.mixed(si.ilu0(matrix()))):
        assert takes_blocks(M), type(M)
        assert not takes_blocks(replaced(M, "solve", lambda x: x)), type(M)
