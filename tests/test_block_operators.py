"""User operators that take (n, w) arrays."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, aslinearoperator, splu

import schurilu as si
from schurilu._operators import takes_blocks
from tests.conftest import assert_same, fd3d

BACKENDS = ["python"] + (["cpp"] if si.backend.compiled_available() else [])
A = sp.csr_matrix(fd3d(12, 11)).astype(float)
N = A.shape[0]
M = si.ilu0(A)


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture(params=["pcg", "fgmres"])
def solver(request):
    return getattr(si, request.param)


def rhs(k, dtype=np.float64):
    rng = np.random.default_rng(2)
    B = rng.standard_normal((N, k))
    return (B + 1j * rng.standard_normal((N, k)) if np.dtype(dtype).kind == "c" else B).astype(dtype)


class Recorder:
    """A function or an object with solve that notes the arrays it receives."""

    def __init__(self, function, blocks=True):
        self.function, self.inputs, self.accepts_blocks = function, [], blocks

    def __call__(self, X):
        assert X.flags.c_contiguous and X.flags.writeable
        self.inputs.append((X.shape, X.dtype))
        Y = self.function(X)
        if X.ndim == 2:
            X[...] = np.nan  # the solver must not need its input any more
        return Y

    @property
    def widths(self):
        return [shape[1] for shape, _ in self.inputs if len(shape) == 2]


class Factor(Recorder):
    def solve(self, X):
        return self(X)


def test_detection():
    class Own(LinearOperator):
        def _matvec(self, x):
            return A @ x

    class OwnBlock(Own):
        def _matmat(self, X):
            return A @ X

    def f(x):
        return A @ x

    assert not takes_blocks(f) and not takes_blocks(M.solve) and not takes_blocks(M)
    f.accepts_blocks = True
    assert takes_blocks(f)
    assert not takes_blocks(LinearOperator(A.shape, A.dot, dtype=float))
    assert takes_blocks(LinearOperator(A.shape, A.dot, matmat=A.dot, dtype=float))
    assert not takes_blocks(Own(float, A.shape)) and takes_blocks(OwnBlock(float, A.shape))
    assert takes_blocks(aslinearoperator(A))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("method", ["block", "pseudo"])
def test_functions_and_objects(solver, backend, method, dtype):
    B = rhs(5, dtype)
    tol = 1e-4 if np.finfo(dtype).eps > 1e-10 else 1e-9
    apply, factor = Recorder(lambda X: A @ X), Factor(lambda X: M.solve(X))
    X, info = solver(apply, B, M=factor, tol=tol, method=method, backend=backend)
    assert not info.any()
    assert (np.linalg.norm(B - A @ X, axis=0) <= 1.01 * tol * np.linalg.norm(B, axis=0)).all()
    shared = method == "block" or backend == "cpp"
    for recorder in (apply, factor):
        assert (max(recorder.widths, default=0) == 5) == shared
        assert not shared or all(w > 1 for w in recorder.widths)
        assert np.dtype(dtype) in {t for _, t in recorder.inputs}
    # The same solve one vector at a time.
    single, factor = Recorder(lambda X: A @ X, False), Factor(lambda X: M.solve(X), False)
    Y, info = solver(single, B, M=factor, tol=tol, method=method, backend=backend)
    assert not info.any() and not single.widths and not factor.widths
    if backend == "cpp":
        assert_same(X, Y, blas=solver is not si.pcg)
        assert len(apply.inputs) < len(single.inputs)
    np.testing.assert_allclose(X, Y, atol=100 * tol)


@pytest.mark.parametrize("method", ["block", "pseudo"])
def test_linear_operators(solver, backend, method):
    B = rhs(4)
    blocks = []

    def matmat(X):
        blocks.append(X.shape)
        return A @ X

    operator = LinearOperator(A.shape, A.dot, matmat=matmat, dtype=float)
    X, info = solver(operator, B, tol=1e-9, method=method, backend=backend)
    assert not info.any() and (len(blocks) > 0) == (method == "block" or backend == "cpp")
    np.testing.assert_allclose(A @ X, B, atol=1e-7)
    plain = LinearOperator(A.shape, A.dot, dtype=float)
    X, info = solver(plain, B, M=plain, tol=1e-9, method=method, maxiter=2, backend=backend)
    assert (info == 2).all()


def test_one_column_comes_as_a_vector(solver, backend):
    apply = Recorder(lambda X: A @ X)
    for b in (rhs(1), rhs(1)[:, 0]):
        x, info = solver(apply, b, M=M, backend=backend)
        assert info == 0 and x.shape == (N,)
    assert {shape for shape, _ in apply.inputs} == {(N,)}


def test_blocks_shrink(solver):
    if "cpp" not in BACKENDS:
        pytest.skip("shares products only in C++")
    B = rhs(6)
    apply = Recorder(lambda X: A @ X)
    X, info = solver(apply, B, tol=np.logspace(-1, -9, 6), method="pseudo", backend="cpp")
    assert not info.any()
    assert apply.widths == sorted(apply.widths, reverse=True) and len(set(apply.widths)) > 2


@pytest.mark.parametrize("method", ["block", "pseudo"])
def test_reused_output_array(solver, backend, method):
    out = np.empty((N, 8))

    def apply(X):
        if X.ndim == 1:
            return A @ X
        Y = out[:, :X.shape[1]]
        Y[:] = A @ X
        return Y

    apply.accepts_blocks = True
    B = rhs(7)
    X, info = solver(apply, B, M=apply, tol=1e-9, maxiter=300, method=method, backend=backend)
    Y, _ = solver(A, B, M=A, tol=1e-9, maxiter=300, method=method, backend=backend)
    np.testing.assert_allclose(X, Y, atol=1e-5 * np.abs(Y).max())


@pytest.mark.parametrize("where", ["A", "M"])
def test_errors(solver, backend, where):
    def run(function):
        operator = Recorder(lambda X: X if X.ndim == 1 else function(X))
        operators = {"A": A, "M": None, where: operator}
        solver(b=rhs(3), backend=backend, **operators)

    what = "operator" if where == "A" else "preconditioner"
    for function, error, message in [
        (lambda X: X[:, :2], ValueError, rf"{what} output must have shape \(132, 3\), got \(132, 2\)"),
        (lambda X: X.T, ValueError, "must have shape"), (lambda X: X[:, 0], ValueError, "must have shape"),
        (lambda X: X * np.nan, ValueError, f"{what} returned NaN or Inf"),
        (lambda X: X * 1j, TypeError, "complex"), (lambda X: X.astype(str), TypeError, "numeric"),
    ]:
        with pytest.raises(error, match=message):
            run(function)

    def fail(X):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        run(fail)


@pytest.mark.parametrize("method", ["block", "pseudo"])
def test_solve_of_a_preconditioner_comes_before_matmat(solver, backend, method):
    class Factorization(LinearOperator):
        """op @ X is A X and op.solve(X) is A^-1 X."""
        shapes = []

        def _matvec(self, x):
            return A @ x

        def _matmat(self, X):
            return A @ X

        def solve(self, b):
            self.shapes.append(b.shape)
            return exact.solve(b)

    exact = splu(A.tocsc())
    B = rhs(4)
    for blocks in (False, True):
        op = Factorization(float, A.shape)
        op.accepts_blocks = blocks
        op.shapes.clear()
        assert takes_blocks(op) == blocks and takes_blocks(op, inverse=False)
        steps = []
        X, info = solver(A, B, M=op, method=method, callback=steps.append, backend=backend)
        assert not info.any() and len(steps) == 1
        assert any(len(shape) == 2 for shape in op.shapes) == (
            blocks and (method == "block" or backend == "cpp"))
