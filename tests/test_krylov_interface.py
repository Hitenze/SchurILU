"""Rules that all solvers and methods share for one and for several right-hand sides."""
import inspect
from functools import partial

import numpy as np
import pytest
import scipy.sparse as sp

import schurilu
from schurilu import fgmres, fgmrez, fsai0, ilut, pcg
from schurilu.krylov._common import use_block
from tests.conftest import fd3d, same

BACKENDS = ["python"] + (["cpp"] if schurilu.backend.compiled_available() else [])
SOLVERS = [partial(f, method=method) for f in (pcg, fgmres, fgmrez)
           for method in ("pseudo", "block", "auto")]
A = sp.csr_matrix(fd3d(9, 8)).astype(np.float64)
N = A.shape[0]


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture(params=SOLVERS, ids=lambda f: f"{f.func.__name__}-{f.keywords['method']}")
def solver(request):
    return request.param


def block(k, dtype=np.float64):
    rng = np.random.default_rng(3)
    B = rng.standard_normal((N, k))
    return (B + 1j * rng.standard_normal((N, k)) if np.dtype(dtype).kind == "c" else B).astype(dtype)


def test_signatures():
    common = ["A", "b", "x0", "M", "tol", "maxiter", "restart", "atol", "callback"]
    for f in (pcg, fgmres, fgmrez):
        parameters = inspect.signature(f).parameters
        names = [n for n in parameters if parameters[n].kind is not inspect.Parameter.KEYWORD_ONLY]
        assert names == [n for n in common if f is not pcg or n != "restart"]
    # The annotations differ, since fgmres also takes a matrix and tensors on an Apple GPU.
    real, complex_ = ([(p.name, p.kind, p.default) for p in inspect.signature(f).parameters.values()]
                      for f in (fgmres, fgmrez))
    assert real == complex_


def results(f, B, **options):
    norms = []
    X, info = f(A, B, callback=norms.append, **options)
    return X, info, np.array(norms)


@pytest.mark.parametrize("f", [pcg, fgmres, fgmrez])
def test_methods(f, backend):
    def equal(first, second):
        # The compiled pcg does not use BLAS.
        return all(same(a, b, backend == "python" or f is not pcg) for a, b in zip(first, second))

    options = dict(M=fsai0(A), tol=1e-8, backend=backend)
    for k in (1, 2, 3, 9):
        B = block(k)
        pseudo = results(f, B, method="pseudo", **options)
        shared = results(f, B, method="block", **options)
        assert equal(results(f, B, **options), shared)
        assert equal(pseudo, shared) == (k == 1)
        # At most 8 columns are one group. Nine are two groups, one after the other.
        assert len(shared[2]) <= len(pseudo[2]) * (2 if k > 8 else 1)
    small = results(f, B, block_size=3, **options)
    assert not equal(small, shared)
    assert equal(small, results(f, B, block_size=3, method="block", **options))
    b = block(1)[:, 0]
    assert equal(results(f, b, block_size=3, method="block", **options), results(f, b, **options))


@pytest.mark.parametrize("k", [1, 4])
def test_method_options(backend, k):
    B = block(k)
    for f in (pcg, fgmres, fgmrez):
        with pytest.raises(ValueError, match='method must be "auto", "pseudo" or "block"'):
            f(A, B, method="blocked", backend=backend)
        with pytest.raises(ValueError, match='block_size is not an option of method="pseudo"'):
            f(A, B, method="pseudo", block_size=8, backend=backend)
        with pytest.raises(ValueError, match="block_size"):
            f(A, B, block_size=0, backend=backend)
    for f in (fgmres, fgmrez):
        with pytest.raises(ValueError, match='deflation is not an option of method="pseudo"'):
            f(A, B, method="pseudo", deflation="step", backend=backend)
        with pytest.raises(ValueError, match="deflation must be one of"):
            f(A, B, deflation="full", backend=backend)


def test_extended_precision():
    B = block(3).astype(np.longdouble)
    assert not use_block(B, None, B.dtype, "auto", None)
    for f in (pcg, fgmres):
        with pytest.raises(TypeError, match="does not support dtype"):
            f(A, B, method="block", backend="python")


def test_block_pcg_with_a_nonsymmetric_preconditioner(backend):
    """Here pcg can stagnate. Sharing the space and orthogonalizing helps, without a guarantee."""
    B = block(4)
    X, info = pcg(A, B, M=ilut(A, 1e-1, 3), tol=1e-10, backend=backend)
    assert not info.any()
    assert (np.linalg.norm(B - A @ X, axis=0) <= 1.01e-10 * np.linalg.norm(B, axis=0)).all()


def test_one_column_returns_a_vector(solver, backend):
    b, M = block(1), fsai0(A)
    results = []
    for rhs, x0 in [(b, b / 9), (b[:, 0], b / 9), (b, b[:, 0] / 9), (b[:, 0], b[:, 0] / 9)]:
        norms = []
        x, info = solver(A, rhs, x0, M, 1e-8, callback=norms.append, backend=backend)
        assert x.shape == (N,) and type(info) is int and info == 0
        assert norms and all(np.ndim(v) == 0 for v in norms)
        results.append(x)
    assert all(same(x, results[0], backend == "python") for x in results)


def test_one_column_takes_a_sequence_of_one_tolerance(solver, backend):
    for b in (block(1), block(1)[:, 0]):
        x, info = solver(A, b, tol=1e-9, atol=1e-3, backend=backend)
        for tol, atol in (([1e-9], (1e-3,)), (np.array([1e-9]), np.array([1e-3]))):
            y, again = solver(A, b, tol=tol, atol=atol, backend=backend)
            assert same(x, y) and info == again
        with pytest.raises(ValueError, match="tol must be finite and nonnegative"):
            solver(A, b, tol=[-1.], backend=backend)
        with pytest.raises(TypeError):
            solver(A, b, tol=[1e-9, 1e-9], backend=backend)


@pytest.mark.parametrize("k", [2, 5, 11])
def test_several_columns(solver, backend, k):
    B = block(k)
    B[:, 1] = 0
    norms = []
    X, info = solver(A, B, None, fsai0(A), 1e-8, callback=norms.append, backend=backend)
    assert X.shape == (N, k) and info.dtype == np.int64 and info.tolist() == [0] * k
    assert (np.linalg.norm(B - A @ X, axis=0) <= 1.001e-8 * np.linalg.norm(B, axis=0)).all()
    assert not X[:, 1].any()
    norms = np.array(norms)
    assert norms.shape[1] == k and norms.dtype == np.float64 and len(np.unique(norms[:, 0])) > 1
    X, info = solver(A, B, backend=backend, tol=0, atol=np.full(k, 1e-7), x0=X)
    assert not info.any()


def test_waiting_columns_report_their_initial_norm(solver, backend):
    B = block(11)
    x0 = B[:, ::-1] / 9
    norms = []
    solver(A, B, x0, callback=norms.append, maxiter=1, backend=backend)
    start = np.linalg.norm(B - A @ x0, axis=0)
    if solver.keywords["method"] != "pseudo":
        np.testing.assert_allclose(norms[0][6:], start[6:], rtol=1e-12)
    else:
        assert len(norms) == 1


@pytest.mark.parametrize("shape", [(N, 0), (0, 0), (0, 3), (0,)])
def test_empty(solver, backend, shape):
    if shape[0] == 0:
        try:
            pcg(sp.csr_matrix((0, 0)), np.zeros(0), backend="python")
        except Exception:
            pytest.skip("this SciPy has no norm of an empty vector")
    X, info = solver(A if shape[0] else sp.csr_matrix((0, 0)), np.zeros(shape), backend=backend)
    assert X.shape == shape
    assert np.shape(info) == shape[1:] and not np.any(info)


def test_iteration_limit(solver, backend):
    B = block(3)
    assert solver(A, B, maxiter=0, backend=backend)[1].tolist() == [1, 1, 1]
    assert solver(A, B, maxiter=3, tol=1e-12, backend=backend)[1].tolist() == [3, 3, 3]
    assert solver(A, B[:, 0], maxiter=3, tol=1e-12, backend=backend)[1] == 3


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_result_type(solver, backend, dtype):
    B = block(4, dtype)
    M = fsai0(A.astype(np.float32))
    types = {solver(A.astype(dtype), B[:, j], M=M, tol=1e-3, backend=backend)[0].dtype
             for j in (0, slice(None))}
    widens = solver.func is fgmrez or (solver.func is fgmres and dtype == np.complex64)
    assert types == {np.dtype(np.complex128 if widens else dtype)}
    start = np.zeros(B.shape, dtype=np.complex128)
    assert solver(A, B, start, backend=backend)[0].dtype == np.complex128


@pytest.mark.parametrize("options, error, message", [
    (dict(tol=-1), ValueError, "tol must be finite and nonnegative"),
    (dict(tol=[1e-6, 1e-6, np.nan]), ValueError, "tol must be finite and nonnegative"),
    (dict(tol=[1e-6, 1e-6]), ValueError, "tol must be a number or a sequence of 3 numbers"),
    (dict(tol="small"), ValueError, "tol must be a number or a sequence of 3 numbers"),
    (dict(atol=np.inf), ValueError, "atol must be finite and nonnegative"),
    (dict(atol=[[1.]]), ValueError, "atol must be a number or a sequence of 3 numbers"),
    (dict(maxiter=-1), ValueError, "maxiter"),
    (dict(x0=np.zeros(N)), ValueError, r"x0 must have shape \(72, 3\), got \(72,\)"),
    (dict(x0=np.full((N, 3), np.nan)), ValueError, "x0 contains NaN or Inf"),
    (dict(x0=np.zeros((N, 3), dtype=object)), TypeError, "x0 must be numeric"),
    (dict(b=np.full((N, 3), np.inf)), ValueError, "b contains NaN or Inf"),
    (dict(b=np.zeros((N, 3), dtype=object)), TypeError, "b must be numeric"),
    (dict(b=np.zeros((N, 3, 1))), ValueError, "b must be a vector"),
    (dict(M=lambda v: v * np.nan), ValueError, "preconditioner returned NaN or Inf"),
    (dict(M=lambda v: v[1:]), ValueError, "preconditioner output must be a vector"),
])
def test_messages(solver, backend, options, error, message):
    options = {"b": block(3), **options}
    with pytest.raises(error, match=message):
        solver(A, backend=backend, **options)


def test_wrong_operator_shape(solver, backend):
    for options in [dict(A=A[1:, 1:], M=None), dict(A=A, M=A[1:, 1:])]:
        with pytest.raises(ValueError):
            solver(b=block(3), backend=backend, **options)


def test_exceptions_from_the_callback(solver, backend):
    def stop(_):
        raise KeyError("stop")

    for B in (block(1), block(4)):
        with pytest.raises(KeyError):
            solver(A, B, callback=stop, backend=backend)
