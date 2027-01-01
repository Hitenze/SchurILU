"""Preconditioners in single precision for solvers in double precision."""
import warnings

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

import schurilu as si
from schurilu.utils import fd3d

EPS = np.finfo(np.float32).eps


def matrix(dtype=np.float32, n=120):
    rng = np.random.default_rng(0)
    A = sparse.random(n, n, .04, random_state=rng) + sparse.diags(rng.uniform(3, 5, n))
    if np.dtype(dtype).kind == "c":
        A = A + 1j * sparse.random(n, n, .02, random_state=rng)
    return sparse.csr_matrix(A, dtype=dtype)


def rhs(shape, seed=1):
    return np.random.default_rng(seed).standard_normal(shape)


def close(x, y, tol=100 * EPS):
    """Compare each column on its own scale."""
    assert x.shape == y.shape
    size = np.abs(y).max(axis=0, initial=0)
    assert (np.abs(x - y) <= tol * size).all()


def two_level(A):
    F = si.ilut(A, nB=80)
    return F.with_schur_solver(si.ilut(F.S))


FACTORS = {
    "ilu0": si.ilu0, "iluk": si.iluk, "ilut": si.ilut, "iluc": si.iluc, "ilutp": si.ilutp,
    "superlu": si.superlu, "arms": lambda A: si.arms(A, 2, bsize=10), "two level": two_level,
    "gemslr": lambda A: si.GeMSLR(A, nlev=2, k=2, rank_k=0),
    "fsai0": lambda A: si.fsai0(sparse.csr_matrix(A @ A.T)),
    "sparse": lambda A: A, "dense": lambda A: np.linalg.inv(A.toarray()),
    "operator": lambda A: LinearOperator(A.shape, matvec=lambda x: A @ x, dtype=A.dtype),
}


@pytest.mark.parametrize("name", FACTORS)
def test_solve(name):
    M = FACTORS[name](matrix())
    P = si.mixed(M)
    assert P.dtype == np.float32 and P.shape == (120, 120) and P.n == 120
    assert P.accepts_blocks and P.device is None and P.tensors is False
    apply = M.solve if hasattr(M, "solve") else M.__matmul__
    for shape in (120, (120, 1), (120, 3)):
        b = rhs(shape)
        b.flags.writeable = False
        x = P.solve(b)
        assert x.dtype == np.float64
        close(x, np.reshape(apply(b.astype(np.float32)), b.shape))
        np.testing.assert_array_equal(P(b), x)
    assert P.solve(np.zeros((120, 0))).shape == (120, 0)


def test_works_in_the_lower_precision():
    seen = []

    class Diagonal:
        dtype = np.dtype(np.float32)
        n = 3

        def solve(self, b):
            seen.append(b.copy())
            b *= 2    # an operator may overwrite its input
            return b

    b = np.array([[3., -1e-200], [-10., 0], [0, 3e-200]])
    before = b.copy()
    x = si.mixed(Diagonal()).solve(b)
    np.testing.assert_array_equal(b, before)
    close(x, 2 * b)
    assert len(seen) == 2    # a column at a time without accepts_blocks
    for column in seen:
        assert column.dtype == np.float32 and .5 <= np.abs(column).max() < 1


@pytest.mark.parametrize("shape", [120, (120, 3)])
def test_size_of_b_does_not_matter(shape):
    P = si.mixed(si.ilut(matrix()))
    b = rhs(shape)
    b /= np.abs(b).max(axis=0)    # the largest entry is 1
    x = P.solve(b)
    for e in (-1022, -700, -100, 1, 100, 700, 1020):
        np.testing.assert_array_equal(P.solve(np.ldexp(b, e)), np.ldexp(x, e))
    for scale in (1e200, 1e-200):
        close(P.solve(b * scale) / scale, x)
    with np.errstate(under="ignore"):
        np.testing.assert_array_equal(P.solve(np.ldexp(np.sign(b), -1074)),
                                      np.ldexp(P.solve(np.sign(b)), -1074))


def test_columns_of_different_sizes():
    M = si.ilu0(matrix())
    scale = np.array([1e250, 0, 1, 1e-250, -1e-40])
    b = rhs((120, 5))
    x = si.mixed(M).solve(b * scale)
    np.testing.assert_array_equal(x[:, 1], 0)
    close(x[:, scale != 0] / scale[scale != 0], M.solve(b)[:, scale != 0])


@pytest.mark.parametrize("shape", [120, (120, 2), (120, 0)])
def test_complex_vectors(shape):
    M = si.ilu0(matrix())
    P = si.mixed(M)
    b = rhs(shape) + 1e-100j * rhs(shape, 2)
    x = P.solve(b)
    assert x.dtype == np.complex128
    close(x.real, M.solve(b.real))
    close(x.imag, M.solve(b.imag))
    F = si.ilu0(matrix(np.complex64))
    P = si.mixed(F)
    assert P.dtype == np.complex64
    for v in (b, b.real):
        x = P.solve(v)
        assert x.dtype == np.complex128
        close(x, F.solve(v))


@pytest.mark.parametrize("dtype", [np.bool_, np.int8, np.int64, np.float16, np.float32, ">f8",
                                   np.longdouble, np.complex64])
def test_dtypes(dtype):
    M = si.ilu0(matrix())
    b = (10 * rhs(120)).astype(dtype)
    x = si.mixed(M).solve(b)
    kind = np.dtype(dtype).kind
    assert x.dtype == (np.dtype(dtype).newbyteorder("=") if kind in "fc"
                       else np.result_type(np.float32, dtype))
    single = b.astype(np.complex64 if kind == "c" else np.float32)
    close(x, M.solve(single), 1e-2 if dtype == np.float16 else 1e-5)


BACKENDS = ["python"] + (["cpp"] if si.backend.compiled_available() else [])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("where", ["object", "derived class", "class"])
def test_replaced_solve(where, backend, monkeypatch):
    """A solve that the user has replaced gets one column at a time, as it does without mixed."""
    A = fd3d(6, 6, 6)
    F = si.fsai0(A.astype(np.float32), backend=backend)
    plain, single = si.fsai0(A, backend=backend), type(F).solve

    def twice(self, b):
        assert b.shape == (216,)
        return 2 * single(self, b)

    if where == "object":
        setattr(F, "solve", twice.__get__(F))
    elif where == "derived class":
        F.__class__ = type("Derived", (type(F),), {"solve": twice})
    else:
        monkeypatch.setattr(type(F), "solve", twice)
    M, B = si.mixed(F), rhs((216, 3))
    expected = 2 * np.column_stack([single(plain, b) for b in B.T])
    close(M.solve(B), expected)
    close(M.solve(B[:, 0]), expected[:, 0])
    close(M.solve(B[:, 0] + 1j * B[:, 1]), expected[:, 0] + 1j * expected[:, 1])
    for method in ("pseudo", "block"):
        X, info = si.pcg(A, B, M=M, tol=1e-10, method=method, backend=backend)
        assert not info.any()
        assert (np.linalg.norm(A @ X - B, axis=0) <= 1.01e-10 * np.linalg.norm(B, axis=0)).all()
    setattr(F, "accepts_blocks", True)
    with pytest.raises(AssertionError):
        M.solve(B)


def test_double_factors():
    """mixed changes nothing for factors in the precision of b."""
    M = si.ilut(matrix(np.float64))
    b = rhs((120, 2))
    close(si.mixed(M).solve(b), M.solve(b), 1e-14)


def test_other_layouts():
    P = si.mixed(si.ilu0(matrix()))
    b = rhs((120, 4))
    x = P.solve(b)
    np.testing.assert_array_equal(P.solve(np.asfortranarray(b)), x)
    np.testing.assert_array_equal(P.solve(b[:, ::-2]), P.solve(b[:, ::-2].copy()))
    np.testing.assert_array_equal(P.solve(b[:, 1].tolist()), P.solve(b[:, 1].copy()))


def test_smallest_systems():
    P = si.mixed(si.ilu0(sparse.csr_matrix((0, 0), dtype=np.float32)))
    for dtype in (np.float64, np.complex128):
        for shape in ((0,), (0, 0), (0, 2)):
            x = P.solve(np.zeros(shape, dtype))
            assert x.shape == shape and x.dtype == dtype
    P = si.mixed(si.ilu0(sparse.csr_matrix(np.array([[4]], np.float32))))
    assert P.solve(np.array([2.**1000]))[0] == 2.**998


def test_values_that_are_not_finite():
    P = si.mixed(si.ilu0(matrix()))
    b = rhs((120, 3))
    x = P.solve(b)
    b[5, 0], b[7, 2] = np.nan, np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = P.solve(b)
    assert not np.isfinite(y[:, 0]).all() and not np.isfinite(y[:, 2]).all()
    np.testing.assert_array_equal(y[:, 1], x[:, 1])


def test_wrong_inputs():
    M = si.ilu0(matrix())
    P = si.mixed(M)
    for shape in ((), (119,), (3, 120), (120, 1, 1)):
        with pytest.raises(ValueError, match="b must have shape"):
            P.solve(np.ones(shape))
    with pytest.raises(TypeError, match="numeric"):
        P.solve(np.full(120, "a"))
    for wrong in (lambda b: b, None, si.ilu0):
        with pytest.raises(TypeError, match="dtype"):
            si.mixed(wrong)
    with pytest.raises(TypeError, match="dtype"):
        si.mixed(np.eye(3, dtype=int))
    with pytest.raises(ValueError, match="square"):
        si.mixed(sparse.csr_matrix((2, 3), dtype=np.float32))


def test_symmetry_flags():
    M = si.ilu0(fd3d(6, 6, dtype=np.float32))
    assert not hasattr(si.mixed(M), "is_symmetric")
    b = np.ones(36)
    si.planczos(fd3d(6, 6), b, M=si.mixed(M))
    setattr(M, "is_symmetric", False)
    P = si.mixed(M)
    assert P.is_symmetric is False and not hasattr(P, "is_hermitian")
    with pytest.raises(ValueError, match="M must be Hermitian"):
        si.planczos(fd3d(6, 6), b, M=P)


def steps(solver, A, b, M, **options):
    seen = []
    x, info = solver(A, b, M=M, callback=seen.append, **options)
    assert not np.any(info)
    return x, len(seen)


@pytest.mark.parametrize("solver,method,tol", [("fgmres", si.ilu0, 1e-10), ("fgmres", si.ilut, 1e-10),
                                               ("pcg", si.fsai0, 1e-12)])
@pytest.mark.parametrize("scale", [1., 1e150])
def test_step_counts(solver, method, tol, scale):
    """The solver converges as with factors in double precision."""
    A = fd3d(11, 10, 9)
    b = rhs(A.shape[0]) * scale
    solve = getattr(si, solver)
    _, expected = steps(solve, A, b, method(A), tol=tol)
    x, count = steps(solve, A, b, si.mixed(method(A.astype(np.float32))), tol=tol)
    assert abs(count - expected) <= 1
    assert np.linalg.norm((A @ x - b) / scale) <= 1.01 * tol * np.linalg.norm(b / scale)


def test_solver_with_blocks_and_complex_vectors():
    A = fd3d(9, 8, 7)
    M = si.mixed(si.fsai0(A.astype(np.float32)))
    B = rhs((A.shape[0], 4))
    X, info = si.pcg(A, B, M=M, tol=1e-11)
    assert not info.any()
    assert (np.linalg.norm(A @ X - B, axis=0) <= 1.01e-11 * np.linalg.norm(B, axis=0)).all()
    b = B[:, 0] + 1j * B[:, 1]
    x, info = si.fgmrez(A, b, M=M, tol=1e-11)
    assert info == 0 and np.linalg.norm(A @ x - b) <= 1.01e-11 * np.linalg.norm(b)


@pytest.mark.parametrize("size", [1e-41, 1e-40, 1e-38, 1e-20, 1e20, 1e37])
@pytest.mark.parametrize("shape", [40, (40, 3)])
def test_results_out_of_range(size, shape):
    """M b is in range, but M applied to b / max(b) is not."""
    A = sparse.diags([-np.ones(39), 4 * np.ones(40), -np.ones(39)], [-1, 0, 1])
    A = sparse.csr_matrix(size * A).astype(np.float32)
    M, x = si.fsai0(A), rhs(shape)
    b = A.astype(np.float64) @ x
    y = si.mixed(M).solve(b)
    expected = M.solve(b)
    np.testing.assert_allclose(y, expected, atol=1e-4 * np.abs(expected).max())


def test_one_more_solve_only_out_of_range():
    calls: list = []

    class Scaled:
        dtype, shape, accepts_blocks = np.dtype(np.float32), (3, 3), True

        def __init__(self, factor):
            self.factor = np.float32(factor)

        def solve(self, b):
            calls.append(b.shape)
            with np.errstate(over="ignore", invalid="ignore"):
                return self.factor * (self.factor * b)

    for factor, count in ((1., 1), (1e9, 1), (1e-9, 1), (1e25, 2), (1e-25, 2)):
        calls.clear()
        b = np.array([[1., 0., np.inf], [2., 0., 1.], [3., 0., 1.]])
        with np.errstate(invalid="ignore"):
            x = si.mixed(Scaled(factor)).solve(b)
        assert len(calls) == count
        np.testing.assert_allclose(x[:, 0], float(np.float32(factor))**2 * b[:, 0], rtol=1e-6)
        assert not x[:, 1].any() and not np.isfinite(x[:, 2]).all()


def test_overflow_of_the_first_solve_is_silent():
    """NumPy reports an overflow only if the result does not fit at the second scale either."""
    A = sparse.csr_matrix(np.array([[1, -5], [0, 1]], np.float32) * np.float32(2.**-126))
    M = si.mixed(si.ilu0(A, backend="python"))
    b = np.array([61., 57.]) * 2.**-105
    with np.errstate(over="raise", invalid="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        for v in (b, np.c_[b, b * 2.**200, 0 * b]):
            np.testing.assert_array_equal(A.astype(np.float64) @ M.solve(v), v)
    A = sparse.csr_matrix(np.array([[1e-38, -1e38], [0, 1e-38]], np.float32))
    with pytest.warns(RuntimeWarning, match="tiny pivot"):
        M = si.mixed(si.ilu0(A, backend="python"))
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        M.solve(np.ones(2))
