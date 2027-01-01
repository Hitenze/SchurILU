import importlib
from functools import partial

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, splu

import schurilu
from schurilu import backend as backends
from schurilu import fgmres, fgmrez
from schurilu.utils import fd3d
from tests.conftest import tridiag

block_fgmres = partial(fgmres, method="block")
BACKENDS = ["python", "cpp"] if backends.compiled_available() else ["python"]
MODES = ["rank", "restart", "step"]
PRECONDITIONERS = {
    "none": lambda A: None,
    "ilu0": schurilu.ilu0,
    "iluk": lambda A: schurilu.iluk(A, 1),
    "ilut": lambda A: schurilu.ilut(A, 1e-2, 10),
    "iluc": lambda A: schurilu.iluc(A, 1e-2, 10),
    "ilutp": lambda A: schurilu.ilutp(A, 1e-2, 10),
    "schur": lambda A: with_schur_solver(schurilu.ilu0(A, nB=A.shape[0] // 2)),
    "arms": schurilu.arms,
    "gemslr": schurilu.GeMSLR,
    "superlu": lambda A: schurilu.superlu(A, droptol=1e-2),
    "splu": lambda A: splu(A.tocsc()),
    "callable": lambda A: schurilu.ilu0(A).solve,
    "operator": lambda A: LinearOperator(A.shape, schurilu.ilu0(A).solve, dtype=A.dtype),
}


def with_schur_solver(M):
    return M.with_schur_solver(schurilu.ilut(M.S, 1e-2, 10))


pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture(params=MODES)
def mode(request):
    return request.param


def convection(m, c=20., shift=0.):
    """Upwind convection-diffusion on an m x m grid."""
    h = 1 / (m + 1)
    D = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(m, m))
    U = sp.diags([-1., 1.], [-1, 0], shape=(m, m))
    x = sp.diags(np.arange(1, m + 1) * h)
    eye = sp.identity(m)
    A = sp.kron(D, eye) + sp.kron(eye, D) + c * h * (sp.kron(x, U) + sp.kron(U, eye - x))
    return sp.csr_matrix(A + shift * sp.identity(m * m))


def block(n, k, dtype=np.float64, seed=0):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, k))
    if np.dtype(dtype).kind == "c":
        B = B + 1j * rng.standard_normal((n, k))
    return B.astype(dtype)


def residuals(A, B, X):
    wide = np.result_type(A.dtype, B.dtype, np.float64)
    R = B.astype(wide) - A.astype(wide) @ X.astype(wide)
    return np.linalg.norm(R, axis=0) / np.linalg.norm(B.astype(wide), axis=0)


def check(A, B, tol=1e-8, **kwargs):
    X, info = block_fgmres(A, B, tol=tol, **kwargs)
    assert X.shape == (B.shape if B.shape[1] != 1 else B.shape[:1])
    assert np.shape(info) == X.shape[1:] and not np.any(info)
    X = X.reshape(B.shape)
    assert (residuals(A, B, X) <= tol * (1 + 1e-6)).all()
    return X


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_precisions(backend, mode, dtype):
    A = convection(12).astype(dtype)
    B = block(144, 5, dtype)
    tol = 1e-5 if np.finfo(dtype).eps > 1e-10 else 1e-11
    if np.dtype(dtype) == np.complex64:
        A = A.real
    X = check(A, B, tol, backend=backend, deflation=mode, M=schurilu.ilu0(A))
    assert X.dtype == dtype
    single = fgmrez if np.dtype(dtype).kind == "c" else fgmres
    for x, b in zip(X.T, B.T):
        y, info = single(A, b, M=schurilu.ilu0(A), tol=tol)
        assert info == 0
        assert np.linalg.norm(x - y) <= 100 * tol * np.linalg.norm(y)


@pytest.mark.parametrize("name", PRECONDITIONERS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_preconditioners(backend, name, dtype):
    """Every preconditioner, against a direct solve."""
    A = convection(12)
    if dtype == np.complex128:
        A = sp.csr_matrix(A + .1j * sp.identity(144))
    X = check(A, block(144, 6, dtype), 1e-10, M=PRECONDITIONERS[name](A), backend=backend)
    np.testing.assert_allclose(X, splu(A.tocsc()).solve(block(144, 6, dtype)), rtol=0, atol=1e-7)


def test_hermitian_preconditioner(backend, mode):
    A = fd3d(6, 6, 6)
    check(A, block(216, 6), M=schurilu.fsai0(A), backend=backend, deflation=mode)


@pytest.mark.parametrize("kind", ["dense", "csr", "csc", "lil", "operator", "callable"])
def test_operator_kinds(backend, kind):
    A = convection(8)
    op = {"dense": A.toarray(), "operator": LinearOperator(A.shape, A.dot, dtype=A.dtype),
          "callable": lambda x: A @ x}.get(kind)
    X, info = block_fgmres(A.asformat(kind) if op is None else op, block(64, 3), tol=1e-10,
                           backend=backend)
    assert not info.any()
    assert (residuals(A, block(64, 3), X) <= 1e-10).all()


def right_hand_sides():
    B = block(144, 6)
    rng = np.random.default_rng(1)
    zero = B.copy()
    zero[:, [1, 4]] = 0
    return {
        "duplicate": B[:, [0, 0, 1, 1, 0, 2]],
        "same": np.repeat(B[:, :1], 6, axis=1),
        "zero": zero,
        "all zero": 0 * B,
        "rank two": B[:, :2] @ rng.standard_normal((2, 6)),
        "nearly rank two": B[:, :2] @ rng.standard_normal((2, 6)) + 1e-9 * B,
        "at rounding": B[:, :2] @ rng.standard_normal((2, 6)) + 1e-15 * B,
        "graded": B * np.logspace(0, -14, 6) @ rng.standard_normal((6, 6)),
        "norms": B * np.logspace(-150, 150, 6),
        "points": np.eye(144)[:, 70:76],
        "one point": np.eye(144)[:, [0, 0, 0]] + np.eye(144)[:, [1, 2, 1]],
    }


@pytest.mark.parametrize("kind", right_hand_sides())
@pytest.mark.parametrize("complex_matrix", [False, True])
@pytest.mark.parametrize("restart", [3, 30])
def test_dependent_right_hand_sides(backend, mode, kind, complex_matrix, restart):
    A = convection(12, shift=.05j if complex_matrix else .05)
    B = right_hand_sides()[kind]
    X, info = block_fgmres(A, B, M=schurilu.ilu0(A), tol=1e-9, restart=restart, backend=backend,
                           deflation=mode)
    assert not info.any()
    norm = np.linalg.norm(B, axis=0)
    zero = norm == 0
    assert not X[:, zero].any()
    if not zero.all():
        assert (residuals(A, B[:, ~zero], X[:, ~zero]) <= 1e-9 * (1 + 1e-6)).all()


def count(M):
    calls = []

    def apply(x):
        calls.append(1)
        return M.solve(x)

    return calls, apply


def test_deflation_saves_work(backend):
    A = convection(20)
    M = schurilu.ilu0(A)
    B = block(400, 2) @ block(2, 8, seed=3)
    used = {}
    for name, rhs in (("dependent", B), ("random", block(400, 8))):
        calls, apply = count(M)
        check(A, rhs, M=apply, backend=backend)
        used[name] = len(calls)
    assert used["dependent"] < .6 * used["random"]


def test_parked_directions_return(backend):
    """Directions set aside while they are small must be used again."""
    A = convection(20)
    B = block(400, 1) @ np.ones((1, 4)) + 1e-6 * block(400, 4, seed=5)
    norms = []
    widths = []
    solve = schurilu.ilu0(A).solve

    def apply(x):
        widths.append(len(norms))
        return solve(x)

    check(A, B, 1e-10, M=apply, backend=backend, restart=50, callback=norms.append)
    width = np.bincount(widths)
    assert width.max() == 4
    loose = []
    check(A, B, 1e-4, M=lambda x: loose.append(1) or solve(x), backend=backend)
    assert len(loose) < len(widths) / 3


@pytest.mark.parametrize("k", [1, 2, 7, 8, 9, 20])
@pytest.mark.parametrize("block_size", [1, 3, 8, 64])
def test_groups(backend, k, block_size):
    A = convection(9)
    check(A, block(81, k), M=schurilu.ilu0(A), block_size=block_size, backend=backend)


def test_groups_of_one_column_match_fgmres(backend):
    # Two columns, because the block solver never sees a single one.
    A = convection(12)
    B = block(144, 2)
    options = dict(M=schurilu.ilu0(A), restart=15, backend=backend)
    norms = []
    X = check(A, B, 1e-10, block_size=1, callback=norms.append, **options)
    start = 0
    for j in range(2):
        old = []
        x, _ = fgmres(A, B[:, j], tol=1e-10, callback=old.append, **options)
        new = np.array(norms)[start:start + len(old), j]
        np.testing.assert_allclose(X[:, j], x, rtol=1e-8)
        np.testing.assert_allclose(new, old, rtol=1e-3, atol=1e-13)
        start += len(old)
    assert start == len(norms)


@pytest.mark.parametrize("n, k", [(0, 0), (0, 3), (5, 0), (1, 1), (1, 6), (3, 10)])
def test_small_shapes(backend, mode, n, k):
    A = sp.csr_matrix(3 * np.eye(n) + np.triu(np.ones((n, n))))
    B = block(n, k)
    for block_size in (4, 32):
        X, info = block_fgmres(A, B, tol=1e-12, backend=backend, deflation=mode,
                               block_size=block_size)
        assert X.shape == ((n, k) if k != 1 else (n,)) and not np.any(info)
        X = X.reshape(n, k)
        np.testing.assert_allclose(A @ X, B, atol=1e-11)


def test_one_dimensional_input(backend):
    A = convection(9)
    b = block(81, 1)[:, 0]
    X, info = block_fgmres(A, b[:, None], x0=b[:, None] / 9, backend=backend)
    x, single = block_fgmres(A, b, x0=b / 9, backend=backend)
    assert X.shape == x.shape == b.shape and single == info == 0 and isinstance(info, int)
    history = []
    block_fgmres(A, b, backend=backend, callback=history.append)
    assert history and all(isinstance(value, float) for value in history)
    np.testing.assert_array_equal(x, X)


def test_equal_groups(backend):
    """Nine columns with block_size 8 are solved as 4 + 5, not 8 + 1."""
    A = convection(9)
    B = block(81, 9)
    norms = []
    X, _ = block_fgmres(A, B, backend=backend, callback=norms.append)
    start = np.linalg.norm(B, axis=0)
    assert np.isclose(norms[0], start, rtol=1e-10).tolist() == [False] * 4 + [True] * 5


def test_full_factor_converges_in_one_step(backend, mode):
    for A in (convection(10), sp.csr_matrix(convection(10) + .3j * sp.identity(100))):
        n = A.shape[0]
        for M in (schurilu.ilut(A, 0, n), schurilu.iluk(A, n), schurilu.iluc(A, 0, n),
                  schurilu.ilutp(A, 0, n)):
            norms = []
            check(A, block(n, 5, A.dtype), 1e-12, M=M, backend=backend, deflation=mode,
                  callback=norms.append)
            assert len(norms) == 1


def test_cyclic_shift_needs_all_steps(backend, mode):
    """No progress until the space is exhausted; the residual then drops to zero."""
    n = 24
    A = sp.csr_matrix(np.roll(np.eye(n), 1, axis=0))
    norms = []
    X = check(A, np.eye(n)[:, [0, 12]], 1e-12, restart=n, callback=norms.append,
              backend=backend, deflation=mode)
    assert len(norms) == 12
    np.testing.assert_allclose(X, np.eye(n)[:, [23, 11]], atol=1e-12)


def test_mixed_convergence(backend, mode):
    """Easy and hard columns together: each one is held to its own tolerance."""
    d = np.r_[np.ones(100), np.linspace(1e-3, 1, 100)]
    A = sp.diags(d).tocsr()
    B = np.zeros((200, 6))
    B[:100, :3] = block(100, 3)
    B[100:, 3:] = block(100, 3, seed=1)
    check(A, B, 1e-10, restart=20, maxiter=2000, backend=backend, deflation=mode)


def test_tolerance_per_column(backend, mode):
    A = convection(16)
    B = block(256, 4)
    tol = np.array([1e-2, 1e-4, 1e-8, 1e-12])
    X, info = block_fgmres(A, B, M=schurilu.ilu0(A), tol=tol, backend=backend, deflation=mode)
    assert not info.any()
    assert (residuals(A, B, X) <= tol * (1 + 1e-6)).all()
    X, info = block_fgmres(A, B, M=schurilu.ilu0(A), tol=0, atol=tol, backend=backend)
    assert not info.any()
    assert (np.linalg.norm(B - A @ X, axis=0) <= tol * (1 + 1e-6)).all()


def test_iteration_limit(backend, mode):
    A = convection(16)
    B = block(256, 5)
    B[:, 2] = 0
    X0 = block(256, 5, seed=9)
    X0[:, 2] = 0
    X, info = block_fgmres(A, B, x0=X0, maxiter=0, backend=backend, deflation=mode)
    assert info.tolist() == [1, 1, 0, 1, 1]
    np.testing.assert_array_equal(X, X0)
    norms = []
    X, info = block_fgmres(A, B, maxiter=7, tol=1e-12, restart=5, backend=backend, deflation=mode,
                           callback=norms.append)
    assert info.tolist() == [7, 7, 0, 7, 7] and len(norms) == 7
    np.testing.assert_allclose(norms[-1], np.linalg.norm(B - A @ X, axis=0), rtol=1e-6, atol=0)


def test_callback_covers_all_groups(backend):
    A = convection(9)
    B = block(81, 5) * [1, 1e3, 1e-3, 1, 10]
    norms = []
    X, _ = block_fgmres(A, B, block_size=2, callback=norms.append, backend=backend)
    H = np.array(norms)
    assert H.shape[1] == 5
    np.testing.assert_allclose(H[0, 2:], np.linalg.norm(B[:, 2:], axis=0))
    np.testing.assert_allclose(H[-1], np.linalg.norm(B - A @ X, axis=0), rtol=1e-3)


def test_first_norm_of_a_zero_column(backend):
    """A zero column is scaled on its own and waits for the others, in a group of its own."""
    A = convection(9)
    B, x0 = block(81, 3), block(81, 3)[:, ::-1]
    B[:, 1] = 0
    norms = []
    block_fgmres(A, B, x0, maxiter=1, callback=norms.append, backend=backend)
    np.testing.assert_allclose(norms[0][1], np.linalg.norm(A @ x0[:, 1]))


def test_initial_guess(backend):
    A = convection(9)
    X0 = block(81, 4)
    B = A @ X0
    X, info = block_fgmres(A, B, x0=X0, backend=backend)
    assert not info.any()
    np.testing.assert_array_equal(X, X0)
    start = X0 + 1e-3
    keep = start.copy()
    check(A, B, 1e-10, x0=start, backend=backend)
    np.testing.assert_array_equal(start, keep)
    with np.errstate(all="ignore"):
        X, info = block_fgmres(A, 0 * B, x0=X0, atol=1e-9, backend=backend)
    assert not info.any()


def test_variable_preconditioner(backend, mode):
    A = convection(16)
    M = [schurilu.ilu0(A), schurilu.ilut(A, 1e-1, 3), schurilu.iluk(A, 2)]
    calls = []

    def apply(x):
        calls.append(1)
        return M[len(calls) // 3 % 3].solve(x)

    check(A, block(256, 5), 1e-10, M=apply, backend=backend, deflation=mode)


def test_singular_matrices(backend, mode):
    A = sp.diags(np.r_[0., np.linspace(1, 2, 49)]).tocsr()
    B = A @ block(50, 4)
    check(A, B, 1e-10, backend=backend, deflation=mode)
    B[0] = 1
    X, info = block_fgmres(A, B, maxiter=40, backend=backend, deflation=mode)
    assert (info == 40).all() and np.isfinite(X).all()
    zero = sp.csr_matrix((50, 50))
    X, info = block_fgmres(zero, B, maxiter=4, backend=backend, deflation=mode)
    assert (info == 4).all() and not X.any()


def test_residual_does_not_blow_up(backend, mode):
    """The factors of a singular matrix return huge vectors in its null space."""
    m = 10
    D = sp.diags([-1., np.r_[1., np.full(m - 2, 2.), 1.], -1.], [-1, 0, 1], shape=(m, m))
    A = sp.csr_matrix(sp.kron(D, sp.identity(m)) + sp.kron(sp.identity(m), D))
    B = block(m * m, 4)
    X, info = block_fgmres(A, B, M=schurilu.iluk(A, m * m), restart=10, maxiter=60, tol=1e-10,
                           backend=backend, deflation=mode)
    assert (info == 60).all()
    assert (residuals(A, B, X) <= 1).all()


def test_residual_may_grow_before_it_converges(backend, mode):
    """A wrong cycle is repaired by the next one, and not returned if there is none."""
    A = convection(8)
    B = block(64, 3)
    for maxiter in (1, 5):
        calls = []

        def apply(x):
            calls.append(1)
            return A @ x * (.01 if 3 < len(calls) <= 6 else 1)

        norms = []
        X, info = block_fgmres(apply, B, M=schurilu.iluk(A, 64), maxiter=maxiter, tol=1e-10,
                               callback=norms.append, backend=backend, deflation=mode)
        np.testing.assert_allclose(norms[0], 99 * np.linalg.norm(B, axis=0), rtol=1e-6)
        if maxiter == 1:
            assert info.tolist() == [1, 1, 1] and not X.any()
        else:
            assert not info.any() and (residuals(A, B, X) <= 1e-10).all()


def test_useless_preconditioner_ends(backend, mode):
    A = convection(8)
    e = np.ones(64)
    X, info = block_fgmres(A, block(64, 3), M=lambda x: e, maxiter=10, backend=backend,
                           deflation=mode)
    assert (info == 10).all() and np.isfinite(X).all()


@pytest.mark.parametrize("scale", [1e-300, 1e-160, 1e160, 1e300])
def test_extreme_scales(backend, scale):
    A = convection(8)
    B = block(64, 4)
    X, info = block_fgmres(A, B * scale, tol=1e-10, M=schurilu.ilu0(A), backend=backend)
    assert not info.any()
    assert (residuals(A, B, X / scale) <= 1e-9).all()
    X, info = block_fgmres(A * scale, B, tol=1e-10, backend=backend)
    assert not info.any()
    assert (residuals(A, B, X * scale) <= 1e-9).all()


def test_mixed_scales_in_one_block(backend):
    A = convection(8)
    scale = np.array([1e-310, 1e-200, 1, 1e200, 1e300])
    B = block(64, 5) * scale
    X, info = block_fgmres(A, B, tol=1e-6, M=schurilu.ilu0(A), backend=backend)
    assert not info.any()
    Y, info = block_fgmres(A, B[:, 1:] / scale[1:], tol=1e-12, M=schurilu.ilu0(A), backend=backend)
    np.testing.assert_allclose(X[:, 1:] / scale[1:], Y, atol=1e-4 * abs(Y).max())


@pytest.mark.skipif(len(BACKENDS) < 2, reason="needs the compiled backend")
@pytest.mark.parametrize("make", [lambda: convection(20, 40.), lambda: fd3d(8, 8, 8),
                                  lambda: fd3d(16, 16, 1, shift=.05 + .01j),
                                  lambda: tridiag(2.1, -1, -.8, 300)])
def test_backends_agree(mode, make):
    A = make()
    B = block(A.shape[0], 6, A.dtype)
    history = {}
    for name in BACKENDS:
        history[name] = []
        check(A, B, 1e-9, M=schurilu.ilut(A, 1e-1, 1), backend=name, deflation=mode,
              callback=history[name].append)
    old, new = (np.array(history[name]) for name in BACKENDS)
    assert old.shape == new.shape
    np.testing.assert_allclose(new, old, rtol=1e-3, atol=1e-12)


def test_nearly_singular_projected_matrix(backend):
    """Truncating it too early hides solutions that fgmres finds."""
    solved = [0, 0]
    for seed in range(6):
        rng = np.random.default_rng(seed)
        U, V = (np.linalg.qr(rng.standard_normal((40, 40)))[0] for _ in range(2))
        A = U * np.r_[np.ones(36), 1e-2, 1e-3, 1e-5, 3e-6] @ V
        B = rng.standard_normal((40, 4)).astype(np.float32)
        solved[0] += sum(fgmres(A, b, tol=1e-3, restart=40, maxiter=200)[1] == 0 for b in B.T)
        info = block_fgmres(A, B, tol=1e-3, restart=10, maxiter=200, backend=backend)[1]
        solved[1] += np.count_nonzero(info == 0)
    assert solved[1] >= solved[0] / 2 > 0


def test_fallback_without_lapack_pointers(monkeypatch):
    module = importlib.import_module("schurilu.krylov._block_fgmres")
    monkeypatch.setattr(module, "_routines", lambda dtype: None)
    A = convection(8)
    check(A, block(64, 3), M=schurilu.ilu0(A))


def test_invalid_arguments(backend):
    A = convection(4)
    B = block(16, 3)

    def fails(error, match, *args, **kwargs):
        with pytest.raises(error, match=match):
            block_fgmres(*args, backend=backend, **kwargs)

    fails(ValueError, "vector", A, B[None])
    fails(TypeError, "numeric", A, B.astype(str))
    fails(ValueError, "b contains NaN", A, np.where(B == B[0, 0], np.nan, B))
    fails(ValueError, "x0 must have shape", A, B, x0=B[:, :2])
    fails(ValueError, "x0 contains NaN", A, B, x0=B * np.inf)
    fails(ValueError, "operator must have shape", A[:, :8], B)
    fails(ValueError, "operator must have shape", A, B[:8])
    fails(ValueError, "operator must have shape", A, B, M=schurilu.ilu0(convection(3)))
    fails(ValueError, "tol must be finite", A, B, tol=-1)
    fails(ValueError, "tol must be a number", A, B, tol=[1e-3, 1e-4])
    fails(ValueError, "atol must be finite", A, B, atol=np.nan)
    fails(ValueError, "restart", A, B, restart=0)
    fails(ValueError, "maxiter", A, B, maxiter=-1)
    fails(ValueError, "block_size", A, B, block_size=0)
    fails(ValueError, "deflation must be one of", A, B, deflation="full")
    fails(ValueError, "preconditioner returned NaN", A, B, M=lambda x: x * np.nan)
    fails(ValueError, "operator returned NaN", lambda x: x * np.nan, B)
    fails(ValueError, "output must be a vector", lambda x: x[:3], B)
    fails(TypeError, "fgmrez", lambda x: x * 1j, B)
    fails(TypeError, "fgmrez", A, B, M=lambda x: x * 1j)


def test_callback_errors_propagate(backend):
    def stop(norms):
        raise KeyError("stop")

    with pytest.raises(KeyError, match="stop"):
        block_fgmres(convection(6), block(36, 3), callback=stop, backend=backend)
