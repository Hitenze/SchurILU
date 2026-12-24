import tracemalloc
from functools import partial

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, splu

import schurilu
from schurilu import fsai0, ilu0, iluk, ilut, pcg, superlu
from tests.conftest import fd3d

block_pcg = partial(pcg, method="block")
BACKENDS = ["python"] + (["cpp"] if schurilu.backend.compiled_available() else [])
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]

pytestmark = pytest.mark.parametrize("backend", BACKENDS)


def problem(dtype=np.float64, nx=9, ny=8):
    """2D Laplacian, with random link phases if complex."""
    n = nx * ny
    A = sp.csr_matrix(fd3d(nx, ny)).astype(np.float64)
    if np.dtype(dtype).kind == "c":
        phase = sp.diags(np.exp(1j * np.arange(n) ** 2))
        A = sp.csr_matrix(phase @ A @ phase.conj())
    return sp.csr_matrix(A).astype(dtype)


def block(n, k, dtype=np.float64, seed=0):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, k))
    if np.dtype(dtype).kind == "c":
        B = B + 1j * rng.standard_normal((n, k))
    return B.astype(dtype)


def residuals(A, B, X):
    B = np.asarray(B)
    X = X.reshape(B.shape)
    return np.linalg.norm(B - A @ X, axis=0) / np.maximum(np.linalg.norm(B, axis=0), 1e-300)


def count(A, B, **options):
    steps = []
    X, info = block_pcg(A, B, callback=steps.append, **options)
    return X, info, len(steps)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("k", [2, 3, 5, 8, 13, 16, 21])
def test_matches_direct_solve(backend, dtype, k):
    A = problem(dtype)
    B = block(A.shape[0], k, dtype)
    tol = 1e-4 if np.finfo(dtype).eps > 1e-10 else 1e-10
    X, info = block_pcg(A, B, M=ilu0(A), tol=tol, backend=backend)
    assert X.shape == B.shape and X.dtype == dtype
    assert info.dtype == np.int64 and info.shape == (k,) and not info.any()
    assert (residuals(A, B, X) <= tol * 1.01).all()
    exact = np.linalg.solve(A.toarray().astype(np.complex128), B)
    np.testing.assert_allclose(X, exact, atol=200 * tol * np.abs(exact).max())


@pytest.mark.parametrize("precond", ["none", "ilu0", "iluk", "fsai", "matrix", "callable", "operator"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_preconditioners(backend, precond, dtype):
    A = problem(dtype)
    n = A.shape[0]
    ilu = ilu0(A)
    M = {
        "none": None, "ilu0": ilu, "iluk": iluk(A, lfil=2), "fsai": fsai0(A),
        "matrix": sp.diags(1 / A.diagonal()).tocsr(), "callable": lambda v: ilu.solve(v),
        "operator": LinearOperator((n, n), matvec=ilu.solve, dtype=dtype),
    }[precond]
    B = block(n, 6, dtype)
    X, info, steps = count(A, B, M=M, tol=1e-9, backend=backend)
    assert not info.any()
    assert (residuals(A, B, X) <= 1.01e-9).all()
    single = []
    for j in range(6):
        norms = []
        assert pcg(A, B[:, j], M=M, tol=1e-9, callback=norms.append, backend=backend)[1] == 0
        single.append(len(norms))
    assert steps < min(single)


@pytest.mark.parametrize("form", ["csc", "coo", "dia", "lil", "dense", "callable", "operator"])
def test_operator_forms(backend, form):
    A = problem()
    B = block(A.shape[0], 4)
    op = {"dense": A.toarray(), "callable": lambda v: A @ v,
          "operator": LinearOperator(A.shape, matvec=lambda v: A @ v, dtype=A.dtype)}
    op = op[form] if form in op else A.asformat(form)
    X, info = block_pcg(op, B, M=ilu0(A), tol=1e-9, backend=backend)
    assert not info.any()
    assert (residuals(A, B, X) <= 1.01e-9).all()


def test_one_step_with_exact_factors(backend):
    for dtype in (np.float64, np.complex128):
        A = problem(dtype)
        n = A.shape[0]
        B = block(n, 7, dtype)
        for M in (iluk(A, lfil=n), ilut(A, droptol=0, lfil=n), splu(A.tocsc())):
            X, info, steps = count(A, B, M=M, tol=1e-10, backend=backend)
            assert not info.any() and steps == 1


def dependent(kind, n):
    B = block(n, 8)
    if kind == "repeated":
        B[:] = B[:, :1]
    elif kind == "low rank":
        B = B[:, :3] @ block(3, 8, seed=1)
    elif kind == "zero columns":
        B[:, ::3] = 0
    elif kind == "all zero":
        B[:] = 0
    elif kind == "nearly low rank":
        B = B @ np.diag(np.logspace(0, -15, 8)) @ np.linalg.qr(block(8, 8, seed=1))[0]
    elif kind == "close pair":
        B[:, 5] = B[:, 2] + 1e-13 * B[:, 5]
    elif kind == "norms":
        B *= np.logspace(-6, 6, 8)
    elif kind == "units":
        B = np.eye(n)[:, 20:28]
    elif kind == "integers":
        B = np.arange(8 * n).reshape(n, 8) % 5
    return B


@pytest.mark.parametrize("kind", ["repeated", "low rank", "zero columns", "all zero", "nearly low rank",
                                  "close pair", "norms", "units", "integers"])
@pytest.mark.parametrize("size", [2, 8])
def test_dependent_right_hand_sides(backend, kind, size):
    A = problem(nx=16, ny=15)
    B = dependent(kind, A.shape[0])
    X, info = block_pcg(A, B, M=ilu0(A), tol=1e-10, block_size=size, backend=backend)
    assert not info.any()
    assert (np.linalg.norm(B - A @ X, axis=0) <= 1.01e-10 * np.linalg.norm(B, axis=0)).all()
    assert not X[:, ~B.any(axis=0)].any()


def test_repeated_columns_cost_one_vector(backend):
    A = problem(nx=16, ny=15)
    applied = []

    def apply(v):
        applied.append(1)
        return A @ v

    b = block(A.shape[0], 1)
    count(apply, b, tol=1e-8, backend=backend)
    single = len(applied)
    applied.clear()
    _, info = block_pcg(apply, np.repeat(b, 6, axis=1), tol=1e-8, backend=backend)
    assert not info.any()
    # Two final checks of all columns, otherwise one product per step.
    assert len(applied) <= single + 24


@pytest.mark.parametrize("k", [40, 75])
def test_more_columns_than_unknowns(backend, k):
    A = problem(nx=6, ny=5)
    B = block(30, k)
    for size in (16, 100):
        X, info = block_pcg(A, B, tol=1e-10, block_size=size, backend=backend)
        assert not info.any()
        assert (residuals(A, B, X) <= 1.01e-10).all()


def test_rank_loss_during_the_solve(backend):
    # Columns 0 to 3 lie in a 4-dimensional invariant subspace and finish first.
    A = sp.block_diag([sp.diags([1., 2., 3., 4.]), problem(nx=16, ny=15)]).tocsr()
    B = np.zeros((A.shape[0], 6))
    B[:4, :4] = block(4, 4)
    B[4:, 4:] = block(A.shape[0] - 4, 2, seed=1)
    X, info, steps = count(A, B, tol=1e-10, backend=backend)
    assert not info.any() and steps > 10
    assert (residuals(A, B, X) <= 1.01e-10).all()


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_preconditioner_that_is_not_hermitian(backend, dtype):
    A = problem(dtype, nx=16, ny=15)
    B = block(A.shape[0], 8, dtype)
    for M in (ilut(A, droptol=3e-2, lfil=8), superlu(A, droptol=1e-2)):
        X, info, steps = count(A, B, M=M, tol=1e-10, backend=backend)
        assert not info.any()
        assert (residuals(A, B, X) <= 1.01e-10).all()
        assert steps < 30


def test_shapes_and_limits(backend):
    A = problem()
    n = A.shape[0]
    b = block(n, 1)
    x, info = block_pcg(A, b[:, 0], tol=1e-9, backend=backend)
    assert x.shape == (n,) and type(info) is int and info == 0
    np.testing.assert_allclose(x, np.linalg.solve(A.toarray(), b[:, 0]), atol=1e-7)
    X, info = block_pcg(A, b, backend=backend)
    assert X.shape == (n,) and type(info) is int and info == 0
    X, info = block_pcg(A, np.zeros((n, 0)), backend=backend)
    assert X.shape == (n, 0) and info.shape == (0,)
    X, info = block_pcg(sp.csr_matrix((0, 0)), np.zeros((0, 3)), backend=backend)
    assert X.shape == (0, 3) and not info.any()
    B = block(n, 5)
    X, info = block_pcg(A, B, maxiter=0, backend=backend)
    assert not X.any() and (info == 1).all()
    X, info, steps = count(A, B, maxiter=3, tol=1e-12, backend=backend)
    assert (info == 3).all() and steps == 3
    X, info, steps = count(A, B, maxiter=3, tol=1e-12, block_size=2, backend=backend)
    assert (info == 3).all() and steps == 9


def test_groups_of_one_column_match_pcg(backend):
    # Two columns, because the block solver never sees a single one.
    A = problem()
    B = block(A.shape[0], 2)
    options = dict(M=ilu0(A), tol=1e-10, backend=backend)
    norms = []
    X, info = block_pcg(A, B, block_size=1, callback=norms.append, **options)
    assert not info.any()
    start = 0
    for j in range(2):
        old = []
        x, _ = pcg(A, B[:, j], callback=old.append, **options)
        new = np.array(norms)[start:start + len(old), j]
        np.testing.assert_allclose(X[:, j], x, rtol=1e-8)
        np.testing.assert_allclose(new, old, rtol=1e-3, atol=1e-13)
        start += len(old)
    assert start == len(norms)


def test_tolerances_per_column(backend):
    A = problem(nx=16, ny=15)
    B = block(A.shape[0], 4)
    tol = np.array([1e-2, 1e-6, 1e-10, 0])
    atol = np.array([0, 0, 0, 1e-3])
    X, info = block_pcg(A, B, tol=tol, atol=atol, backend=backend)
    assert not info.any()
    limits = np.maximum(atol, tol * np.linalg.norm(B, axis=0))
    assert (np.linalg.norm(B - A @ X, axis=0) <= 1.01 * limits).all()


def test_initial_guess(backend):
    A = problem()
    B = block(A.shape[0], 5)
    exact = np.linalg.solve(A.toarray(), B)
    X, info, steps = count(A, B, x0=exact, tol=1e-10, backend=backend)
    assert steps == 0 and not info.any()
    start = exact.copy()
    start[:, 1] = 0
    start[:, 3] += 1e-3
    B[:, 4] = 0
    kept = start.copy()
    X, info = block_pcg(A, B, x0=start, tol=1e-10, atol=1e-9, backend=backend)
    assert not info.any()
    np.testing.assert_array_equal(start, kept)
    np.testing.assert_array_equal(X[:, 0], exact[:, 0])
    assert (np.linalg.norm(B - A @ X, axis=0) <= 1.1e-9 + 1e-10 * np.linalg.norm(B, axis=0)).all()


def test_callback_reports_residual_norms(backend):
    A = problem(nx=16, ny=15)
    B = block(A.shape[0], 6) * np.logspace(-3, 3, 6)
    history = []
    X, info = block_pcg(A, B, tol=1e-8, block_size=3, callback=history.append, backend=backend)
    history = np.array(history)
    assert history.shape[1] == 6
    np.testing.assert_allclose(history[0, 3:], np.linalg.norm(B[:, 3:], axis=0), rtol=1e-14)
    np.testing.assert_allclose(history[-1], np.linalg.norm(B - A @ X, axis=0), rtol=1e-3)
    values = []
    block_pcg(A, B[:, 0], callback=values.append, backend=backend)
    assert all(isinstance(v, float) for v in values)

    def stop(_):
        raise KeyError("stop")

    with pytest.raises(KeyError):
        block_pcg(A, B, callback=stop, backend=backend)


@pytest.mark.parametrize("k", [1, 4, 5])
def test_indefinite_systems_break_down(backend, k):
    A = problem(nx=16, ny=15)
    B = block(A.shape[0], k)
    X, info = block_pcg(A - 1.3 * sp.identity(A.shape[0]), B, tol=1e-10, backend=backend)
    assert np.all(info < 0) and np.isfinite(X).all()
    X, info = block_pcg(-A, B, backend=backend)
    assert np.all(info == -1)
    X, info = block_pcg(A, B, M=lambda v: -v, backend=backend)
    assert np.all(info == -1) and not X.any()
    # An indefinite M must not produce a wrong answer.
    d = np.ones(A.shape[0])
    d[::7] = -1
    X, info = block_pcg(A, B, M=sp.diags(d).tocsr(), tol=1e-8, maxiter=200, backend=backend)
    assert np.all((info != 0) | (residuals(A, B, X) <= 1.01e-8))


def test_breakdown_in_one_column_leaves_the_others(backend):
    A = sp.block_diag([problem(), -sp.identity(3)]).tocsr()
    B = np.zeros((A.shape[0], 5))
    B[:-3] = block(A.shape[0] - 3, 5)
    B[-1, 2] = 1
    X, info = block_pcg(A, B, tol=1e-9, backend=backend)
    assert info[2] < 0 and not np.delete(info, 2).any()
    good = [0, 1, 3, 4]
    assert (residuals(A, B, X)[good] <= 1.01e-9).all()


@pytest.mark.parametrize("dtype,big", [(np.float64, 900), (np.complex128, 900), (np.float32, 100)])
def test_extreme_scaling(backend, dtype, big):
    A = problem(dtype)
    B = block(A.shape[0], 4, dtype)
    tol = 1e-3 if dtype == np.float32 else 1e-9
    base, info, steps = count(A, B, M=ilu0(A), tol=tol, backend=backend)
    for a, b in [(-big, 0), (big, 0), (0, -big), (0, big), (-big, -big), (big, big)]:
        S = sp.csr_matrix(A)
        S.data = S.data * np.ldexp(dtype(1).real, a)
        exponent = np.array([b, b // 2, 0, b])
        R = B * np.ldexp(np.ones(4, dtype=dtype(0).real.dtype), exponent)
        X, info, n = count(S, R, M=ilu0(A), tol=tol, backend=backend)
        assert not info.any() and n == steps
        with np.errstate(over="ignore", under="ignore"):
            expected = base * np.ldexp(np.ones(4), exponent - a)
        np.testing.assert_allclose(X, expected.astype(dtype), rtol=1e-3 if dtype == np.float32 else 1e-8)
    X, info, n = count(A, B, M=lambda v: v * dtype(np.ldexp(1., big)), tol=tol, backend=backend)
    assert not info.any()


def test_solution_overflow_is_reported(backend):
    A = problem() * 1e-200
    X, info = block_pcg(A, block(A.shape[0], 2) * np.array([1, 1e200]), backend=backend)
    assert info[0] == 0 and info[1] > 0


def test_unattainable_tolerance(backend):
    A = problem(np.float32, nx=16, ny=15)
    B = block(A.shape[0], 3, np.float32)
    X, info = block_pcg(A, B, tol=1e-14, maxiter=100, backend=backend)
    assert (info == 100).all()
    assert (residuals(A, B, X) < 1e-5).all()


def test_invalid_arguments(backend):
    A = problem()
    n = A.shape[0]
    B = block(n, 3)
    for options, message in [
            (dict(tol=-1), "tol must be finite"), (dict(tol=np.nan), "tol must be finite"),
            (dict(tol=[1, 2]), "tol must be a number"), (dict(atol=-1), "atol must be finite"),
            (dict(maxiter=-1), "maxiter"), (dict(maxiter=1.5), "maxiter"),
            (dict(block_size=0), "block_size"), (dict(x0=np.zeros(n)), "x0 must have shape"),
            (dict(x0=B * np.nan), "x0 contains NaN"),
            (dict(M=sp.identity(n - 1).tocsr()), "operator must have shape"),
            (dict(M=lambda v: v * np.nan), "preconditioner returned NaN"),
            (dict(b=B[:-1]), "operator must have shape"),
            (dict(b=B[:, :, None]), "b must be a vector"),
            (dict(b=np.where(B > 2, np.inf, B)), "b contains NaN")]:
        with pytest.raises(ValueError, match=message):
            block_pcg(A, backend=backend, **{"b": B, **options})
    broken = A.copy()
    broken.data[5] = np.nan
    with pytest.raises(ValueError):
        block_pcg(broken, B, backend=backend)
    with pytest.raises(TypeError):
        block_pcg(A, B, M=lambda v: v * 1j, backend=backend)
    with pytest.raises(TypeError):
        block_pcg(A, B.astype(object), backend=backend)


@pytest.mark.skipif("cpp" not in BACKENDS, reason="needs the compiled backend")
@pytest.mark.parametrize("dtype", DTYPES)
def test_backends_agree(backend, dtype):
    if backend == "python":
        pytest.skip("compares both backends once")
    A = problem(dtype, nx=20, ny=19)
    tol = 1e-4 if np.finfo(dtype).eps > 1e-10 else 1e-9
    for k in (1, 6, 11):
        B = block(A.shape[0], k, dtype)
        runs = [count(A, B, M=ilu0(A), tol=tol, backend=name) for name in BACKENDS]
        assert abs(runs[0][2] - runs[1][2]) <= 1
        np.testing.assert_allclose(runs[0][0], runs[1][0], atol=100 * tol * np.abs(runs[0][0]).max())


def singular(kind):
    """A semidefinite A and right-hand sides of which only the last is inconsistent."""
    rng = np.random.default_rng(0)
    if kind == "neumann":
        T = sp.diags([-1., np.r_[1., np.full(14, 2.), 1.], -1.], [-1, 0, 1], shape=(16, 16))
        A = sp.kron(T, sp.identity(16)) + sp.kron(sp.identity(16), T)
        B = rng.standard_normal((256, 4))
        B -= B.mean(axis=0)
        B[:, 3] += 1
        return sp.csr_matrix(A), B
    A = sp.diags(np.linspace(1, 3, 59)) if kind == "diagonal" else fd3d(12, 12)
    A = sp.csr_matrix(sp.block_diag([sp.csr_matrix([[0.]]), A]))
    B = rng.standard_normal((A.shape[0], 4))
    B[0, :3] = 0
    return A, B


@pytest.mark.parametrize("form", ["matrix", "callable", "blocks"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["diagonal", "empty_row", "neumann"])
def test_inconsistent_column_of_a_singular_system(backend, kind, dtype, form):
    A, B = singular(kind)
    A, B = A.astype(dtype), B.astype(dtype)
    tol = 1e-3 if np.finfo(dtype).eps > 1e-10 else 1e-6
    op = A

    def apply(v):
        return A @ v

    if form != "matrix":
        op, apply.accepts_blocks = apply, form == "blocks"
    good = np.arange(4) < 3
    enough = {"diagonal": 14, "empty_row": 60, "neumann": 110}[kind]
    for maxiter in (enough, enough + 7, 2 * enough, 1000):
        X, info = block_pcg(op, B, tol=tol, maxiter=maxiter, backend=backend)
        assert not info[good].any() and info[3]
        assert (residuals(A, B, X)[good] <= 1.01 * tol).all()
        assert np.isfinite(X).all()


def test_random_singular_systems(backend):
    for seed in range(40):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(8, 60))
        A = sp.diags(np.r_[0., np.linspace(1, 3, n - 1)]).tocsr()
        B = rng.standard_normal((n, 4))
        bad = int(rng.integers(4))
        B[0, np.arange(4) != bad] = 0
        X, info = block_pcg(A, B, backend=backend)
        assert info[bad] and np.count_nonzero(info) == 1
        assert (np.delete(residuals(A, B, X), bad) <= 1.01e-6).all()


@pytest.mark.parametrize("form", ["csr", "dense"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_matrix_with_nan(backend, value, form):
    A = problem()
    A.data[5] = value
    with pytest.raises(ValueError, match="NaN or Inf"), np.errstate(invalid="ignore"):
        block_pcg(A if form == "csr" else A.toarray(), block(A.shape[0], 3), backend=backend)


def test_matrix_is_not_copied(backend):
    A = problem(nx=20, ny=20).toarray()
    used = []

    def callback(_):
        used.append(tracemalloc.get_traced_memory()[0])

    tracemalloc.start()
    try:
        block_pcg(A, block(400, 2), maxiter=3, callback=callback, backend=backend)
    finally:
        tracemalloc.stop()
    assert max(used) < A.nbytes / 2


def test_operator_that_returns_nan(backend):
    A = problem()
    B = block(A.shape[0], 4)
    calls = []

    def apply(v):
        calls.append(1)
        return A @ v if len(calls) < 20 else np.full_like(v, np.nan)

    for options in ({"A": apply}, {"A": A, "M": apply}):
        calls.clear()
        with pytest.raises(ValueError, match="returned NaN or Inf"):
            block_pcg(b=B, backend=backend, **options)


@pytest.mark.parametrize("dtype, exponents", [(np.float64, (0, -160, -200, -300)),
                                              (np.float32, (0, -20, -30))])
def test_start_much_larger_than_the_right_hand_side(backend, dtype, exponents):
    A = problem(dtype, 6, 6)
    x0 = block(36, 3, dtype, seed=1)
    atol = 1e-8 if dtype == np.float64 else 1e-3
    for e in exponents:
        for scale in (1, 1e10):
            B = (block(36, 3) * 10. ** e).astype(dtype)
            norms = []
            X, info = block_pcg(A, B, x0 * dtype(scale), atol=atol * scale, callback=norms.append,
                                backend=backend)
            assert not info.any() and np.isfinite(norms).all()
            assert (np.linalg.norm(B - A @ X, axis=0) <= 1.01 * max(
                atol * scale, 1e-6 * np.linalg.norm(B, axis=0).max())).all()


@pytest.mark.parametrize("dtype, e", [(np.float64, 1000), (np.float32, 110), (np.float32, 60)])
def test_right_hand_side_is_not_lost_next_to_a_huge_start(backend, dtype, e):
    A = sp.diags([1., 2., 5.]).tocsr().astype(dtype)
    B = np.ldexp(block(3, 3), -e // 2 - 5).astype(dtype)
    x0 = np.ldexp(block(3, 3, seed=1), e // 2 + 5).astype(dtype)
    X, info = block_pcg(A, B, x0, maxiter=100, backend=backend)
    R = np.ldexp(B.astype(float) - A.astype(float) @ X, e // 2)
    assert not info.any()
    assert (np.linalg.norm(R, axis=0) <= 2e-6 * np.linalg.norm(np.ldexp(B, e // 2), axis=0)).all()
    X, info = block_pcg(A, B, x0, maxiter=0, backend=backend)
    assert np.array_equal(X, x0) and info.all()


def test_norms_do_not_underflow(backend):
    A = sp.diags([1., 2., 5.]).tocsr()
    solved = 0
    for seed in range(20):
        x0 = block(3, 3, seed=seed)
        X, info = block_pcg(A, np.zeros_like(x0), x0, maxiter=500, backend=backend)
        assert not (A @ X[:, info == 0]).any()
        solved += np.count_nonzero(info == 0)
    assert solved >= 50  # of 60, as the tolerance is zero and rounding can leave about 1e-296
