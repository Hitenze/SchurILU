"""Krylov solves of (n, k) right-hand sides under schurilu.parallel.

The plan's threads run the products with A and M and the row-wise work of the block
solvers. Block PCG and the pseudo solves keep the serial order of every sum, so they equal
the serial compiled solve bit for bit. Block FGMRES with more than one thread runs its dense
products in PyTorch's BLAS, in fixed row blocks added in block order: repeats with the same
thread count give the same bits, and results are checked against the serial solve by true
residual, convergence and iteration count.
"""
import threading
from typing import Any, Callable

import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
from schurilu import parallel
from schurilu.utils import fd3d

THREADS = (1, 2, 4)


@pytest.fixture
def threads():
    before = torch.get_num_threads()

    def each(values=THREADS):
        for t in values:
            torch.set_num_threads(t)
            yield t

    try:
        yield each
    finally:
        torch.set_num_threads(before)


def _spd(n=20, dtype=np.float64):
    A = fd3d(n, n, 9).astype(dtype)
    if np.dtype(dtype).kind == "c":
        upper = sparse.triu(A, 1, format="csr")
        upper.data = upper.data * (1 + .1j)
        A = (sparse.diags(A.diagonal()) + upper + upper.conj().T).tocsr()
    return A.tocsr()


def _nonsym(n=3000, dtype=np.float64):
    rng = np.random.default_rng(1)
    R = sparse.random(n, n, density=5 / n, random_state=rng, format="csr")
    A = (R + sparse.eye(n) * 6 + sparse.diags(np.ones(n - 1), 1)).astype(dtype)
    if np.dtype(dtype).kind == "c":
        A = A + 0.2j * sparse.diags(np.ones(n - 1), -1)
    return A.tocsr()


def _rhs(n, k, dtype, seed=2):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, k))
    if np.dtype(dtype).kind == "c":
        B = B + 1j * rng.standard_normal((n, k))
    return B.astype(dtype)


PRECONDITIONERS: dict[str, Callable[..., Any] | None] = {
    "none": None,
    "ilu0": lambda mod, A: mod.ilu0(A),
    "iluk": lambda mod, A: mod.iluk(A, lfil=1),
    "ilut": lambda mod, A: mod.ilut(A, droptol=1e-3, lfil=20),
    "ilut_partial": lambda mod, A: mod.ilut(A, nB=A.shape[0] // 2, droptol=1e-3, lfil=20),
    "fsai": lambda mod, A: mod.fsai0(A),
    "gemslr": lambda mod, A: mod.GeMSLR(A, nlev=2, rank_k=2),
    "arms": lambda mod, A: mod.arms(A),
}
SERIAL = {"ilu0": lambda A: si.ilu0(A, backend="cpp"),
          "iluk": lambda A: si.iluk(A, lfil=1, backend="cpp"),
          "ilut": lambda A: si.ilut(A, droptol=1e-3, lfil=20, backend="cpp"),
          "ilut_partial": lambda A: si.ilut(A, nB=A.shape[0] // 2, droptol=1e-3, lfil=20,
                                            backend="cpp"),
          "fsai": lambda A: si.fsai0(A, backend="cpp"),
          "gemslr": lambda A: si.GeMSLR(A, nlev=2, rank_k=2, backend="cpp"),
          "arms": lambda A: si.arms(A, backend="cpp")}


def _solve(solver, A, B, M, **kw):
    norms: list[Any] = []
    x, info = solver(A, B, M=M, callback=norms.append, backend="cpp", **kw)
    return x, np.asarray(info), np.array(norms, dtype=np.float64)


def _assert_same(got, expected):
    for a, b in zip(got, expected):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)


def _checked_residuals(A, B, X, info, tol):
    """Check the given system even when the two solves agree bit for bit."""
    wide = np.result_type(X.dtype, np.float64)
    B2 = B.reshape(B.shape[0], -1).astype(wide)
    R = B2 - A.astype(wide) @ X.reshape(B2.shape)
    r, b = np.linalg.norm(R, axis=0), np.linalg.norm(B2, axis=0)
    solved = np.asarray(info).ravel() == 0
    assert np.all(r[solved] <= 1.01 * tol * b[solved])
    return r, b


def _assert_close(got, expected, A, B, tol):
    """Same convergence as the serial solve up to rounding in the dense products."""
    (x, info, norms), (y, info2, norms2) = got, expected
    assert x.dtype == y.dtype and x.shape == y.shape and info.shape == info2.shape
    assert np.all(np.isfinite(x))
    assert abs(len(norms) - len(norms2)) <= 2
    rx, b = _checked_residuals(A, B, x, info, tol)
    ry, _ = _checked_residuals(A, B, y, info2, tol)
    eps = np.finfo(x.real.dtype).eps
    assert np.all(rx <= 5 * ry + 100 * eps * b)
    # A column may converge one step earlier or later; it must still meet the tolerance.
    for i, j, r, s in zip(info.ravel(), info2.ravel(), rx, b):
        assert np.sign(i) == np.sign(j) or (j == 0 and r <= 1.5 * tol * s) or \
            (i == 0 and r <= 1.5 * tol * s)


def _exact(solver, options, threads):
    """Whether the parallel solve keeps the serial result bit for bit."""
    return threads == 1 or not (solver in ("fgmres", "fgmrez") and
                                options.get("method", "auto") in ("block", "auto"))


def _assert_matches(got, expected, A, B, tol, exact):
    if exact:
        _assert_same(got, expected)
        _checked_residuals(A, B, got[0], got[1], tol)
    else:
        _assert_close(got, expected, A, B, tol)


CASES = [("pcg", {"method": "block"}), ("pcg", {"method": "pseudo"}),
         ("fgmres", {"method": "block", "deflation": "step"}),
         ("fgmres", {"method": "block", "deflation": "restart"}),
         ("fgmres", {"method": "block", "deflation": "rank"}),
         ("fgmres", {"method": "pseudo"}), ("fgmres", {"method": "auto"})]


@pytest.mark.parametrize("pname", list(PRECONDITIONERS))
@pytest.mark.parametrize("solver, options", CASES, ids=[f"{s}-{'-'.join(o.values())}" for s, o in CASES])
def test_blocks_match_serial(pname, solver, options, threads):
    spd = solver == "pcg"
    if spd and pname in ("ilut", "ilut_partial", "gemslr", "arms"):
        pytest.skip("PCG needs a Hermitian preconditioner")
    if not spd and pname == "fsai":
        pytest.skip("FSAI needs a positive definite matrix")
    A = _spd() if spd else _nonsym()
    B = _rhs(A.shape[0], 9, np.float64)
    kw = dict(tol=1e-8, maxiter=60, **options)
    if solver == "fgmres":
        kw["restart"] = 15
    run = si.pcg if spd else si.fgmres
    serial = None if pname == "none" else SERIAL[pname](A)
    expected = _solve(run, A, B, serial, **kw)
    for t in threads():
        if pname == "none":
            got = _solve(run, parallel.SpMV(A), B, None, **kw)
        else:
            make = PRECONDITIONERS[pname]
            assert make is not None
            got = _solve(run, A, B, make(parallel, A), **kw)
        _assert_matches(got, expected, A, B, kw["tol"], _exact(solver, options, t))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("solver", ["pcg", "fgmres", "fgmrez"])
@pytest.mark.parametrize("method", ["block", "pseudo"])
def test_dtypes(dtype, solver, method, threads):
    if solver == "fgmrez" and method == "block" and np.dtype(dtype).kind != "c":
        pass
    A = _spd(dtype=dtype) if solver == "pcg" else _nonsym(dtype=dtype)
    B = _rhs(A.shape[0], 5, dtype)
    run = getattr(si, solver)
    kw = dict(tol=1e-6, maxiter=40, method=method)
    if solver != "pcg":
        kw["restart"] = 10
    expected = _solve(run, A, B, si.ilu0(A, backend="cpp"), **kw)
    for t in threads():
        _assert_matches(_solve(run, A, B, parallel.ilu0(A), **kw), expected, A, B, kw["tol"],
                        _exact(solver, kw, t))


def _special_blocks(n):
    rng = np.random.default_rng(5)
    B = rng.standard_normal((n, 6))
    B[:, 1] = 0                      # zero column
    B[:, 2] = B[:, 0]                # dependent columns
    B[:, 3] = 2 * B[:, 0] - B[:, 4]
    return B


@pytest.mark.parametrize("solver", ["pcg", "fgmres"])
@pytest.mark.parametrize("method", ["block", "pseudo"])
def test_zero_and_dependent_columns(solver, method, threads):
    A = _spd() if solver == "pcg" else _nonsym()
    B = _special_blocks(A.shape[0])
    run = si.pcg if solver == "pcg" else si.fgmres
    kw = dict(tol=1e-8, maxiter=80, method=method)
    expected = _solve(run, A, B, si.ilu0(A, backend="cpp"), **kw)
    for t in threads():
        _assert_matches(_solve(run, A, B, parallel.ilu0(A), **kw), expected, A, B, kw["tol"],
                        _exact(solver, kw, t))


@pytest.mark.parametrize("solver", ["pcg", "fgmres"])
def test_more_columns_than_rows(solver, threads):
    A = sparse.csr_matrix(np.array([[4., 1, 0, 0, 0], [1, 4, 1, 0, 0], [0, 1, 4, 1, 0],
                                    [0, 0, 1, 4, 1], [0, 0, 0, 1, 4]]))
    B = _rhs(5, 8, np.float64)
    run = si.pcg if solver == "pcg" else si.fgmres
    expected = _solve(run, A, B, si.ilu0(A, backend="cpp"), tol=1e-10, maxiter=20,
                      method="block")
    for t in threads():
        _assert_matches(_solve(run, A, B, parallel.ilu0(A), tol=1e-10, maxiter=20,
                               method="block"), expected, A, B, 1e-10,
                        _exact(solver, {"method": "block"}, t))


def test_singular_and_indefinite(threads):
    # Singular: a Laplacian with a pure Neumann row pattern; indefinite: a shifted one.
    L = _spd()
    n = L.shape[0]
    singular = (L - sparse.diags(np.asarray(L.sum(axis=1)).ravel())).tocsr()
    indefinite = (L - 2.5 * sparse.eye(n)).tocsr()
    B = _rhs(n, 6, np.float64)
    for A, M in ((singular, None), (indefinite, None)):
        for method in ("block", "pseudo"):
            expected = _solve(si.pcg, A, B, M, tol=1e-8, maxiter=50, method=method)
            for _ in threads():
                got = _solve(si.pcg, parallel.SpMV(A), B, M, tol=1e-8, maxiter=50, method=method)
                _assert_matches(got, expected, A, B, 1e-8, exact=True)
            # Breakdowns are reported per column (negative info) the same way.
            assert expected[1].shape == (6,)


class _BlockOperator:
    """A user operator that takes blocks; A stays a Python call under a parallel M."""

    accepts_blocks = True

    def __init__(self, A):
        self.A, self.shape, self.dtype = A, A.shape, A.dtype

    def __call__(self, x):
        return self.A @ x


@pytest.mark.parametrize("method", ["block", "pseudo"])
def test_user_operator_with_blocks(method, threads):
    A = _nonsym()
    B = _rhs(A.shape[0], 4, np.float64)
    op = _BlockOperator(A)
    expected = _solve(si.fgmres, op, B, si.ilu0(A, backend="cpp"), tol=1e-8, maxiter=40,
                      method=method)
    for t in threads():
        _assert_matches(_solve(si.fgmres, op, B, parallel.ilu0(A), tol=1e-8, maxiter=40,
                               method=method), expected, A, B, 1e-8,
                        _exact("fgmres", {"method": method}, t))


def test_pseudo_columns_equal_separate_solves_with_tiles(threads):
    # n >= 65536 uses the tiled sums; every column of a pseudo solve must equal its own solve.
    A = fd3d(41, 41, 41)
    B = _rhs(A.shape[0], 3, np.float64)
    for _ in threads((1, 4)):
        M = parallel.ilu0(A)
        runs: tuple[tuple[Callable[..., Any], dict[str, Any]], ...] = (
            (si.pcg, {}), (si.fgmres, {"restart": 10}))
        for run, kw in runs:
            X, info = run(A, B, M=M, tol=1e-8, maxiter=40, method="pseudo", **kw)
            _checked_residuals(A, B, X, info, 1e-8)
            for j in range(B.shape[1]):
                x, i = run(A, B[:, j], M=M, tol=1e-8, maxiter=40, **kw)
                np.testing.assert_array_equal(X[:, j], x)
                assert info[j] == i


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_block_fgmres_repeats_bit_for_bit(dtype, threads):
    A = _nonsym(10000, dtype)  # one full 8192-row block and a partial one
    B = _rhs(A.shape[0], 5, dtype)
    run = si.fgmrez if np.dtype(dtype).kind == "c" else si.fgmres
    tol = 1e-5 if np.finfo(dtype).bits == 32 else 1e-8
    kw = dict(tol=tol, maxiter=200, restart=20, method="block")
    serial = _solve(run, A, B, si.ilu0(A, backend="cpp"), **kw)
    for _ in threads((2, 3, 4)):
        M = parallel.ilu0(A)
        first = _solve(run, A, B, M, **kw)
        for _ in range(2):
            _assert_same(_solve(run, A, B, M, **kw), first)
        _assert_close(first, serial, A, B, tol)


def test_true_block_large_n_matches_serial(threads):
    A = fd3d(41, 41, 41)
    B = _rhs(A.shape[0], 4, np.float64)
    serial = si.iluk(A, lfil=1, backend="cpp")
    for run, kw in ((si.pcg, {}), (si.fgmres, {"restart": 8})):
        expected = _solve(run, A, B, serial, tol=1e-8, maxiter=30, method="block", **kw)
        for t in threads():
            _assert_matches(_solve(run, A, B, parallel.iluk(A, lfil=1), tol=1e-8, maxiter=30,
                                   method="block", **kw), expected, A, B, 1e-8,
                            _exact(run.__name__, {"method": "block"}, t))


def test_concurrent_callers(two_threads):
    A = _nonsym()
    M = parallel.iluk(A, lfil=1)
    blocks = [_rhs(A.shape[0], 5, np.float64, seed=s) for s in range(4)]
    expected = [si.fgmres(A, B, M=si.iluk(A, lfil=1, backend="cpp"), tol=1e-8, maxiter=60,
                          method=m) for B, m in zip(blocks, ("block", "pseudo") * 2)]
    results: list = [None] * 4

    def work(i):
        results[i] = si.fgmres(A, blocks[i], M=M, tol=1e-8, maxiter=60,
                               method=("block", "pseudo")[i % 2])

    workers = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    for i, ((x, info), (y, info2)) in enumerate(zip(results, expected)):
        rx, b = _checked_residuals(A, blocks[i], x, info, 1e-8)
        if i % 2:  # pseudo: the serial result exactly
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(info, info2)
        else:
            assert np.array_equal(info == 0, info2 == 0)
            assert np.all(rx <= 1.5e-8 * b)


def test_nan_in_block_is_rejected():
    A = _nonsym()
    B = _rhs(A.shape[0], 3, np.float64)
    B[5, 1] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        si.fgmres(A, B, M=parallel.ilu0(A))
    with pytest.raises(ValueError, match="NaN or Inf"):
        parallel.ilu0(A).solve(B)
