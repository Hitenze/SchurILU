"""Changing the Schur solver must not change the interior elimination."""

import asyncio

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import aslinearoperator, splu

import schurilu as si
from schurilu.utils import fd3d

BACKENDS = ["python", "cpp"] if si.backend.compiled_available() else ["python"]


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("k", [0, 1, 5, 11])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_exact_two_level(name, k, dtype):
    rng = np.random.default_rng(419)
    n = 12
    A = rng.standard_normal((n, n)).astype(dtype)
    if np.iscomplexobj(A):
        A += 1j * rng.standard_normal((n, n))
    A += 20 * np.eye(n)
    p, q = rng.permutation(n), rng.permutation(n)
    b = rng.standard_normal(n).astype(dtype)
    with si.use_backend(name):
        f = si.ilut(csr_matrix(A), nB=k, droptol=0, lfil=n)
        solvers = [si.iluc(f.S, droptol=0, lfil=n), splu(f.S.tocsc())]
        solvers += [solvers[1].solve, aslinearoperator(np.linalg.inv(f.S.toarray()))]
    original = A[np.argsort(p)][:, np.argsort(q)]
    tol = 1e-5 if np.finfo(dtype).eps > 1e-10 else 1e-12
    for solver in solvers:
        M = f.with_schur_solver(solver, p=p, q=q)
        assert M.factors is f and M.backend == name
        x = M.solve(b[:, None])
        np.testing.assert_allclose(original @ x, b, rtol=tol, atol=tol)
        np.testing.assert_allclose(M.to_linear_operator() @ b, x, atol=tol)
        calls = []
        with si.use_backend(name):
            x, info = si.fgmres(original, b, M=M, tol=tol, callback=calls.append)
        assert info == 0 and len(calls) == 1
        assert np.linalg.norm(original @ x - b) <= tol * np.linalg.norm(b)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("factor", [si.ilu0, si.ilut, si.iluk])
@pytest.mark.parametrize("modified", [False, True])
def test_fixed_factors(name, factor, modified):
    A = fd3d(5, 5, 1).astype(float)
    with si.use_backend(name):
        f = factor(A, nB=20, modified=modified)
    b = np.arange(25) + 1j
    L, U = (a.toarray() for a in f.to_complete())
    z = np.linalg.solve(L, b[:20])
    r = b[20:] - f.E @ z
    diagonal = f.S.diagonal()
    for solve in (lambda v: v / diagonal, lambda v: np.linalg.solve(f.S.toarray(), v)):
        y = solve(r)
        expected = np.r_[np.linalg.solve(U, z - f.F @ y), y]
        np.testing.assert_allclose(f.with_schur_solver(solve)(b), expected)


@pytest.mark.parametrize("name", BACKENDS)
def test_invalid_schur_solvers(name):
    with si.use_backend(name):
        f = si.ilu0(np.eye(4), nB=2)
        with pytest.raises(ValueError, match="partial"):
            si.ilu0(np.eye(4)).with_schur_solver(lambda x: x)
    with pytest.raises(ValueError, match="shape"):
        f.with_schur_solver(np.eye(3))
    with pytest.raises(TypeError):
        f.with_schur_solver(1)
    for p in ([0, 1, 2, 2], [0.5, 1, 2, 3], [-1, 0, 1, 2], [0, 1]):
        with pytest.raises(ValueError):
            f.with_schur_solver(np.eye(2), p=p)
    for apply in (lambda x: x[:1], lambda x: x * np.nan):
        with pytest.raises(ValueError):
            f.with_schur_solver(apply)(np.ones(4))


@pytest.mark.parametrize("name", BACKENDS)
def test_factor_backend_and_mutation(name):
    A = np.array([[3., 1.], [1., 3.]], np.float32)
    with si.use_backend(name):
        M = si.ilu0(A)
    assert M.backend == name
    b = np.array([1., 2.])
    M(b)
    M.D[0] *= 2
    M.L.data[0] += 1
    M.U.data = M.U.data / 2
    L, U = M.to_complete()
    np.testing.assert_allclose(L @ (U @ M(b)), b, rtol=2e-6)


@pytest.mark.skipif(not si.backend.compiled_available(), reason="requires two backends")
def test_backend_is_task_local():
    async def check(name):
        with si.use_backend(name):
            await asyncio.sleep(0)
            assert si.get_backend() == name
            with si.use_backend("auto"):
                assert si.get_backend() == "cpp"
            assert si.get_backend() == name

    async def tasks():
        await asyncio.gather(check("cpp"), check("python"))

    before = si.get_backend()
    asyncio.run(tasks())
    assert si.get_backend() == before
