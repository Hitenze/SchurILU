import numpy as np
import pytest
from scipy import linalg
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import aslinearoperator, splu

import schurilu as si
from schurilu.utils import fd3d

BACKENDS = ["python", "cpp"] if si.backend.compiled_available() else ["python"]


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("modified", [False, True])
@pytest.mark.parametrize("method, options", [
    (si.ilu0, {}), (si.iluk, {"lfil": 2}), (si.ilut, {"droptol": 1e-3, "lfil": 20})])
def test_factors_have_sorted_rows(name, modified, method, options):
    A = fd3d(7, 6, 5, .1)
    r = method(A, nB=130, modified=modified, backend=name, **options)
    for block in (r.L, r.U, r.E, r.F, r.S):
        # Rebuild the matrix, since SciPy may have cached the answer.
        rows = csr_matrix((block.data, block.indices, block.indptr), shape=block.shape)
        assert rows.has_canonical_format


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
        solvers += [solvers[1].solve, aslinearoperator(linalg.inv(f.S.toarray()))]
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
    z = linalg.solve(L, b[:20])
    r = b[20:] - f.E @ z
    diagonal = f.S.diagonal()
    for solve in (lambda v: v / diagonal, lambda v: linalg.solve(f.S.toarray(), v)):
        y = solve(r)
        expected = np.r_[linalg.solve(U, z - f.F @ y), y]
        np.testing.assert_allclose(f.with_schur_solver(solve)(b), expected)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("first", [lambda x: x, si.ilu0(np.eye(1)), si.ilu0(np.eye(1)).solve])
def test_new_schur_solver(name, first):
    T = si.ilu0(np.eye(2), nB=1, backend=name).with_schur_solver(first)
    np.testing.assert_array_equal(T.solve(np.ones(2)), [1, 1])
    for solver, factor in ((lambda x: 2 * x, 2), (si.ilu0(np.eye(1) / 4), 4), (si.ilu0(np.eye(1) / 8).solve, 8)):
        T.schur_solver = solver
        np.testing.assert_array_equal(T.solve(np.ones(2)), [1, factor])
        np.testing.assert_array_equal(T.solve(np.ones((2, 2))), [[1, 1], [factor, factor]])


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
def test_real_interior_complex_interface(name):
    f = si.ilu0(np.array([[2., 1.], [1., 3.]]), nB=1, backend=name)
    lu = splu(csr_matrix([[1 + 2j]]).tocsc())
    for solver in (lu, lu.solve):
        M = f.with_schur_solver(solver)
        assert M.dtype == np.complex128
        np.testing.assert_allclose(M(np.ones(2)), [.45 + .1j, .1 - .2j])
    with pytest.raises(TypeError, match="complex"):
        f.with_schur_solver(lambda v: 1j * v)(np.ones(2))


def test_schur_solver_derived_from_an_array():
    class Solver(np.ndarray):
        def solve(self, b):
            return self @ b

    F = si.ilu0(np.eye(3), nB=1)
    M = F.with_schur_solver((2 * np.eye(2)).view(Solver))
    np.testing.assert_array_equal(M.solve(np.ones(3)), [1, 2, 2])
