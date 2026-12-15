"""Native iterative solvers and callback boundaries."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator

import schurilu as si
from schurilu.utils import fd3d

pytestmark = pytest.mark.skipif(not si.backend.compiled_available(), reason="requires C++")


@pytest.mark.parametrize("solver", [si.fgmres, si.fgmrez, si.pcg])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_krylov_with_native_factors(monkeypatch, solver, dtype):
    n = 101
    A = diags([np.full(n, 4.), np.ones(n-1), np.ones(n-1)], [0, -1, 1], format="csr").astype(dtype)
    if np.iscomplexobj(A):
        A += diags([np.full(n-1, .5j), np.full(n-1, -.5j)], [-1, 1], dtype=dtype)
    with si.use_backend("cpp"):
        M = si.ilu0(A)
        monkeypatch.setattr(M, "solve", lambda _: pytest.fail("entered a Python solve"))
        b = np.linspace(-1, 2, n).astype(dtype)
        rtol = 2e-6 if np.finfo(dtype).eps > 1e-10 else 2e-13
        history = []
        x, status = solver(A, b, M=M, tol=rtol, maxiter=1, callback=history.append)
        assert status == 0 and len(history) == 1
        wide = A.astype(np.result_type(x.dtype, np.float64))
        assert np.linalg.norm(b - wide @ x) <= rtol * np.linalg.norm(b)
        np.testing.assert_allclose(si.planczos(A, b, M=M, m=4), 1, atol=rtol)


@pytest.mark.parametrize("solver", [si.fgmres, si.fgmrez, si.pcg])
def test_native_callbacks(solver):
    A = fd3d(5, 5, 1)
    b = np.arange(25) + 1.
    vectors, history = [], []

    def matvec(v):
        vectors.append(v)
        return (A @ v)[:, None]

    def monitor(r):
        history.append(r)
        if len(history) == 1:
            with si.use_backend("python"):
                np.testing.assert_allclose(si.ilu0(np.eye(2)).solve([1., 2.]), [1., 2.])

    with si.use_backend("cpp"):
        x, info = solver(matvec, b, M=LinearOperator(A.shape, lambda x: x / 4),
                         tol=1e-9, callback=monitor)
    assert info == 0
    assert np.linalg.norm(A @ x - b) <= 1e-9 * np.linalg.norm(b)
    np.testing.assert_allclose(vectors[-1], x)
    np.testing.assert_array_equal(vectors[0], np.zeros_like(x))
    np.testing.assert_allclose(history[-1], np.linalg.norm(A @ x - b), atol=1e-13)


def test_flexible_native_preconditioning():
    A = fd3d(7, 7, 1)
    b = np.linspace(0, 1, A.shape[0])
    states = []
    with si.use_backend("cpp"):
        factors = [si.ilu0(A), si.ilut(A, lfil=10)]

        def inverse(x):
            states.append(x)
            return factors[len(states) % 2](x)

        r = []
        x, info = si.fgmres(A, b, M=inverse, tol=1e-10, restart=3, callback=r.append)
        assert info == 0 and len(r) == len(states) > 3
        assert np.linalg.norm(b - A @ x) <= 1e-10 * np.linalg.norm(b)


def test_callback_errors_propagate():
    def fail(_):
        raise RuntimeError("stopped by caller")

    with si.use_backend("cpp"):
        for arg in ("M", "callback"):
            with pytest.raises(RuntimeError, match="stopped by caller"):
                si.fgmres(np.eye(4), np.ones(4), **{arg: fail})
        with pytest.raises(ValueError, match="shape"):
            si.pcg(lambda v: v[:-1], np.ones(4))
        with pytest.raises(ValueError, match="permutation"):
            si.backend._core.apply(("permute", None, np.zeros(4, np.int64), ("identity",)), np.ones(4))
        with pytest.raises(ValueError, match="column"):
            A = csr_matrix(np.eye(4))
            A.indices[0] = 4
            si.fgmres(A, np.ones(4))
