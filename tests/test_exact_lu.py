"""With no dropping, every ILU kernel must give the exact LU (no pivoting)."""

import numpy as np
import pytest
from scipy import sparse

from schurilu import backend, ilu0, iluc, iluk, ilut
from schurilu.utils import fd3d

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


def _lu(A):
    """Dense LU without pivoting and its symbolic fill pattern."""
    A = np.array(A)
    n = A.shape[0]
    L = np.eye(n, dtype=A.dtype)
    U = A.copy()
    P = A != 0
    for k in range(n):
        L[k + 1:, k] = U[k + 1:, k] / U[k, k]
        U[k + 1:, k:] -= np.outer(L[k + 1:, k], U[k, k:])
        U[k + 1:, k] = 0
        P[k + 1:, k + 1:] |= np.outer(P[k + 1:, k], P[k, k + 1:])
    return L, U, P


def _matrices():
    rng = np.random.default_rng(3)
    k = 6
    T = sparse.diags([-1.3, 2.0, -0.7], [-1, 0, 1], shape=(k, k))
    I = sparse.identity(k)
    R = sparse.random(40, 40, 0.1, random_state=1)
    R.data = rng.standard_normal(R.nnz)
    S = sparse.random(40, 40, 0.06, random_state=2)
    S.data = rng.standard_normal(S.nnz)
    H = fd3d(6, 6, 1).astype(complex) - (1.5 - 0.1j) * sparse.identity(36)
    return {
        "lap2d": fd3d(6, 6, 1),
        "convdiff2d": sparse.kron(T, I) + sparse.kron(I, T),
        "nonsym": R + sparse.diags(4 + rng.random(40)),
        "indef": S + S.T + sparse.diags(rng.choice([-1.0, 1.0], 40) * (1 + rng.random(40))),
        "helmholtz": H,
    }


MATRICES = _matrices()

KERNELS = {
    "iluk": lambda A: iluk(A, lfil=A.shape[0]),
    "ilut": lambda A: ilut(A, droptol=0.0, lfil=A.shape[0]),
    "iluc": lambda A: iluc(A, droptol=0.0, drop="matlab", lfil=None),
    "iluc_itsol": lambda A: iluc(A, droptol=0.0, drop="itsol", lfil=None),
}


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("kernel", list(KERNELS))
@pytest.mark.parametrize("name", list(MATRICES))
def test_exact_lu(backend_name, kernel, name):
    A = sparse.csr_matrix(MATRICES[name])
    Ld, Ud, P = _lu(A.toarray())
    assert np.abs(np.diag(Ud)).min() > 1e-3 * np.abs(Ud).max()
    with backend.use_backend(backend_name):
        r = KERNELS[kernel](A)
    L, U = (M.toarray() for M in r.to_complete())
    scale = np.abs(Ud).max()
    np.testing.assert_allclose(L, Ld, rtol=0, atol=1e-11)
    np.testing.assert_allclose(U, Ud, rtol=0, atol=1e-11 * scale)
    pattern = np.zeros(P.shape, dtype=bool)
    for M in (r.L.tocoo(), r.U.tocoo()):
        pattern[M.row, M.col] = True
    np.fill_diagonal(pattern, True)
    np.fill_diagonal(P, True)
    if kernel == "iluc_itsol":  # the ITSOL rule also drops exact zeros
        assert not (pattern & ~P).any()
    else:
        assert np.array_equal(pattern, P)
    LU = L @ U
    assert np.abs(LU - A.toarray()).max() <= 1e-12 * np.abs(A).max() * A.shape[0]


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("kernel", ["iluk", "ilut"])
@pytest.mark.parametrize("name", list(MATRICES))
def test_exact_schur(backend_name, kernel, name):
    A = sparse.csr_matrix(MATRICES[name])
    n = A.shape[0]
    nB = n // 2
    Ad = A.toarray()
    S_ref = Ad[nB:, nB:] - Ad[nB:, :nB] @ np.linalg.solve(Ad[:nB, :nB], Ad[:nB, nB:])
    with backend.use_backend(backend_name):
        if kernel == "iluk":
            r = iluk(A, lfil=n, nB=nB)
        else:
            r = ilut(A, droptol=0.0, lfil=n, nB=nB)
    np.testing.assert_allclose(r.S.toarray(), S_ref, rtol=0, atol=1e-11 * np.abs(S_ref).max())


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_ilu0_exact_without_fill(backend_name):
    rng = np.random.default_rng(5)
    n = 30
    A = sparse.diags([rng.random(n - 1), 4 + rng.random(n), rng.random(n - 1)],
                     [-1, 0, 1]).tocsr()
    Ld, Ud, _ = _lu(A.toarray())
    with backend.use_backend(backend_name):
        L, U = (M.toarray() for M in ilu0(A).to_complete())
    np.testing.assert_allclose(L, Ld, rtol=0, atol=1e-13)
    np.testing.assert_allclose(U, Ud, rtol=0, atol=1e-13 * np.abs(Ud).max())
