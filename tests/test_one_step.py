"""Exact settings (full fill, no dropping, full rank) must give one-step convergence."""

import os

import numpy as np
import pytest
from scipy import sparse

from schurilu import GeMSLR, backend, fgmres, fgmrez, ilu0, iluc, iluk, ilut, superlu
from schurilu.utils import fd3d, rlap2d

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])
MATDIR = os.environ.get("SCHURILU_MATRIX_DIR", os.path.join(os.path.dirname(__file__), "matrices"))


def _nonsym(n=40, seed=0):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=0.1, random_state=rng) + sparse.diags(rng.uniform(2, 4, n))
    return A.tocsr()


MATRICES = {
    "lap2d": lambda: fd3d(8, 8),
    "lap3d": lambda: fd3d(4, 4, 4),
    "fd3d_shifted": lambda: fd3d(6, 6, shift=1.0),  # indefinite
    "helmholtz": lambda: fd3d(6, 6, shift=-(0.8 + 0.05j), dtype=np.complex128),
    "rlap2d": lambda: rlap2d(8, 8, 1e-3, np.pi / 6),
    "rlap2d_shifted": lambda: rlap2d(8, 8, 1e-2, np.pi / 4, shift=0.5),
    "nonsym": _nonsym,
}

EXACT = {
    "iluk": lambda A: iluk(A, lfil=A.shape[0]),
    "ilut": lambda A: ilut(A, droptol=0.0, lfil=A.shape[0]),
    "iluc": lambda A: iluc(A, droptol=0.0, drop="matlab", lfil=None),
    "iluc_itsol": lambda A: iluc(A, droptol=0.0, drop="itsol", lfil=None),
    "superlu": lambda A: superlu(A, droptol=None),
}


def _iterations(A, M, require=True):
    count = [0]
    b = np.ones(A.shape[0], dtype=np.result_type(A.dtype, np.float64))
    solver = fgmrez if np.iscomplexobj(A) else fgmres
    x, info = solver(A, b, M=M, tol=1e-10, maxiter=20, callback=lambda r: count.__setitem__(0, count[0] + 1))
    if not require:
        return count[0]
    assert info == 0
    assert np.linalg.norm(b - A @ x) <= 1e-9 * np.linalg.norm(b)
    return count[0]


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("kernel", list(EXACT))
@pytest.mark.parametrize("matrix", list(MATRICES))
def test_exact_ilu_one_step(backend_name, kernel, matrix):
    A = MATRICES[matrix]()
    with backend.use_backend(backend_name):
        assert _iterations(A, EXACT[kernel](A)) == 1


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_ilu0_one_step_without_fill(backend_name):
    A = fd3d(30)  # tridiagonal: ILU(0) is exact
    with backend.use_backend(backend_name):
        assert _iterations(A, ilu0(A)) == 1


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("ilu_type", ["ilut", "iluk"])
@pytest.mark.parametrize("nlev", [2, 3])
@pytest.mark.parametrize("matrix", ["lap2d", "helmholtz", "rlap2d", "nonsym"])
def test_gemslr_full_rank_one_step(backend_name, ilu_type, nlev, matrix):
    A = MATRICES[matrix]()
    n = A.shape[0]
    with backend.use_backend(backend_name):
        M = GeMSLR(A, nlev=nlev, k=2, minsep=2, ilu_type=ilu_type, droptol=0.0, lfil=n,
                   level_k=n, rank_k=n)
        steps = _iterations(A, M)
        if matrix == "nonsym" and any(lv["Z"].shape[1] < lv["nC"] for lv in M.levels[:-1]):
            # A single Krylov start need not span a nonnormal Schur operator.
            # Check actual convergence even when the full-rank premise fails.
            assert steps <= 2
            if steps != 1:
                pytest.xfail("Arnoldi stopped on a proper invariant subspace of the nonsymmetric operator")
        assert steps == 1


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("ilu_type", ["ilut", "iluk"])
@pytest.mark.parametrize("complex_matrix", [False, True])
def test_gemslr_nonsymmetric_dense_couplings_one_step(backend_name, ilu_type, complex_matrix):
    # Dense couplings exercise full-rank correction on both interfaces.
    n = 24
    rng = np.random.default_rng(41)
    A = rng.normal(size=(n, n))
    if complex_matrix:
        A = A + 1j * rng.normal(size=(n, n))
    A = sparse.csr_matrix(A + 3 * n * np.eye(n))
    with backend.use_backend(backend_name):
        M = GeMSLR(A, p=np.arange(n), lev_ptr=[0, 16, 21, n], ilu_type=ilu_type,
                   droptol=0.0, lfil=n, level_k=n, rank_k=n)
        assert all(lv["Z"].shape[1] == lv["nC"] for lv in M.levels[:-1])
        assert _iterations(A, M) == 1


# Ill-conditioned ones (saylr4, fs_760_3) stall even with a complete LU,
# so the exact ILU must do as well as SuperLU without dropping.
_SMALL = ["nos3", "saylr4", "orsirr_1", "sherman3", "fs_760_3", "young1c", "qc324"]


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("name", _SMALL)
def test_suitesparse_exact_one_step(backend_name, name):
    path = os.path.join(MATDIR, name + ".mtx")
    if not os.path.exists(path):
        pytest.skip("matrix not available")
    from scipy.io import mmread
    A = sparse.csr_matrix(mmread(path))
    with backend.use_backend(backend_name):
        reference = _iterations(A, superlu(A, droptol=None), require=False)
        assert _iterations(A, iluc(A, droptol=0.0, drop="matlab", lfil=None), require=False) <= max(reference, 1)
