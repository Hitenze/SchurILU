import numpy as np
import pytest
from scipy.sparse.linalg import splu

import schurilu as si
from schurilu.utils import fd3d


@pytest.mark.parametrize("build", [si.ilu0, si.iluk, si.ilut, si.ilutp, si.iluc, si.superlu,
                                   si.fsai0, si.arms, si.GeMSLR])
def test_diagonal_storage(build):
    A = np.diag(np.arange(1., 9.))
    M = build(A, rank_k=0, p=np.arange(8), lev_ptr=[0, 5, 8]) if build is si.GeMSLR else build(A)
    assert si.factor_nnz(M) == 8


def test_partial_storage():
    A = fd3d(4, 4, 1)
    f = si.ilu0(A, nB=12)
    assert f.nnz == A.nnz - 12
    assert si.factor_nnz(f) == A.nnz
    lu = splu(f.S.tocsc())
    M = f.with_schur_solver(lu)
    entries = A.nnz - f.S.nnz + lu.L.nnz + lu.U.nnz - 4
    assert si.factor_nnz(M) == entries
    with pytest.raises(TypeError, match="unknown"):
        si.factor_nnz(f.with_schur_solver(lambda x: x))


def test_gemslr_counts_pivots_and_couplings():
    A = fd3d(4, 4, 1)
    M = si.GeMSLR(A, p=np.arange(16), lev_ptr=[0, 12, 16], ilu_type="iluk", level_k=0, rank_k=2)
    assert M.nnz_lowrank == 4 * 2 + 2 * 2
    assert si.factor_nnz(M) == A.nnz + 12
    assert M.fill_factor() == si.factor_nnz(M) / A.nnz


@pytest.mark.parametrize("last", ["ilut", "superlu"])
def test_armsc_last_pivots(last):
    A = fd3d(5)
    M = si.arms(A, variant="armsc", nlev=0, last=last, droptol_last=0)
    assert si.factor_nnz(M) == A.nnz


def test_gemslr_counts_a_two_level_solver_like_its_factors():
    A = fd3d(6, 6)
    full = dict(droptol=0.0, lfil=36)

    def two_level(B):
        M = si.ilut(B, nB=30, **full)
        return M.with_schur_solver(si.ilut(M.S, **full))

    one, two = (si.GeMSLR(A, p=np.arange(36), lev_ptr=[0, 36], last_method=method)
                for method in (lambda B: si.ilut(B, **full), two_level))
    assert one.nnz_ilu == two.nnz_ilu == si.factor_nnz(two) - 36


def test_gemslr_takes_nnz_of_a_solver_before_its_factor():
    class Solver:
        nnz = 2

        def solve(self, b):
            return b

        @property
        def factor(self):
            raise ValueError("unused")

    M = si.GeMSLR(np.eye(2), p=[0, 1], lev_ptr=[0, 2], last_method=lambda B: Solver())
    assert M.nnz_ilu == 2


@pytest.mark.parametrize("form", ["csr", "csc"])
@pytest.mark.parametrize("build", [si.ilu0, si.iluk, si.ilut, si.ilutp, si.iluc, si.superlu,
                                   si.fsai0, si.arms, si.GeMSLR])
def test_unused_storage_can_hold_nan(build, form):
    A = fd3d(4, 4).asformat(form)
    # The constructor drops unused entries.
    M = type(A)((np.append(A.data, np.nan), np.append(A.indices, A.indices[:1]),
                 A.indptr + (np.arange(17) == 16)), shape=A.shape)
    M.indptr[-1] -= 1
    b = np.arange(1.0, 17)
    options = dict(nlev=2, k=2) if build is si.GeMSLR else {}
    np.testing.assert_array_equal(build(M, **options).solve(b), build(A, **options).solve(b))
