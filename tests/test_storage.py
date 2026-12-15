"""Factor entries include each pivot once and exclude data used only at setup."""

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
    assert si.factor_nnz(M) == A.nnz + M.nnz_lowrank
    assert M.fill_factor() == si.factor_nnz(M) / A.nnz


@pytest.mark.parametrize("last", ["ilut", "superlu"])
def test_armsc_last_pivots(last):
    A = fd3d(5)
    M = si.arms(A, variant="armsc", nlev=0, last=last, droptol_last=0)
    assert si.factor_nnz(M) == A.nnz
