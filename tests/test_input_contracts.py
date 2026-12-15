"""Argument validation, right-hand side shapes and Krylov solver status codes."""

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import GeMSLR, fgmres, fsai0, ilu0, iluc, iluk, ilut, ilutp, pcg, superlu
from schurilu.utils import fd3d, rlap2d


@pytest.mark.parametrize("nB", [-1, 11, True, 2.5, "3"])
@pytest.mark.parametrize("factor", [ilu0, iluk, ilut])
def test_nB_rejected(factor, nB):
    with pytest.raises((ValueError, TypeError)):
        factor(fd3d(10, 1, 1), nB=nB)


@pytest.mark.parametrize("lfil", [-1, 1.5, [], [1, 2, 3, 4], None, True, [1, -1, 1]])
def test_iluk_lfil_rejected(lfil):
    with pytest.raises((ValueError, TypeError)):
        iluk(fd3d(10, 1, 1), lfil=lfil)


@pytest.mark.parametrize("kwargs", [
    {"lfil": -1}, {"lfil": 2.5}, {"droptol": -1.0}, {"droptol": np.nan},
    {"droptol": np.inf}, {"droptol": [1e-3, np.nan]},
])
def test_ilut_parameters_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        ilut(fd3d(10, 1, 1), **kwargs)


def test_valid_three_part_parameters_still_accepted():
    A = fd3d(10, 1, 1)
    iluk(A, lfil=0)
    iluk(A, lfil=[2, 0, 2], nB=5)
    iluk(A, lfil=np.array([1, 1]), nB=5)
    ilut(A, droptol=0.0, lfil=0)
    ilut(A, droptol=(1e-2, 1e-3, 1e-4), lfil=[3, 3, 3], nB=5)


@pytest.mark.parametrize("factor", [ilu0, iluk, ilut])
@pytest.mark.parametrize("shape", [(10, 2), (15,), (1, 10), (10, 1, 1)])
def test_ilu_solve_rejects_wrong_shape(factor, shape):
    with pytest.raises(ValueError, match="shape"):
        factor(fd3d(10, 1, 1)).solve(np.ones(shape))


@pytest.mark.parametrize("factor", [ilu0, iluk, ilut])
def test_ilu_solve_column_vector(factor):
    res = factor(fd3d(10, 1, 1))
    np.testing.assert_array_equal(res.solve(np.ones((10, 1))), res.solve(np.ones(10)))


def test_fsai_solve_rejects_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        fsai0(fd3d(10, 1, 1)).solve(np.ones((10, 2)))


def test_gemslr_solve_rejects_wrong_shape():
    pre = GeMSLR(fd3d(16, 16, 1), nlev=2, k=4, rank_k=2)
    with pytest.raises(ValueError, match="shape"):
        pre.solve(np.ones(pre.n + 5))
    with pytest.raises(ValueError, match="shape"):
        pre.solve(np.ones((pre.n, 2)))


def test_gemslr_rejects_nonsquare():
    with pytest.raises(ValueError, match="square"):
        GeMSLR(sp.random(10, 12, density=0.3, random_state=0, format="csr"))


def test_gemslr_empty_matrix():
    pre = GeMSLR(sp.csr_matrix((0, 0)))
    assert pre.solve(np.zeros(0)).shape == (0,)
    assert pre.fill_factor() == 0.0


@pytest.mark.parametrize("name", ["ILUT", "IluK", "iluk", "ilut"])
def test_gemslr_ilu_type_case_insensitive(name):
    pre = GeMSLR(fd3d(12, 12, 1), nlev=2, k=4, rank_k=1, ilu_type=name)
    assert pre.ilu_type == name.lower()


def test_gemslr_ilu_type_typo_rejected():
    with pytest.raises(ValueError, match="ilu_type"):
        GeMSLR(fd3d(12, 12, 1), ilu_type="ilu0")


@pytest.mark.parametrize("kwargs", [
    {"theta": np.nan}, {"theta": 1}, {"arnoldi_maxiter": 0},
    {"arnoldi_maxiter": -1}, {"arnoldi_maxits": 0}, {"arnoldi_tol": -1.0},
    {"rank_k": -1}, {"rank_k": 1.5}, {"droptol": np.nan}, {"lfil": -1},
    {"level_k": -1},
])
def test_gemslr_bad_scalars_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        GeMSLR(fd3d(12, 12, 1), nlev=2, k=4, **kwargs)


@pytest.mark.parametrize("p, lev_ptr", [
    ([0, 1, 1, 3], [0, 2, 4]),          # not a permutation
    ([0, 1, 2], [0, 2, 4]),             # wrong length
    ([0, 1, 2, 3], [0, 3, 2, 4]),       # decreasing
    ([0, 1, 2, 3], [1, 2, 4]),          # does not start at 0
    ([0, 1, 2, 3], [0, 2, 3]),          # does not end at n
    ([0, 1, 2, 3], [0, 4]),             # valid single level
    ([0.0, 1.0, 2.0, 3.0], [0, 2, 4]),  # not integer
])
def test_gemslr_partition_checked(p, lev_ptr):
    A = fd3d(4, 1, 1)
    if lev_ptr == [0, 4]:
        GeMSLR(A, p=p, lev_ptr=lev_ptr, rank_k=1)
        return
    with pytest.raises((ValueError, TypeError)):
        GeMSLR(A, p=p, lev_ptr=lev_ptr, rank_k=1)


def test_fgmres_complex_operator_in_real_solver_raises():
    A = sp.eye(10, format="csr")
    with pytest.raises(TypeError, match="fgmrez"):
        fgmres(lambda v: (1 + 1j) * v, np.ones(10), tol=1e-8, maxiter=10)
    with pytest.raises(TypeError, match="fgmrez"):
        fgmres(A, np.ones(10), M=lambda v: 1j * v, tol=1e-8, maxiter=10)


def test_pcg_breakdown_has_negative_info():
    A = sp.diags([1.0, -1.0, 2.0, -3.0]).tocsr()   # indefinite
    x, info = pcg(A, np.array([1.0, 1.0, 0.0, 0.0]), tol=1e-12, maxiter=50)
    assert info < 0


def test_pcg_nonconvergence_still_positive():
    A = fd3d(30, 30, 1)
    _, info = pcg(A, np.ones(900), tol=1e-14, maxiter=3)
    assert info > 0


@pytest.mark.parametrize("eps", [0.0, -1.0, np.nan])
def test_rlap2d_rejects_nonpositive_epsilon(eps):
    with pytest.raises(ValueError, match="epsilon"):
        rlap2d(4, 4, epsilon=eps, theta=0.3)


@pytest.mark.parametrize("kwargs", [{"droptol": np.nan}, {"droptol": -1e-4},
                                    {"fill_factor": np.nan}, {"fill_factor": 0.5}, {"fill_factor": np.inf}])
def test_superlu_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        superlu(fd3d(8, 8, 1), ordering="natural", **kwargs)


def test_superlu_solve_shape_checked():
    res = superlu(fd3d(8, 8, 1), ordering="natural", droptol=None)
    with pytest.raises(ValueError, match="shape"):
        res.solve(np.float64(1.0))
    with pytest.raises(ValueError, match="shape"):
        res.solve(np.ones(65))
    assert res.solve(np.ones((64, 2))).shape == (64, 2)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_superlu_nonfinite_matrix(value):
    with pytest.raises(ValueError, match="NaN or Inf"):
        superlu(sp.diags([1., value, 3.]))


def test_superlu_structurally_singular():
    with pytest.raises(RuntimeError, match="singular"):
        superlu(sp.csr_matrix([[1j, 1], [0, 0]]), ordering="natural")


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("droptol", [0, 1.e-3])
def test_structural_rank_before_superlu(monkeypatch, dtype, droptol):
    import importlib
    module = importlib.import_module("schurilu.preconditioners.superlu")
    # No empty rows or columns, yet the first two rows share a single column.
    matrix = sp.csc_matrix([[1, 0, 0], [2, 0, 0], [0, 1, 1]], dtype=dtype)
    for name in ("spilu", "splu"):
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail("native call"))
    with pytest.raises(RuntimeError, match="structural rank"):
        superlu(matrix, ordering="natural", droptol=droptol)


@pytest.mark.parametrize("factor", [ilu0, iluk, ilut, iluc, ilutp])
def test_ilu_rejects_complex_to_real_cast(factor):
    with pytest.raises(ValueError, match="complex"):
        factor(np.array([[2. + 1j]]), dtype=np.float64)


@pytest.mark.parametrize("factor", [ilu0, iluk, ilut, ilutp])
def test_ilu_checks_values_after_cast(factor):
    with pytest.raises(ValueError, match="Inf"):
        factor([[1e100]], dtype=np.float32)
