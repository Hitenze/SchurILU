"""Input contracts and Krylov regressions from integration."""
import numpy as np
import pytest
import scipy.sparse as sp
from schurilu import ilu0, iluk, ilut, pcg, fgmres, superlu
from schurilu.utils import fd3d, rlap2d

@pytest.mark.parametrize("factor", [ilu0, iluk, ilut])
@pytest.mark.parametrize("shape", [(10, 2), (15,), (1, 10), (10, 1, 1)])
def test_ilu_solve_rejects_wrong_shape(factor, shape):
    with pytest.raises(ValueError, match="shape"):
        factor(fd3d(10, 1, 1)).solve(np.ones(shape))


@pytest.mark.parametrize("factor", [ilu0, iluk, ilut])
def test_ilu_solve_column_vector(factor):
    res = factor(fd3d(10, 1, 1))
    np.testing.assert_array_equal(res.solve(np.ones((10, 1))), res.solve(np.ones(10)))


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
