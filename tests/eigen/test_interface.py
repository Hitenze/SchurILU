# SPDX-License-Identifier: LGPL-2.1-only
"""Integration with SchurILU, including the two different meanings of M."""

import sys

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

import schurilu as si


def test_interval_mass_matrix_and_linear_system_share_a_backend():
    A = sp.diags([2., 6., 12., 20.], format="csr")
    M = sp.diags([2., 3., 4., 5.], format="csr")
    with si.use_backend("python"):
        result = si.eigen.solve(A, (1.5, 3.5), M=M)
        assert isinstance(result, si.eigen.EigResult)
        assert result.info["backend"] == "python"
        w, v = result
        np.testing.assert_allclose(w, [2., 3.])
        np.testing.assert_allclose(v.T @ (M @ v), np.eye(2), atol=1e-12)
        np.testing.assert_allclose(A @ v - (M @ v) * w, 0., atol=1e-12)
        x, info = si.solve(A, np.ones(4), solver="pcg", M=si.ilu0(A))
        assert info == 0
        np.testing.assert_allclose(A @ x, np.ones(4))
        assert isinstance(si.planczos(A, np.ones(4), m=2), np.ndarray)


def test_closed_interval_with_schurcheb_and_inexact_backend(monkeypatch):
    A = sp.csr_matrix([[2., -1.], [-1., 2.]])
    used = []
    for name in ("ilutp", "fgmres"):
        original = getattr(si, name)

        def traced(*args, _original=original, **kwargs):
            used.append((_original.__name__, kwargs.get("backend")))
            return _original(*args, **kwargs)

        monkeypatch.setattr(si, name, traced)
    r = si.eigen.solve(A, (0., 1.), solver="schurcheb", neig=1, nnode=4,
                       partition=([0, 1], [0, 1]), backend="python",
                       interior_solver="ilu")
    np.testing.assert_allclose(r.eigenvalues, [1.])
    assert set(used) == {("ilutp", "python"), ("fgmres", "python")}


def test_callable_and_linear_operator():
    A = sp.diags(np.arange(1., 13.), format="csr")
    for op in (lambda x: A @ x, aslinearoperator(A)):
        r = si.eigen.solve(op, (2.5, 5.5), n=12, method="PLanR", eigvecs=False)
        assert r.eigenvectors is None
        np.testing.assert_allclose(r.eigenvalues, [3., 4., 5.])
        with pytest.raises(TypeError, match="explicit matrix"):
            si.eigen.solve(op, (2.5, 5.5), solver="schurcheb")


def test_extreme_ritz_values_and_vectors():
    a = np.arange(30.)
    r = si.eigen.trlan(lambda x: a * x, len(a), nev=3, m=8, which="LA")
    assert isinstance(r, si.eigen.TRLanResult) and r.converged
    np.testing.assert_allclose(r.eigenvalues, [29., 28., 27.])
    v = r.eigenvectors
    np.testing.assert_allclose(a[:, None] * v, v * r.eigenvalues, atol=1e-8)


@pytest.mark.parametrize("interval,options,error", [
    ((1., 0.), {}, ValueError),
    ((0., np.nan), {}, ValueError),
    ((0., 1., 2.), {}, TypeError),
    ((0., 1.), {"solver": "pcg"}, ValueError),
    ((0., 1.), {"solver": None}, TypeError),
    ((0., 1.), {"a": 1.}, TypeError),
    ((0., 1.), {"nonsense": 1}, TypeError),
])
def test_interval_validation(interval, options, error):
    with pytest.raises(error):
        si.eigen.solve(np.eye(3), interval, **options)


def test_optional_mpi_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    for solver in ("evsl", "schurcheb"):
        with pytest.raises(ImportError, match=r"schurilu\[distributed\]"):
            si.eigen.mpi.solve(np.eye(4), (0., 1.), solver=solver)
    with pytest.raises(AttributeError):
        getattr(si.eigen, "unknown")
    with pytest.raises(AttributeError):
        getattr(si, "unknown")
