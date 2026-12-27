# SPDX-License-Identifier: LGPL-2.1-only
"""Interval solvers never gather row-operator bases or final vectors."""

import numpy as np
import pytest
import scipy.sparse as sp

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator

pytest.importorskip("mpi4py")
from mpi4py import MPI


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI", "RLanN", "RLanR"])
def test_local_generalized_interval(method, monkeypatch):
    comm = MPI.COMM_WORLD
    nloc = 15 if comm.size == 1 else (0 if not comm.rank else 15 // (comm.size - 1))
    layout = RowLayout.from_local_size(nloc)
    w = np.arange(layout.n, dtype=float)
    w[8] = 7                # double eigenvalue, with both interval ends attained
    d = np.linspace(.5, 2., layout.n)
    a, m = layout.local(w * d), layout.local(d)
    A = RowOperator(layout, lambda x: a * x)
    M = RowOperator(layout, lambda x: m * x)
    kwargs = {}
    if method.startswith("R"):
        work = np.empty(layout.nloc, complex)
        kwargs["solve_shift"] = lambda z, b: np.divide(b, a - z * m, out=work)
        if method == "RLanR":
            kwargs.update(rational="ls", pole_rule="gauss", num_poles=2, pole_pow=1)

    def forbidden(*args):
        raise AssertionError("full row gather")

    with monkeypatch.context() as mp:
        mp.setattr(RowLayout, "gather", forbidden)
        mp.setattr(RowLayout, "allgather", forbidden)
        out = eigen.mpi.solve(A, (5., 9.), M=M, method=method, nslices=2, dos="lanczos",
                              dos_deg=12, dos_nvec=4, v0=np.ones(layout.nloc), seed=2,
                              bsolve=lambda x: x / m, bsqrt=lambda x: x / np.sqrt(m),
                              refinement="ritz", tol=1e-8, filter_deg=8, **kwargs)
    assert out.nconv == 5 and out.converged
    assert out.local_eigenvectors.shape == (layout.nloc, 5)
    assert out.info["seed"] == 2 and out.info["ecount_stderr"] > 0
    assert out.info["refinement"]["status"] == "applied"
    if method.startswith("R"):
        shifts = out.info["shift_solver"]
        assert shifts["application"] == "collective"
        assert len(shifts["shifts"]) == 2 * kwargs.get("num_poles", 1)
        assert max(r["max_relative_residual"] for r in shifts["shifts"]) < 1e-12
    np.testing.assert_allclose(out.eigenvalues, w[5:10], atol=1e-9)
    V = out.gather_vectors()
    if not comm.rank:
        R = (w * d)[:, None] * V - (d[:, None] * V) * out.eigenvalues
        np.testing.assert_allclose(np.linalg.norm(R, axis=0), out.residuals, atol=1e-13)
        assert out.residuals.max() < 1e-8
        np.testing.assert_allclose(V.T @ (d[:, None] * V), np.eye(5), atol=1e-10)


def test_row_interval_empty_and_omitted():
    layout = RowLayout.from_global_size(2)
    w = layout.local(np.array([0., 1.]))
    A = RowOperator(layout, lambda x: w * x)
    out = eigen.mpi.evsl(A, a=2., b=3., refinement="check")
    assert out.converged and not len(out)
    assert out.local_eigenvectors.shape == (layout.nloc, 0)
    assert out.info["refinement"]["status"] == "empty"
    r = eigen.mpi.evsl(A, a=-1., b=0., nslices=2, dos_deg=2, dos_nvec=2, filter_deg=8,
                       eigvecs=False)
    assert r.local_eigenvectors is None
    np.testing.assert_allclose(r.eigenvalues, [0.], atol=1e-12)


def test_explicit_root_v0_and_mass_callbacks():
    comm = MPI.COMM_WORLD
    d = np.linspace(.7, 1.2, 10)
    A = M = v0 = bsolve = bsqrt = None
    if not comm.rank:
        A = sp.diags(np.arange(10.) * d)
        M = sp.diags(d)
        v0 = np.ones(10)
        bsolve, bsqrt = lambda x: x / d, lambda x: x / np.sqrt(d)
    out = eigen.mpi.solve(A, (2., 5.), method="RLanN", M=M, v0=v0, bsolve=bsolve,
                          bsqrt=bsqrt, dos_deg=10, dos_nvec=2)
    np.testing.assert_allclose(out.eigenvalues, [2., 3., 4., 5.])
    assert out.eigenvectors.shape == (10, 4)
    assert out.info["shift_solver"]["application"] == "root"
    assert out.info["shift_solver"]["shifts"][0]["factorizations"] == 1


def test_collective_validation_and_inner_errors():
    layout = RowLayout.from_global_size(10)
    w = layout.local(np.arange(10.))
    A = RowOperator(layout, lambda x: w * x)
    with pytest.raises(ValueError, match="interval"):
        eigen.mpi.solve(A, (1, 3) if layout.rank else (2, 1))
    with pytest.raises(ValueError, match="v0"):
        eigen.mpi.evsl(A, v0=np.zeros(layout.nloc))
    with pytest.raises(ValueError, match="solve_shift"):
        eigen.mpi.evsl(A, method="RLanN")
    with pytest.raises(ValueError, match="residual"):
        eigen.mpi.evsl(A, a=1., b=3., method="RLanN", solve_shift=lambda z, b: b,
                       dos_deg=5, dos_nvec=1)
    with pytest.raises(ValueError, match="shape"):
        eigen.mpi.evsl(A, a=1., b=3., method="RLanR", dos_deg=5, dos_nvec=1,
                       solve_shift=lambda z, b: b if layout.rank else b[:-1])
    if layout.size > 1:
        with pytest.raises(ValueError, match="agree"):
            eigen.mpi.evsl(A, nslices=layout.rank + 1)
