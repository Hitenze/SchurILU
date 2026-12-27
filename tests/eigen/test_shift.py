# SPDX-License-Identifier: LGPL-2.1-only
"""Real products with conjugate-paired rational filters and checked complex shifts."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen
from schurilu.eigen._evsl._operators import OperatorPencil
from schurilu.eigen._shift import ShiftSolver


@pytest.mark.parametrize("method", ["RLanN", "RLanR"])
@pytest.mark.parametrize("kind", ["power", "ls"])
@pytest.mark.parametrize("generalized", [False, True])
def test_complex_poles_and_repeated_roots(method, kind, generalized, monkeypatch):
    n = 20
    d = np.linspace(1., 3., n) if generalized else np.ones(n)
    w = np.arange(1., n + 1)
    w[6] = w[5]
    a = d * w
    opts = dict(method=method, nslices=2, rational=kind, pole_rule="gauss", num_poles=2,
                pole_pow=2, dos_deg=15, dos_nvec=2, shift_tol=1e-10)
    direct = eigen.solve(sp.diags(a), (4., 8.), M=sp.diags(d) if generalized else None, **opts)
    assert all(s["factorizations"] == 1 and s["solves"] > 1
               for s in direct.info["shift_solver"]["shifts"])

    def forbid_assembly(*args):
        pytest.fail("a small operator was assembled for spectral bounds")

    monkeypatch.setattr(OperatorPencil, "dense", forbid_assembly)
    work = np.empty(n, dtype=complex)
    shifts = []

    def solve(z, b):
        assert z.imag > 0
        shifts.append(z)
        # Overwrite input and reuse the same buffer for every shift.
        b /= a - z * d
        work[:] = b
        return work

    def operator(diag):
        def mul(x):
            assert not np.iscomplexobj(x)
            return diag * x.ravel()

        return LinearOperator((n, n), matvec=mul, dtype=float)

    if generalized:
        opts.update(bsolve=lambda x: x / d, bsqrt=lambda x: x / np.sqrt(d))
    r = eigen.solve(operator(a), (4., 8.), M=operator(d) if generalized else None,
                    solve_shift=solve, **opts)
    np.testing.assert_allclose(r.eigenvalues, w[3:8], atol=1e-10)
    np.testing.assert_allclose(r.eigenvalues, direct.eigenvalues, atol=1e-10)
    assert max(r.residuals) < 1e-10
    records = r.info["shift_solver"]["shifts"]
    assert len(records) == 4
    assert sum(s["solves"] for s in records) == len(shifts)
    assert all(s["factorizations"] == 0 and s["max_relative_residual"] < 1e-10
               for s in records)


@pytest.mark.parametrize("solve,msg", [(lambda z, b: np.zeros_like(b), "residual"),
                                        (lambda z, b: np.ones(7), "shape"),
                                        (lambda z, b: b * np.nan, "finite")])
def test_bad_shift_results(solve, msg):
    with pytest.raises(ValueError, match=msg):
        eigen.solve(sp.diags(np.arange(8.)), (2., 5.), method="RLanN", solve_shift=solve,
                    dos_deg=8, dos_nvec=2)


def test_reject_invalid_options_and_check_block_rhs_by_column():
    A = sp.diags(np.arange(8.))
    with pytest.raises(ValueError, match="rational"):
        eigen.solve(A, (2., 3.), shift_tol=1e-8)
    with pytest.raises(TypeError, match="solve_shift"):
        eigen.solve(A, (2., 3.), method="RLanN", solve_shift=True)
    solver = ShiftSolver(A, None, None, 1e-12)
    B = np.column_stack([np.arange(8.), np.zeros(8)])
    X = solver.solve(3 + 1j, B)
    np.testing.assert_allclose(A @ X - (3 + 1j) * X, B, atol=1e-12)
    solver.prepare(np.array([5j]))
    assert not solver._factors
    with pytest.raises(ValueError, match="factor"):
        solver.solve(3., B)
