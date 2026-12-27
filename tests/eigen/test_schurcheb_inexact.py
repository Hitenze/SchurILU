# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb with inexact (ILU / ILU-GMRES) interior solves."""

import io
import warnings

import numpy as np
import pytest

import schurilu.eigen as ae

from ._problems import fem_2d, laplacian, random_pencil, reference


def _case(name):
    if name == "lap3":
        A = laplacian(10, 10, 10)
        return A, None, ae.utils.laplacian_eigenvalues(10, 10, 10)
    A, M = fem_2d(30, 27) if name == "fem" else random_pencil(30, 30, 3)
    return A, M, reference(A, M)


def _gap(w, k):
    """Smallest count >= k whose next eigenvalue is distinct; b in that gap."""
    while w[k] - w[k - 1] <= 1e-8 * abs(w[k]):
        k += 1
    return k, 0.5 * (w[k - 1] + w[k])


@pytest.mark.parametrize("name", ["lap3", "fem", "rand"])
def test_ilu_gmres_matches_exact_lu(name):
    A, M, w = _case(name)
    k, b = _gap(w, 15)
    S = ae.SchurCheb(A, M, ndom=6)
    # With 6 subdomains the interior blocks have eigenvalues below b, and the
    # accuracy then depends on the partition; check_dd refines it until they don't.
    r0 = S.solve(0.0, b, k, nnode=6, check_dd=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r1 = S.solve(0.0, b, k, nnode=6, check_dd=True, interior_solver="ilu",
                     residual_tol=1e-3)
    np.testing.assert_allclose(r1.eigenvalues, r0.eigenvalues, rtol=1e-10)
    np.testing.assert_allclose(r1.eigenvalues, w[:k], rtol=1e-6)
    st = r1.info["interior"]
    assert (st["maxiter"], st["restart"]) == (500, 50)
    assert r1.info["interior_solver"] == "ilu" and r0.info["interior"] is None
    assert st["solves"] > 0 and st["iterations"] > 0 and st["failures"] == 0
    V = r1.eigenvectors
    MV = V if M is None else M @ V
    np.testing.assert_allclose(V.T @ MV, np.eye(k), atol=1e-8)
    # Within a repeated eigenvalue the basis is arbitrary, and with it the single
    # residuals; their root sum of squares is not.
    group = np.r_[0, np.cumsum(np.diff(w[:k]) > 1e-8 * w[k - 1])]
    res0, res1 = (np.sqrt(np.bincount(group, r.residuals ** 2)) for r in (r0, r1))
    np.testing.assert_allclose(res1, res0, rtol=1e-2, atol=1e-3 * res0.max())


def test_ilu_without_iterations_and_errors():
    A, M, w = _case("fem")
    b = 0.5 * (w[9] + w[10])
    r0 = ae.schurcheb(A, M, 0.0, b, neig=10, ndom=6, nnode=6, check_dd=True)
    r = ae.schurcheb(A, M, 0.0, b, neig=10, ndom=6, nnode=6, check_dd=True,
                     interior_solver="ilu", interior_tol=None, ilu_droptol=1e-6)
    assert r.info["interior"]["iterations"] == 0
    np.testing.assert_allclose(r.eigenvalues, r0.eigenvalues, rtol=1e-8)
    np.testing.assert_allclose(r.eigenvalues, w[:10], rtol=1e-8)
    with pytest.raises(ValueError, match="interior_solver"):
        ae.schurcheb(A, M, 0.0, b, neig=10, interior_solver="pardiso")
    with pytest.raises(ValueError, match="ilu_droptol"):
        ae.schurcheb(A, M, 0.0, b, neig=10, interior_solver="ilu", ilu_droptol=0.0)


def test_ilu_gmres_failure_is_reported(monkeypatch):
    import schurilu
    fgmres = schurilu.fgmres
    budgets = set()

    def observe(*args, **kwargs):
        budgets.add((kwargs["maxiter"], kwargs["restart"]))
        return fgmres(*args, **kwargs)

    monkeypatch.setattr(schurilu, "fgmres", observe)
    A, M = random_pencil(10, 10, 3)
    w = reference(A, M)
    S = ae.SchurCheb(A, M, ndom=4)
    # The intentionally coarse inner solves can also exhaust a node solve.
    with pytest.warns(RuntimeWarning) as reported:
        r = S.solve(0.0, 0.5 * (w[2] + w[3]), 3, nnode=1, interior_solver="ilu",
                    interior_tol=1e-30, ilu_droptol=0.5, interior_maxiter=5, interior_restart=3)
    assert any("interior GMRES" in str(warning.message) for warning in reported)
    st = r.info["interior"]
    assert budgets == {(5, 3)}
    assert (st["maxiter"], st["restart"]) == (5, 3)
    assert 0 < st["failures"] <= st["solves"]
    assert 0 < st["iterations"] <= 5 * st["solves"]


@pytest.mark.parametrize("option", ["interior_maxiter", "interior_restart"])
def test_interior_budget_validation(option):
    A = laplacian(6, 6)
    for value, error in [(0, ValueError), (-1, ValueError), (True, TypeError), (2.5, TypeError)]:
        with pytest.raises(error, match=option):
            ae.schurcheb(A, ndom=4, interior_solver="ilu", **{option: value})


def test_cli_local_solver_2(tmp_path, monkeypatch):
    from schurilu.eigen.cli import schurcheb_main

    monkeypatch.chdir(tmp_path)
    ev = ae.utils.laplacian_eigenvalues(12, 11, 1, convention="schurcheb")
    b = 0.5 * (ev[9] + ev[10])
    out = io.StringIO()
    assert schurcheb_main(["-n", "12", "11", "1", "-ab", "0", str(b), "-neig", "10",
                           "-ndom", "4", "-local_solver", "2", "-write_eig", "e",
                           "-interior_maxiter", "90", "-interior_restart", "12",
                           "-print_level", "0"], out=out) == 0
    np.testing.assert_allclose(np.loadtxt("e.out"), ev[:10], rtol=1e-8)
