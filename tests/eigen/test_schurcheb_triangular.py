# SPDX-License-Identifier: LGPL-2.1-only
"""Reuse of the private SchurCheb ILUTP on the Python backend."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import schurilu as si
from schurilu.eigen._schurcheb import _inexact

from ._problems import laplacian


@pytest.mark.parametrize("pivot", [False, True])
def test_column_order_and_reuse(monkeypatch, pivot):
    a = np.array([[0., 2., .25], [0., .125, 3.], [4., .5, 1.]])
    if not pivot:
        a += np.eye(3) * 6.
    ilu = si.ilutp(a, droptol=0., backend="python")
    # An actual 3-cycle distinguishes the permutation from its inverse.
    np.testing.assert_array_equal(ilu.perm, [1, 2, 0] if pivot else [0, 1, 2])
    calls = []
    splu = _inexact.splu

    def watch(matrix, **kwargs):
        entries = matrix.tocoo()
        assert np.all(entries.row <= entries.col)
        factor = splu(matrix, **kwargs)
        assert factor.nnz == matrix.nnz + ilu.n
        calls.append(matrix.nnz)
        return factor

    monkeypatch.setattr(_inexact, "splu", watch)
    solve = _inexact._prepare_ilu(ilu)
    assert solve is not ilu
    for b in np.arange(12.).reshape(3, 4).T:
        ref = np.linalg.solve(a, b)
        np.testing.assert_allclose(solve(b), ref, atol=1.e-14)
        np.testing.assert_allclose(solve(b), ilu.solve(b), atol=1.e-14)
    assert len(calls) == 2 and sum(calls) <= ilu.L.nnz + ilu.U.nnz + 2 * ilu.n


@pytest.mark.parametrize("tol", [1.e-11, None])
def test_shifted_interior_system(tol):
    split = si.eigen.SchurCheb(laplacian(9, 8), ndom=4, backend="python").split
    op = _inexact.InexactShiftedSchur(split, .1, backend="python", tol=tol, restart=5)
    assert op._precondition is not op.ilu
    assert split.structure.factorizations == 1
    b = np.random.default_rng(11).normal(size=(op.ilu.n, 6))[:, ::2]
    b[:, 1] = 0.
    before = b.copy()
    x = op.solve_B(b)
    np.testing.assert_array_equal(b, before)
    assert op.stats["solves"] == 3 and op.stats["failures"] == 0
    if tol is None:
        np.testing.assert_allclose(x, op.ilu.solve(b), atol=1.e-14)
        assert op.stats["iterations"] == 0
    else:
        residual = np.linalg.norm(op.Bs @ x - b, axis=0)
        assert np.all(residual <= tol * np.linalg.norm(b, axis=0))
        assert op.stats["iterations"] > 0


def test_empty_singular_and_ill_conditioned_factors():
    empty = si.ilutp(csr_matrix((0, 0)), backend="python")
    assert _inexact._prepare_ilu(empty) is empty
    with pytest.warns(RuntimeWarning):
        replaced = si.ilutp(np.zeros((1, 1)), backend="python")
    assert replaced.n_pivot_replaced and _inexact._prepare_ilu(replaced) is replaced
    unstable = si.ilutp(np.array([[1., 1.e30], [0., 1.]]), permtol=0., backend="python")
    assert _inexact._prepare_ilu(unstable) is unstable
    # Individually modest entries can still amplify errors exponentially.
    unstable = si.ilutp(np.eye(40) + 4. * np.eye(40, k=1), backend="python")
    assert _inexact._prepare_ilu(unstable) is unstable


@pytest.mark.parametrize("scale", [1.e-300, 1.e300, np.finfo(float).max])
def test_extreme_scales_use_stored_inverse_pivots(scale, monkeypatch):
    ilu = si.ilutp(np.array([[scale]]), backend="python")
    with np.errstate(all="raise"):
        assert _inexact._prepare_ilu(ilu) is ilu
        np.testing.assert_allclose(ilu.solve([scale]), 1.)
    ordinary = si.ilutp(np.array([[2.]]), backend="python")
    solve = _inexact._prepare_ilu(ordinary)
    assert solve is not ordinary
    calls = []
    direct = ordinary.solve

    def watch(b):
        calls.append(b[0])
        return direct(b)

    monkeypatch.setattr(ordinary, "solve", watch)
    np.testing.assert_array_equal(solve(np.array([scale])), direct([scale]))
    assert calls == [scale]


@pytest.mark.parametrize("problem", ["fill", "order", "error"])
def test_unsuitable_cache_uses_original_solver(monkeypatch, problem):
    ilu = si.ilutp(np.eye(3), backend="python")

    def unsuitable(matrix, **kwargs):
        if problem == "error":
            raise RuntimeError("triangular setup failed")
        order = np.arange(3)
        return SimpleNamespace(nnz=matrix.nnz + 3 + int(problem == "fill"), perm_c=order,
                               perm_r=order[::-1] if problem == "order" else order)

    monkeypatch.setattr(_inexact, "splu", unsuitable)
    assert _inexact._prepare_ilu(ilu) is ilu
