# SPDX-License-Identifier: LGPL-2.1-only
"""Collective Krylov-Schur with local starts, shifts and adjoint callbacks."""

import numpy as np
import pytest

pytest.importorskip("mpi4py")
from mpi4py import MPI

from schurilu import eigen
from schurilu.distributed import RowLayout, RowOperator


def test_schur_pair_with_restarts():
    n = 31
    rows = RowLayout.from_global_size(n)
    A = np.diag(np.linspace(-1., 3., n)) + np.diag(np.full(n-1, 0.4), 1)
    A[:2, :2] = [[2., -8.], [6., 2.]]
    op = RowOperator.from_local_matrix(rows, rows.local(A))
    r = eigen.eigs(op, 1, m=10, tol=1.e-9, left=True, v0=rows.local(np.eye(n)[:, 0]))
    rows.require_same(r.info, "eigs metadata")
    assert isinstance(r, eigen.GeneralEigResult)
    assert r.converged and r.nconv == 2 and r.restarts > 0
    w, X = r
    assert X.shape == (rows.nloc, 2)
    np.testing.assert_allclose(w, [2.+1j*np.sqrt(48.), 2.-1j*np.sqrt(48.)], atol=1.e-8)
    assert np.all(r.left_residuals <= 1.e-9) and np.all(r.condition_numbers >= 1.-1.e-12)
    root = rows.size-1
    Y = rows.gather(r.left_eigenvectors, root=root)
    V = rows.gather(r.eigenvectors, root=root)
    S = rows.gather(r.schur_vectors, root=root)
    if rows.rank == root:
        np.testing.assert_allclose(A.T @ Y, Y*w.conj(), atol=1.e-9)
        np.testing.assert_allclose(A @ V, V*w, atol=1.e-9)
        np.testing.assert_allclose(S.T @ S, np.eye(2), atol=1.e-12)
        np.testing.assert_allclose(A @ S, S @ r.info["schur_form"], atol=1.e-9)
    else:
        assert Y is None and V is None and S is None


@pytest.mark.parametrize("complex_op", [True, False])
def test_complex_shift_with_empty_ranks(complex_op):
    rows = RowLayout.from_local_size(0 if MPI.COMM_WORLD.rank else 11)
    d = np.arange(1., 12.)
    if complex_op:
        d = d + 1j*np.linspace(-1., .5, len(d))
    vals = rows.local(d)
    op = RowOperator(rows, lambda x: vals*x, rmatvec=lambda x: vals.conj()*x, dtype=d.dtype)
    shift = 6.3 - .1j
    calls = []

    def solve(z, b):
        assert b.shape == (rows.nloc,) and z == shift
        calls.append(z)
        return b/(vals-z)

    def adjoint(z, b):
        assert z == shift.conjugate()
        calls.append(z)
        return b/(vals.conj()-z)

    r = eigen.eigs(op, 2, sigma=shift, left=True, solve_shift=solve,
                       solve_adjoint_shift=adjoint)
    assert r.converged and len(calls) == r.info["shift_solves"]
    np.testing.assert_allclose(r.eigenvalues, d[[5, 6]], atol=1.e-10)
    np.testing.assert_allclose(r.condition_numbers, 1., atol=1.e-11)
    assert r.schur_vectors.shape == (rows.nloc, 2)
    assert r.left_eigenvectors.shape == (rows.nloc, 2)
    assert not r.info["real_schur"] and r.info["factorizations"] == 0


def test_eigs_bad_callbacks_and_options():
    rows = RowLayout.from_global_size(8)
    op = RowOperator(rows, lambda x: x)
    r = eigen.eigs(op, 2)
    assert r.converged and r.info["breakdowns"]
    assert r.left_eigenvectors is None
    with pytest.raises(NotImplementedError, match="adjoint"):
        eigen.eigs(op, 1, left=True)
    with pytest.raises(ValueError, match="solve_shift"):
        eigen.eigs(op, 1, sigma=0.)

    def bad(z, b):
        if rows.rank == 0:
            raise ValueError("failed solve")
        return b

    with pytest.raises(ValueError, match="failed solve"):
        eigen.eigs(op, 1, sigma=0., solve_shift=bad)
    with pytest.raises(ValueError, match="residual"):
        eigen.eigs(op, 1, sigma=0., solve_shift=lambda z, b: b*2.)
    with pytest.raises(ValueError, match="v0"):
        eigen.eigs(op, 1, v0=np.ones(rows.nloc + (rows.rank == 0)))
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            eigen.eigs(op, 1, left=bool(rows.rank))
        with pytest.raises(ValueError, match="same"):
            eigen.eigs(op, 1, sigma=0., solve_shift=(bad if rows.rank else None))
    assert rows.sum(1) == rows.size


def test_left_selection_at_an_exact_complex_tie():
    rows = RowLayout.from_global_size(5)
    d = rows.local(np.array([1.+1.j, 1.-1.j, 2., 3., 4.]))
    op = RowOperator(rows, lambda x: d*x, rmatvec=lambda x: d.conj()*x, dtype=complex)
    r = eigen.eigs(op, 1, which="lm" if rows.rank else "LM", sigma=1., left=True,
                       solve_shift=lambda z, x: x/(d-z),
                       solve_adjoint_shift=lambda z, x: x/(d.conj()-z))
    assert r.converged and r.nconv == 1 and r.info["which"] == "LM"
    np.testing.assert_allclose(r.info["left_eigenvalues"], r.eigenvalues.conj(), atol=1.e-12)
    assert r.info["right_steps"] == r.info["left_steps"] == 5
    assert r.info["shift_solves"] == 10


def test_short_restart_and_defective_spectrum_status():
    rows = RowLayout.from_global_size(15)
    d = rows.local(np.r_[100., np.arange(1., 15.)])
    v0 = np.where(d == 100., 0., 1.e308)
    op = RowOperator(rows, lambda x: d*x)
    r = eigen.eigs(op, 1, m=3, v0=v0)
    assert r.converged and r.info["block_width"] == 2
    np.testing.assert_allclose(r.eigenvalues, [100.])
    rows = RowLayout.from_global_size(5)
    A = np.eye(5) + np.diag(np.ones(4), 1)
    op = RowOperator.from_local_matrix(rows, rows.local(A))
    r = eigen.eigs(op, 5, allow_dense=True)
    assert not r.converged and r.nconv < 5
    assert r.info["reason"] == "ill_conditioned_eigenvectors"
    rows.require_same(r.info, "defective spectrum")


def test_selection_is_confirmed():
    n = 60
    rows = RowLayout.from_global_size(n)
    for seed in range(3):
        A = np.random.default_rng(seed).standard_normal((n, n))
        w = np.linalg.eigvals(A)
        op = RowOperator.from_local_matrix(rows, rows.local(A))
        for which, merit in (("LM", abs(w)), ("SR", -w.real), ("LI", abs(w.imag))):
            r = eigen.eigs(op, 3, which=which)
            assert r.converged
            got = {"LM": abs, "SR": lambda z: -z.real, "LI": lambda z: abs(z.imag)}[which](
                r.eigenvalues)
            np.testing.assert_allclose(np.sort(got), np.sort(merit)[n-len(got):], atol=1e-6)
    with pytest.raises(ValueError, match="interior eigenvalues"):
        eigen.eigs(op, 3, which="SI")


@pytest.mark.parametrize("sigma", [None, 3.3])
def test_object_with_an_adjoint_that_writes_into_its_input(sigma):
    rows = RowLayout.from_global_size(40)
    d = np.arange(1., 41.)[rows.rows]

    class Operator:
        layout, shape, dtype = rows, (40, 40), np.dtype(float)

        def matvec(self, x):
            x *= d
            return x

        rmatvec = matvec

    def shifted(sigma, b):
        b /= d - sigma
        return b

    options = {} if sigma is None else dict(sigma=sigma, solve_shift=shifted,
                                            solve_adjoint_shift=shifted)
    r = eigen.eigs(Operator(), 2, left=True, **options)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, [40., 39.] if sigma is None else [3., 4.], atol=1e-7)
