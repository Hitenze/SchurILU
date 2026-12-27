# SPDX-License-Identifier: LGPL-2.1-only
"""Run under mpiexec -n 2 with a launcher timeout to catch collective failures."""

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

import schurilu.eigen as ae
from schurilu.eigen import mpi as ap

CASES = ("schur_zero", "schur_dd", "evsl_empty", "evsl_bad_root",
         "evsl_factor_error", "evsl_eigh_error", "evsl_identity",
         "evsl_full", "evsl_psi", "evsl_residual", "schur_endpoint")


@pytest.mark.skipif(MPI.COMM_WORLD.Get_size() != 2, reason="requires two processes")
@pytest.mark.parametrize("case", CASES)
def test_collective_outcomes(case, monkeypatch):
    c = MPI.COMM_WORLD

    def collective_failure(fn, match=""):
        try:
            fn()
        except (ValueError, TypeError, RuntimeError, FloatingPointError) as exc:
            message = f"{type(exc).__name__}: {exc}"
        else:
            message = ""
        messages = c.allgather(message)
        assert all(msg and match in msg for msg in messages), messages

    def boom(*args, **kwargs):
        raise RuntimeError("injected group-root failure")

    d = np.arange(1., 11.)
    A = sp.diags(d, format="csr")
    kw = dict(dos_nvec=2, dos_deg=10)
    if case == "schur_zero":
        B = sp.diags([-np.ones(5), np.full(6, 2.), -np.ones(5)], [-1, 0, 1], format="csr")
        part = ([0, 1, 4, 5, 2, 3], [0, 2, 4])

        def solve(X):
            return ap.schurcheb(X, a=0., b=.6, neig=1, ndom=2, nnode=4,
                                ncol=1, partition=part)
        ref = solve(B)
        z = B.tocoo()
        Bz = sp.csr_matrix((np.r_[z.data, 0., 0.],
                            (np.r_[z.row, 0, 3], np.r_[z.col, 3, 0])), shape=B.shape)
        assert Bz.nnz == B.nnz + 2 and (B != Bz).nnz == 0
        np.testing.assert_allclose(solve(Bz).eigenvalues, ref.eigenvalues, atol=1e-12)
    elif case == "schur_dd":
        A = sp.diags([np.ones(803), np.r_[np.zeros(401), np.full(403, 3.)], np.ones(803)],
                     [-1, 0, 1], format="csr")
        part = (np.r_[0:401, 403:804, 401:403], [0, 401, 802])
        for check in (False, True):
            r = ap.schurcheb(A, a=-2.5, b=-2.1, neig=2, ndom=2, nnode=2,
                             ncol=1, partition=part, check_dd=check)
            assert len(r) == 0
    elif case == "evsl_empty":
        collective_failure(lambda: ap.evsl(sp.csr_matrix((0, 0))))
    elif case == "evsl_bad_root":
        collective_failure(lambda: ap.evsl([1, [1, 2]] if not c.rank else None))
    elif case in ("evsl_factor_error", "evsl_eigh_error"):
        def solve():
            return ap.evsl(A, a=2., b=5., method="RLanN", ngroups=1, **kw)
        np.testing.assert_allclose(solve().eigenvalues, [2., 3., 4., 5.])
        if c.rank == 0:
            if case == "evsl_factor_error":
                monkeypatch.setattr(ae.evsl_tools.RatFilter, "factor", boom)
            else:
                monkeypatch.setattr(sla, "eigh_tridiagonal", boom)
        collective_failure(solve, "injected group-root failure")
    elif case == "evsl_identity":
        r = ap.evsl(A, sp.eye(10), 2., 5., **kw)
        np.testing.assert_allclose(r.eigenvalues, [2., 3., 4., 5.])
    elif case == "evsl_full":
        r = ap.evsl(2 * sp.eye(100), a=1., b=3., **kw)
        np.testing.assert_allclose(r.eigenvalues, np.full(100, 2.))
    elif case == "evsl_psi":
        r = ap.evsl(sp.diags(np.arange(11.)), a=-1., b=11., method="PSI",
                    max_its=1, **kw)
        np.testing.assert_allclose(r.eigenvalues, np.arange(11.), atol=1.e-11)
    elif case == "evsl_residual":
        A = 1e8 * ae.utils.laplacian(40)
        M = 1e8 * sp.eye(40)
        r = ap.evsl(A, M, 1., 2., "PSI", dos="kpm", dos_deg=30, dos_nvec=2, seed=1)
        np.testing.assert_allclose(r.eigenvalues,
                                   ae.utils.laplacian_eigenvalues(40, interval=(1., 2.)))
        residuals = np.linalg.norm(A @ r.eigenvectors - (M @ r.eigenvectors) * r.eigenvalues, axis=0)
        assert max(residuals) < r.info["tol"], residuals
    elif case == "schur_endpoint":
        # Finish every collective before checking the results on each rank.
        results = []
        for n in (2, 4, 6, 12):
            A = np.kron(np.eye(n // 2), np.array([[2., -1.], [-1., 2.]]))
            perm = np.r_[0:n:2, 1:n:2]
            r = ap.schurcheb(A, a=0., b=1., neig=n // 2, nnode=4, ndom=1, ncol=2,
                             partition=(perm, [0, n // 2]))
            results.append((n, r))
        for n, r in results:
            assert len(r) == n // 2
            np.testing.assert_allclose(r.eigenvalues, np.ones(n // 2), atol=1.e-13, rtol=0)
            assert max(r.residuals) < 1.e-12
