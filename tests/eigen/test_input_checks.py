# SPDX-License-Identifier: LGPL-2.1-only
"""Wrong input raises instead of returning a silently wrong answer (regressions)."""

import numpy as np
import pytest
import scipy.sparse as sp

import schurilu.eigen as ae
from schurilu.eigen._evsl._ops import NotPositiveDefiniteError, Pencil, _factor_spd
from schurilu.eigen._params import as_symmetric_csr, check_int, check_interval
from schurilu.eigen._schurcheb.solver import _min_eig_interior
from schurilu.eigen.utils import laplacian

from ._problems import fem_2d

A = laplacian(10, 10).tocsr()
N = A.shape[0]


def _nonsymmetric():
    return (A + sp.random(N, N, density=0.02, random_state=1)).tocsr()


def _indefinite_posdiag(n):
    # positive diagonal, eigenvalues 1 + 1.8 cos(...): some are negative
    return sp.diags([np.ones(n), 0.9 * np.ones(n - 1), 0.9 * np.ones(n - 1)],
                    [0, 1, -1], format="csr")


# -- the pencil ---------------------------------------------------------------
@pytest.mark.parametrize("solver", ["evsl", "schurcheb"])
def test_nonsymmetric_A_is_rejected(solver):
    with pytest.raises(ValueError, match="not symmetric"):
        if solver == "evsl":
            ae.evsl(_nonsymmetric(), None, 2, 4)
        else:
            ae.schurcheb(_nonsymmetric(), None, 0, 2, neig=10, ndom=4)


def test_nonsymmetric_A_is_rejected_on_the_operator_path():
    with pytest.raises(ValueError, match="not symmetric"):
        ae.evsl(_nonsymmetric(), None, 2, 4, bsolve="poly")


def test_rounding_level_asymmetry_is_accepted():
    E = sp.random(N, N, density=0.05, random_state=2) * 1e-14
    B = (A + E).tocsr()
    assert abs(B - B.T).max() > 0
    r = ae.evsl(B, None, 2, 4)
    r0 = ae.evsl(A, None, 2, 4)
    assert len(r.eigenvalues) == len(r0.eigenvalues)


def test_complex_input():
    C = A.astype(complex) + 1j * (sp.triu(A, 1) - sp.tril(A, -1))
    with pytest.raises(TypeError, match="complex"):
        ae.evsl(C, None, 2, 4)
    with pytest.raises(TypeError, match="complex"):
        ae.schurcheb(C, None, 0, 2, neig=10, ndom=4)
    # complex storage with zero imaginary parts is just a real matrix
    R = as_symmetric_csr(A.astype(complex))
    assert R.dtype == np.float64 and abs(R - A).max() == 0


@pytest.mark.parametrize("solver", ["evsl", "schurcheb"])
@pytest.mark.parametrize("kind", ["negative_diagonal", "positive_diagonal"])
def test_indefinite_M_is_rejected(solver, kind):
    if kind == "negative_diagonal":
        M = sp.identity(N, format="lil")
        M[0, 0] = -1.0
        M = M.tocsr()
    else:
        M = _indefinite_posdiag(N)
    with pytest.raises(ValueError, match="positive definite"):
        if solver == "evsl":
            ae.evsl(A, M, 2, 4)
        else:
            ae.schurcheb(A, M, 0, 2, neig=10, ndom=4)


def test_factor_spd_checks_pivots():
    with pytest.raises(NotPositiveDefiniteError):
        _factor_spd(_indefinite_posdiag(50))
    K, M = fem_2d(8, 8)
    lu = _factor_spd(M)
    x = np.ones(M.shape[0])
    assert np.linalg.norm(M @ lu.solve(x) - x) < 1e-10 * np.linalg.norm(x)


def test_negative_B_norm_raises():
    # an indefinite B that slips past the cheap checks is caught by its norm
    B = _indefinite_posdiag(N)
    P = Pencil.__new__(Pencil)
    P.B = B
    x = np.zeros(N)
    x[:2] = [1.0, -1.0]                      # x^T B x = 2 - 1.8 > 0
    assert P.bnorm(x) > 0
    v = np.cos(np.pi * np.arange(N))         # alternating: x^T B x = n - 1.8 (n-1) < 0
    with pytest.raises(NotPositiveDefiniteError):
        P.bnorm(v)


# -- parameters -----------------------------------------------------------------
@pytest.mark.parametrize("kw", [dict(mlan=0, complete=False), dict(mlan=-3),
                                dict(method="PSI", max_its=0), dict(nev=0),
                                dict(method="RLanR", num_poles=0),
                                dict(method="RLanR", pole_pow=0), dict(nev_factor=-1.0),
                                dict(max_deg=0), dict(damping=3), dict(thresh_int=1.5),
                                dict(thresh_ext=0.0), dict(filter_deg=-1), dict(seed=-1)])
def test_evsl_rejects_bad_options(kw):
    with pytest.raises(ValueError):
        ae.evsl(A, None, 2, 4, **kw)


@pytest.mark.parametrize("value", ["abc", float("nan"), 2.0, True, None])
def test_check_int_types(value):
    with pytest.raises(TypeError):
        check_int(value, "x")
    assert check_int(np.int64(3), "x") == 3


def test_check_interval():
    with pytest.raises(ValueError):
        check_interval((1.0, float("nan")))
    with pytest.raises(ValueError):
        check_interval((2.0, 1.0))
    with pytest.raises(TypeError):
        check_interval(3.0)
    assert check_interval((np.float32(0), 1)) == (0.0, 1.0)


# -- one-point spectrum -----------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 20])
def test_one_point_spectrum(n):
    r = ae.evsl(2.0 * sp.identity(n, format="csr"), None, 1.0, 3.0)
    assert len(r.eigenvalues) == n
    np.testing.assert_allclose(r.eigenvalues, 2.0)
    assert ae.evsl(2.0 * sp.identity(n, format="csr"), None, 2.5, 3.0).eigenvalues.size == 0


def test_one_point_generalized_spectrum():
    K, M = fem_2d(5, 4)
    r = ae.evsl(3.0 * M, M, 1.0, 4.0)
    assert len(r.eigenvalues) == M.shape[0]
    np.testing.assert_allclose(r.eigenvalues, 3.0)


# -- domain decomposition check --------------------------------------------------------
def test_min_eig_interior_of_indefinite_blocks():
    # interior blocks of more than 400 unknowns, eigenvalues on both sides of 0
    S = (laplacian(60, 60) - 3.0 * sp.identity(3600)).tocsr()
    sc = ae.SchurCheb(S, None, ndom=2)
    split = sc.split
    want = np.inf
    for j in range(split.dd.ndom):
        s = slice(int(split.dd.dom_ptr[j]), int(split.dd.dom_ptr[j + 1]))
        assert s.stop - s.start > 400
        want = min(want, np.linalg.eigvalsh(split.B[s, s].toarray())[0])
    np.testing.assert_allclose(_min_eig_interior(split), want, rtol=1e-6)


def test_check_dd_refines_indefinite_blocks():
    S = (laplacian(60, 60) - 3.0 * sp.identity(3600)).tocsr()
    w0 = float(np.linalg.eigvalsh(S.toarray())[0])
    b = w0 + 0.08
    r = ae.schurcheb(S, None, w0 - 0.01, b, neig=5, ndom=2, check_dd=True)
    # the interior blocks of the decomposition used have no eigenvalue <= b
    sc = ae.SchurCheb(S, None, ndom=int(r.info["ndom"]))
    assert r.info["ndom"] > 2
    assert _min_eig_interior(sc.split) > b
