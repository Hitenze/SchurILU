# SPDX-License-Identifier: LGPL-2.1-only
"""The convergence report of SchurCheb follows the residuals of its result."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import schurilu.eigen as ae

from ._problems import fem_2d, laplacian, reference


def check_report(A, M, r, b):
    V = r.eigenvectors
    MV = V if M is None else M @ V
    want = np.linalg.norm(A @ V - MV * r.eigenvalues, axis=0) / (b * np.linalg.norm(MV, axis=0))
    np.testing.assert_allclose(r.info["relative_residuals"], want, rtol=1e-3, atol=1e-13)
    assert r.info["nconv"] == np.count_nonzero(want <= r.info["residual_tol"])


def coarse_case():
    A, M = fem_2d(30, 27)
    w = reference(A, M)
    return A, M, .5 * (w[14] + w[15])


def test_accurate_result_is_converged():
    A, M, b = coarse_case()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = ae.schurcheb(A, M, 0., b, neig=15, ndom=6, nnode=12)
    assert r.info["converged"] and r.info["nconv"] == 15 and not r.info["truncated"]
    check_report(A, M, r, b)


def test_coarse_result_is_reported():
    A, M, b = coarse_case()
    options = dict(neig=15, ndom=6, nnode=2, node_vectors=15)
    with pytest.warns(RuntimeWarning, match="relative residual above residual_tol"):
        r = ae.schurcheb(A, M, 0., b, **options)
    assert not r.info["converged"] and r.info["nconv"] < 15
    check_report(A, M, r, b)
    # The limit only affects the report.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = ae.schurcheb(A, M, 0., b, residual_tol=1., **options)
    np.testing.assert_array_equal(s.eigenvalues, r.eigenvalues)
    assert s.info["converged"] and s.info["nconv"] == 15


@pytest.mark.parametrize("scale", [1e-9, 1., 1e9])
def test_report_does_not_depend_on_the_scale(scale):
    A = laplacian(20, 20)
    r = ae.schurcheb(scale * A, a=0., b=.3 * scale, neig=20, ndom=4)
    assert r.info["converged"]
    r = ae.schurcheb(scale * A, a=0., b=.3 * scale, neig=20, ndom=4, nnode=1, node_vectors=20)
    assert not r.info["converged"]


def test_interval_with_more_than_neig_eigenvalues():
    A = laplacian(16, 16)
    w = reference(A)
    b = .5 * (w[9] + w[10])
    r = ae.schurcheb(A, a=0., b=b, neig=10)
    assert len(r.eigenvalues) == 10 and r.info["converged"]
    with pytest.warns(RuntimeWarning, match="Raise neig"):
        r = ae.schurcheb(A, a=0., b=b, neig=9)
    assert len(r.eigenvalues) == 9 and r.info["truncated"] and not r.info["converged"]
    assert len(r.info["ritz_values"]) == 9


def test_empty_interval_and_bad_tolerance():
    A = laplacian(10, 10)
    r = ae.schurcheb(A, a=-2., b=-1., neig=4)
    assert len(r.eigenvalues) == 0 and r.info["nconv"] == 0 and r.info["converged"]
    for tol in (0., -1., np.nan):
        with pytest.raises(ValueError, match="residual_tol"):
            ae.schurcheb(A, a=0., b=1., residual_tol=tol)


def scaled_unknowns():
    """A pencil whose unknowns have units over seven orders of magnitude."""
    A = laplacian(12, 12)
    w = reference(A)
    S = sp.diags(10. ** (7. * np.random.default_rng(1).random(A.shape[0])))
    return (S @ A @ S).tocsr(), (S @ S).tocsr(), w[:8], .9*w[7] + .1*w[8]


def test_units_of_the_unknowns_do_not_move_the_interval():
    A, M, want, b = scaled_unknowns()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = ae.schurcheb(A, M, 0., b, neig=12, ndom=4)
    np.testing.assert_allclose(r.eigenvalues, want, rtol=1e-6)
