# SPDX-License-Identifier: LGPL-2.1-only
"""Residuals, orthogonality and multiplicities after EVSL slice merging."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

from schurilu import eigen
from schurilu.eigen._evsl._refine import refine_pairs
from schurilu.utils import fd3d


def test_psi_ritz_refines_across_slices_on_operator():
    side = 20
    d = np.linspace(.5, 2., side**2)
    D = sp.diags(np.sqrt(d))
    A, M = (D @ fd3d(side, side) @ D).tocsr(), sp.diags(d, format="csr")
    levels = 2. - 2. * np.cos(np.pi * np.arange(1, side + 1) / (side + 1.))
    w = np.sort(np.add.outer(levels, levels).ravel())
    expected = w[(w >= .4) & (w <= .8)]
    r = eigen.solve(aslinearoperator(A), (.4, .8), M=aslinearoperator(M), method="PSI",
                    bounds=(0., 8.), bsolve=lambda x: x / d, bsqrt=lambda x: x / np.sqrt(d),
                    nslices=2, tol=1e-8, seed=19, refinement="ritz")
    np.testing.assert_allclose(r.eigenvalues, expected, rtol=0., atol=1e-8)
    V, report = r.eigenvectors, r.info["refinement"]
    G = V.T @ (M @ V) - np.eye(len(expected))
    assert report["status"] == "applied"
    assert report["orthogonality"] < 1e-12
    assert report["cross_slice"] <= report["orthogonality"]
    assert report["before"]["cross_slice"] <= report["before"]["orthogonality"]
    assert report["orthogonality"] == pytest.approx(np.linalg.norm(G), abs=1e-15)
    assert report["products"] == 2 * len(r)
    actual = np.linalg.norm(A @ V - (M @ V) * r.eigenvalues, axis=0)
    np.testing.assert_allclose(actual, r.residuals, atol=1e-14)
    assert max(actual) < r.info["tol"]


@pytest.mark.parametrize("mass", [False, True])
def test_endpoints_and_repeated_values(mass):
    d = np.arange(1., 11.) if mass else np.ones(10)
    w = np.array([0., 1., 1., 2., 2., 3., 4., 4., 5., 6.])
    A, M = sp.diags(d * w), sp.diags(d) if mass else None
    options = dict(nslices=2, bounds=(-.1, 6.1), dos_deg=10, dos_nvec=2, M=M)
    original = eigen.solve(A, (1., 4.), **options)
    checked = eigen.solve(A, (1., 4.), refinement="check", **options)
    assert original.info["refinement"]["status"] == "disabled"
    assert checked.info["refinement"]["products"] == 0
    np.testing.assert_array_equal(original.eigenvalues, checked.eigenvalues)
    np.testing.assert_array_equal(original.eigenvectors, checked.eigenvectors)
    r = eigen.solve(A, (1., 4.), eigvecs=False, refinement="ritz", **options)
    np.testing.assert_allclose(r.eigenvalues, w[1:8], atol=1.e-11)
    assert r.eigenvectors is None and r.info["refinement"]["status"] == "applied"
    empty = eigen.solve(A, (7., 8.), refinement="ritz", **options)
    assert empty.info["refinement"]["status"] == "empty" and len(empty) == 0
    with pytest.raises(ValueError, match="refinement"):
        eigen.solve(A, (1., 4.), refinement="always")


def test_refinement_preserves_original_pairs_when_candidate_is_unusable():
    X = np.array([[1., 0.], [0., 1.], [0., 0.]])
    A = np.diag([1., 2., 5.])
    vals = np.array([1., 2.])
    residuals = np.zeros(2)

    def check(Y, cuts, reason):
        w, Q, r, report = refine_pairs("ritz", A, None, vals, Y, residuals, np.array(cuts),
                                       1e-8, 1e-13)
        assert w is vals and Q is Y and r is residuals
        assert report["status"] == reason

    check(np.column_stack([X[:, 0], X[:, 0]]), [0., 3.], "singular_projection")
    check(X, [1.25, 3.], "outside_interval")
    X[2, 0] = .01
    check(X, [0., 3.], "residual_rejected")


def test_cross_slice_error_counts_both_triangles():
    X = np.eye(3)
    X[0, 1] = .0001
    X[0, 2] = .0002
    vals = np.arange(1., 4.)
    *_, report = refine_pairs("check", np.diag(vals), None, vals, X, np.zeros(3),
                               np.array([.5, 2.5, 3.5]), 1., 0.)
    assert report["cross_slice"] == pytest.approx(np.sqrt(2 * (.0002 ** 2 + (2e-8) ** 2)))
    assert report["orthogonality"] == pytest.approx(np.linalg.norm(X.T @ X - np.eye(3)))
