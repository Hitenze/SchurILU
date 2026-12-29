# SPDX-License-Identifier: LGPL-2.1-only
"""A converged search returns the requested eigenvalues, not just eigenpairs."""

import numpy as np
import pytest

from schurilu import eigen
from schurilu.eigen import _krylov_schur


def merit(w, which, real):
    """Smaller is better."""
    part = {"M": abs(w), "R": w.real, "I": abs(w.imag) if real else w.imag}[which[1]]
    return part if which[0] == "S" else -part


def assert_selected(A, r, which):
    w = np.linalg.eigvals(A)
    real = not np.iscomplexobj(A)
    got = np.sort(merit(r.eigenvalues, which, real))
    want = np.sort(merit(w, which, real))[:len(got)]
    np.testing.assert_allclose(got, want, atol=1e-5 * abs(w).max())


@pytest.mark.parametrize("which", ["LM", "LR", "SR", "LI"])
def test_random_real_matrices(which):
    for seed in range(20):
        A = np.random.default_rng(seed).standard_normal((60, 60))
        r = eigen.eigs(A, 3, which=which, seed=seed)
        assert r.converged
        assert_selected(A, r, which)


def nonnormal(seed, n, wide):
    """A pencil of plane waves in an ill-conditioned eigenvector basis."""
    rng = np.random.default_rng(seed)
    d = np.r_[rng.uniform(.5, 1., n - 4), .1, .11, .12, .13] if wide else rng.uniform(0., 1., n)
    d = d * np.exp(2j * np.pi * rng.random(n))
    X = np.eye(n) + .2 * rng.standard_normal((n, n))
    return X @ np.diag(d) @ np.linalg.inv(X)


@pytest.mark.parametrize("which, m, least", [("LM", 13, 0), ("LM", 21, 15), ("LR", 13, 15),
                                             ("SR", 13, 12), ("LI", 13, 15), ("SI", 13, 15)])
def test_nonnormal_matrices_in_a_small_space(which, m, least):
    # The short cycles of the first search can miss an outer eigenvalue.
    converged = 0
    for seed in range(20):
        A = nonnormal(seed, 40 + 10 * (seed % 3), seed % 2)
        r = eigen.eigs(A, 3, which=which, m=m, seed=seed)
        if r.converged:
            converged += 1
            assert_selected(A, r, which)
    assert converged >= least


def test_very_narrow_space_repeats_the_second_search(monkeypatch):
    converged = 0
    for seed in range(30, 60):
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((50, 50)) + 1j*rng.standard_normal((50, 50))
        r = eigen.eigs(A, 3, which="LR", m=9, seed=seed)
        if r.converged:
            converged += 1
            assert_selected(A, r, "LR")
    assert converged
    A = np.diag(np.r_[np.linspace(0., 1., 48), 2., 3.])
    steps = []
    for guard in (1, 16):
        monkeypatch.setattr(_krylov_schur, "_GUARD", guard)
        r = eigen.eigs(A, 1, m=7)
        assert r.converged
        steps.append(r.info["right_steps"])
    assert steps[1] > 1.5*steps[0]


def test_smallest_imaginary_part_of_a_real_matrix():
    A = np.random.default_rng(4).standard_normal((60, 60))
    with pytest.raises(ValueError, match="interior eigenvalues"):
        eigen.eigs(A, 3, which="SI")
    # The whole spectrum is in reach here.
    r = eigen.eigs(A, 3, which="SI", m=60)
    assert r.converged
    assert_selected(A, r, "SI")
    # Complex arithmetic orders by the signed imaginary part.
    r = eigen.eigs(A.astype(complex), 3, which="SI")
    assert r.converged
    assert_selected(A.astype(complex), r, "SI")


def test_unfinished_second_search_is_reported():
    A = np.random.default_rng(0).standard_normal((60, 60))
    full = eigen.eigs(A, 3, which="LR")
    assert full.converged
    reasons = [eigen.eigs(A, 3, which="LR", maxiter=k).info["reason"]
               for k in range(1, full.restarts + 2)]
    assert "converged" not in reasons[:-1] and reasons[-1] == "converged"
    assert "selection_unverified" in reasons
