# SPDX-License-Identifier: LGPL-2.1-only
"""Intervals of matrices with a large null space or many repeated eigenvalues.

The search for missed pairs then runs out of new directions, and rounding
errors of the locked vectors must not enter its basis.
"""

import numpy as np
import pytest
import scipy.linalg as sla

from schurilu import eigen
from schurilu.eigen._evsl import _solvers
from schurilu.eigen._evsl._hermitian import HermitianPencil
from schurilu.eigen._evsl._ops import NotPositiveDefiniteError

METHODS = ("PLanN", "PLanR", "PSI", "RLanN", "RLanR")


def matrix(kind, dtype, seed=0, n=40):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n))
    if dtype is complex:
        X = X + 1j * rng.standard_normal((n, n))
    Q = sla.qr(X)[0]
    w = np.zeros(n)
    if kind == "rank 1":
        w[0] = 1.3
    elif kind == "rank n/2":
        w[:n // 2] = rng.uniform(.1, 2, n // 2) * rng.choice([-1, 1], n // 2)
    elif kind == "repeated":
        w = rng.choice([-1., 0., .5, 1.], n)
    A = (Q * w) @ Q.conj().T
    return .5 * (A + A.conj().T), np.sort(w)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["zero", "rank 1", "rank n/2", "repeated"])
@pytest.mark.parametrize("dtype,hermitian", [(float, False), (float, True), (complex, True)])
def test_null_space(method, kind, dtype, hermitian):
    A, w = matrix(kind, dtype)
    for a, b in ((.05, 10.), (-10., -.05), (-.01, .01)):
        r = eigen.solve(A, (a, b), method=method, hermitian=hermitian)
        np.testing.assert_allclose(r.eigenvalues, w[(w >= a) & (w <= b)], atol=1e-10)
        V = r.eigenvectors
        np.testing.assert_allclose(V.conj().T @ V, np.eye(V.shape[1]), atol=1e-10)


@pytest.mark.parametrize("dtype", [float, complex])
def test_generalized_null_space(dtype):
    A, _ = matrix("rank n/2", dtype)
    M = matrix("repeated", dtype, seed=1)[0] + 2 * np.eye(len(A))
    w = sla.eigh(A, M, eigvals_only=True)
    for method in METHODS:
        r = eigen.solve(A, (.01, 10.), M=M, method=method, hermitian=True)
        np.testing.assert_allclose(r.eigenvalues, w[w >= .01], atol=1e-10)


def test_locked_vectors_stay_out_of_the_search(monkeypatch):
    A, _ = matrix("rank n/2", float)
    bases = []
    ritz = _solvers._rayleigh_ritz
    monkeypatch.setattr(_solvers, "_rayleigh_ritz", lambda p, Y, *a: bases.append(Y) or ritz(p, Y, *a))
    eigen.solve(A, (.05, 10.), method="PLanN")
    for Y in bases:
        np.testing.assert_allclose(Y.T @ Y, np.eye(Y.shape[1]), atol=1e-10)


def test_dependent_basis_is_reduced():
    A, w = matrix("rank n/2", complex)
    V = sla.eigh(A)[1][:, -3:]
    pencil = HermitianPencil(A)
    out = _solvers._rayleigh_ritz(pencil, np.hstack([V, V[:, :2]]), .05, 10., 1e-8)
    np.testing.assert_allclose(out.eigenvalues, w[-3:], atol=1e-12)
    # An indefinite mass is an error, not a dependent basis.
    pencil.B = np.diag(np.r_[-1., np.ones(len(A) - 1)])
    with pytest.raises(NotPositiveDefiniteError):
        _solvers._rayleigh_ritz(pencil, np.eye(len(A), 3, dtype=complex), .05, 10., 1e-8)
