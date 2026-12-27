# SPDX-License-Identifier: LGPL-2.1-only
import warnings

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

from schurilu import eigen
from schurilu.eigen._evsl._mass import factor_probe
from schurilu.eigen._evsl._ops import _factor_spd
from schurilu.utils import fd3d


def pencil(cond, kind):
    rng = np.random.default_rng(3)
    A = fd3d(6, 10).toarray()
    n = len(A)
    d = np.logspace(-np.log10(cond), 0, n)
    if kind == "diagonal":
        M = np.diag(rng.permutation(d))
    else:
        Z = rng.standard_normal((n, n))
        if kind == "complex":
            Z = Z + 1j*rng.standard_normal((n, n))
        Q = la.qr(Z)[0]
        M = (Q*d) @ Q.conj().T
        M = (M + M.conj().T)/2
    w = la.eigh(A, M, eigvals_only=True)
    return A, M, w


@pytest.mark.parametrize("kind", ["diagonal", "real", "complex"])
@pytest.mark.parametrize("cond", [1.e3, 1.e5, 1.e8])
@pytest.mark.parametrize("method", ["PLanN", "RLanN", "RLanR"])
def test_ill_conditioned_mass(kind, cond, method):
    A, M, w = pencil(cond, kind)
    if method == "PLanN" and cond > 1.e5:
        pytest.skip("the wanted end of the spectrum is too narrow for a polynomial filter")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = eigen.evsl(A, sp.csr_matrix(M), .5*w[0], .5*(w[14] + w[15]), method, hermitian=True)
    np.testing.assert_allclose(r.eigenvalues, w[:15], rtol=max(1.e-10, 1.e-15*cond))


@pytest.mark.parametrize("kind", ["real", "complex"])
def test_probe_factor(kind):
    for cond in (1.e2, 1.e8, 1.e12):
        _, M, _ = pencil(cond, kind)
        M = sp.csr_matrix(M)
        W = factor_probe(M, _factor_spd(M))
        X = np.column_stack([W(e) for e in np.eye(M.shape[0], dtype=M.dtype)])
        np.testing.assert_allclose(X.conj().T @ (M @ X), np.eye(M.shape[0]), atol=1.e-15*cond+1.e-12)


@pytest.mark.parametrize("hermitian", [False, True])
def test_density_with_explicit_and_operator_mass(hermitian):
    A, M, w = pencil(1.e4, "complex" if hermitian else "real")
    options = dict(hermitian=hermitian, method="lanczos", msteps=60, nvec=400, sigma=1.)
    exact = eigen.exact_density(w, (w[0], w[-1]), sigma=1.)
    cut = .5*(w[39] + w[40])
    explicit = eigen.spectral_density(A, M, **options)
    solve = la.cho_factor(M)
    free = eigen.spectral_density(aslinearoperator(A), aslinearoperator(M),
                                  bsolve=lambda x: la.cho_solve(solve, x), **options)
    for density in (explicit, free):
        assert abs(density.count(0., cut) - exact.count(0., cut)) < 5*density.count_stderr(0., cut)


def test_inaccurate_probe_polynomial_warns():
    A, M, w = pencil(1.e8, "complex")
    solve = la.cho_factor(M)
    with pytest.warns(RuntimeWarning, match="density of states is approximate"):
        eigen.spectral_density(aslinearoperator(A), aslinearoperator(M), hermitian=True, nvec=2,
                               bsolve=lambda x: la.cho_solve(solve, x))


def test_non_hermitian_and_indefinite_mass_are_still_rejected():
    A, M, w = pencil(1.e8, "complex")
    n = len(M)
    rng = np.random.default_rng(1)
    E = rng.standard_normal((n, n))
    skew = 1.e-6*(E - E.T)/la.norm(E, 2)
    interval = (.5*w[0], .5*(w[14] + w[15]))
    solve = la.cho_factor(M)
    for bad, text in ((M + skew, "Hermitian"), (M - 1.e-6*np.eye(n), "positive definite")):
        with pytest.raises(ValueError, match=text):
            eigen.evsl(aslinearoperator(A), aslinearoperator(bad), *interval, "PLanR", hermitian=True,
                       bsolve=lambda x: la.cho_solve(solve, x))
