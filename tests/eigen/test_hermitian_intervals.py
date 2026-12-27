# SPDX-License-Identifier: LGPL-2.1-only
"""Native complex filters, repeated roots, closed ends and original residuals."""

import warnings

import numpy as np
import pytest
from scipy.sparse.linalg import aslinearoperator

from schurilu import eigen
from schurilu.eigen._evsl._filter import RatFilter
from schurilu.eigen._evsl._hermitian import HermitianPencil
from schurilu.eigen._evsl._lsrat import LSRatFilter
from schurilu.eigen._hermitian import hermitian_pencil
from schurilu.eigen._shift import ShiftSolver
from .test_hermitian_near import pencil


def matrices(n=15):
    A, M, w, Q = pencil(n)
    # Noncommuting mass, known generalized eigenbasis and multiplicity.
    d = np.linspace(.6, 1.7, n)
    return d[:, None] * A * d, d[:, None] * M * d, w, Q / d[:, None]


@pytest.mark.parametrize("method,rational", [
    ("PLanN", "power"), ("PLanR", "power"), ("PSI", "power"),
    ("RLanN", "power"), ("RLanR", "power"), ("RLanN", "ls"), ("RLanR", "ls"),
])
def test_multiplicity_ends_and_mass_orthogonality(method, rational):
    A, M, w, _ = matrices()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = eigen.solve(A, (4, 9), M=M, hermitian=True, method=method, rational=rational,
                        dos_nvec=3, dos_deg=12, refinement="ritz", nslices=2,
                        num_poles=2, tol=1e-8)
    np.testing.assert_allclose(r.eigenvalues, w[4:10], atol=1e-11)
    V = r.eigenvectors
    assert V.dtype == np.complex128 and np.linalg.norm(V.imag) > 0
    np.testing.assert_allclose(V.conj().T @ M @ V, np.eye(6), atol=1e-11)
    R = A @ V - (M @ V) * r.eigenvalues
    np.testing.assert_allclose(np.linalg.norm(R, axis=0), r.residuals, atol=1e-13)
    assert max(r.residuals) < r.info["tol"]
    assert r.info["refinement"]["status"] == "applied"
    if method.startswith("R"):
        calls = r.info["shift_solver"]["shifts"]
        assert len(calls) == 8
        assert sum(c["factorizations"] for c in calls) == 4
        for lower in (c for c in calls if c["shift"].imag < 0):
            assert lower["adjoint_of"] == lower["shift"].conjugate()
            assert lower["max_relative_residual"] < 1e-12


@pytest.mark.parametrize("kind", [RatFilter, LSRatFilter])
def test_conjugate_pole_powers_on_complex_rhs(kind):
    A, M, w, Q = matrices()
    f = kind(2.5, 7.5, num=3, pw=3)
    rng = np.random.default_rng(112)
    c = rng.normal(size=(len(w), 3)) + 1j * rng.normal(size=(len(w), 3))
    expected = Q @ (f(w)[:, None] * c)
    P = HermitianPencil(*hermitian_pencil(A, M))
    P.shift_solver = ShiftSolver(P.A, P.B, None, 1e-10)
    np.testing.assert_allclose(f.apply(P, Q @ c), expected, atol=1e-11)
    assert P.solves == 18


@pytest.mark.parametrize("rational", ["power", "ls"])
def test_matrix_free_shifted_callback_recycles_storage(rational):
    A, M, w, Q = matrices()
    work = np.empty(len(w), dtype=complex)
    poles = set()

    def solve(z, x):
        assert np.iscomplexobj(x)
        poles.add(z)
        work[:] = np.linalg.solve(A - z * M, x)
        return work

    opts = dict(method="RLanR", rational=rational, hermitian=True, dos_nvec=2, dos_deg=8,
                a=5., b=8., bsolve=lambda x: np.linalg.solve(M, x), v0=Q[:, 4])
    AA, MM = aslinearoperator(A), aslinearoperator(M)
    r = eigen.evsl(AA, MM, solve_shift=solve, eigvecs=False, **opts)
    np.testing.assert_allclose(r.eigenvalues, w[5:9], atol=1e-11)
    assert r.eigenvectors is None and r.info["shift_solver"]["method"] == "callback"
    assert len(poles) == 2 and poles == {z.conjugate() for z in poles}
    with pytest.raises(ValueError, match="residual check"):
        eigen.evsl(AA, MM, solve_shift=lambda z, x: solve(z, x) if z.imag > 0 else x, **opts)
    with pytest.raises(ValueError, match="solve_shift"):
        eigen.evsl(AA, MM, **opts)


def test_matrix_free_mass_polynomial_and_complex_start():
    A, M, w, Q = matrices()
    r = eigen.evsl(lambda x: A @ x, lambda x: M @ x, n=len(w), a=3., b=6.,
                   hermitian=True, bsolve="poly", v0=Q[:, 6], dos="lanczos",
                   bsqrt=lambda x: np.linalg.solve(np.linalg.cholesky(M).conj().T, x),
                   dos_deg=7, dos_nvec=3, tol=1e-8)
    np.testing.assert_allclose(r.eigenvalues, w[3:8], atol=1e-11)
    assert r.info["bsolve_err"] <= 1e-12
    assert max(r.residuals) <= 1e-8


@pytest.mark.parametrize("method", ["PLanR", "RLanR"])
def test_standard_hermitian_thick_restart(method):
    _, _, w, Q = pencil(52)
    A = (Q * w) @ Q.conj().T
    r = eigen.solve(A, (14, 17), hermitian=True, method=method, dos_nvec=2, dos_deg=5,
                    refinement="ritz", mlan=16, nev=4, max_its=140, tol=1e-8,
                    complete=False)
    np.testing.assert_allclose(r.eigenvalues, w[14:18], atol=1e-10)
    assert max(r.residuals) < 1e-8
    assert r.info["slice_results"][0].matvecs > 18


def test_closed_edge_and_empty_complex_interval():
    A, M, w, _ = matrices()
    for a, b, wanted in [(-1., 0., w[:1]), (14., 15., w[-1:]), (16., 18., w[:0])]:
        r = eigen.solve(A, (a, b), M=M, hermitian=True, dos_nvec=1, dos_deg=4,
                        filter_deg=16)
        np.testing.assert_allclose(r.eigenvalues, wanted, atol=1e-10)
        assert r.eigenvectors.dtype == np.complex128
        assert r.eigenvectors.shape == (len(w), len(wanted))
    with pytest.raises(TypeError, match="hermitian=True"):
        eigen.solve(A, (3., 9.))
    with pytest.raises(ValueError, match="v0"):
        eigen.solve(A, (3., 9.), hermitian=True, v0=np.zeros(len(w)))
