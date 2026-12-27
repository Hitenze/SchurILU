# SPDX-License-Identifier: LGPL-2.1-only
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

from schurilu import eigen


def pencil(n=42):
    rng = np.random.default_rng(106)
    Q = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
    d = np.linspace(.65, 1.35, n)
    w = np.arange(n, dtype=float)
    w[7] = 6.
    return (Q * (w*d)) @ Q.conj().T, (Q * d) @ Q.conj().T, w, Q


@pytest.mark.parametrize("operator", [False, True])
def test_complex_near_known_multiplicity(operator):
    A, M, w, Q = pencil()
    kwargs = {}
    if operator:
        work = np.empty(len(w), dtype=complex)

        def solve(z, b):
            assert np.iscomplexobj(b)
            work[:] = np.linalg.solve(A - z * M, b)
            return work

        kwargs["solve_shift"] = solve
    convert = aslinearoperator if operator else sp.csr_matrix
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = eigen.near(convert(A), 4, 6.4, M=convert(M), m=11, v0=Q[:, 0],
                       hermitian=True, **kwargs)
    np.testing.assert_allclose(r.eigenvalues, w[5:9], atol=1e-10)
    assert r.info["converged"] and r.info["dtype"] == "complex128"
    V = r.eigenvectors
    assert np.linalg.norm(V.imag) > 0
    np.testing.assert_allclose(V.conj().T @ M @ V, np.eye(4), atol=1e-10)
    R = A @ V - (M @ V) * r.eigenvalues
    np.testing.assert_allclose(np.linalg.norm(R, axis=0), r.residuals, atol=1e-13)
    assert max(r.residuals) <= 1e-8
    assert r.info["shift_solver"]["shifts"][0]["factorizations"] == int(not operator)


def test_complex_near_no_assembly():
    A, _, _, _ = pencil(21)
    work = np.empty(len(A), dtype=complex)

    def product(x):
        assert x.ndim == 1
        np.matmul(A, x, out=work)
        return work

    r = eigen.near(product, 2, 5.35, n=len(A), m=6, hermitian=True,
                   solve_shift=lambda z, b: np.linalg.solve(A-z*np.eye(len(A)), b))
    w = np.linalg.eigvalsh(A)
    np.testing.assert_allclose(r.eigenvalues, np.sort(w[np.argsort(abs(w - 5.35))[:2]]))
    assert max(r.residuals) < 1e-8


@pytest.mark.parametrize("scale", [1.e-310, 1.4e308])
def test_finite_complex_start_with_extreme_components(scale):
    v0 = np.full(12, complex(scale, scale))
    v0.setflags(write=False)
    r = eigen.near(np.diag(np.arange(12.)), 2, 3.25, v0=v0, hermitian=True)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [3., 4.], atol=1.e-11)


def test_hermitian_input_guards():
    A, M, _, _ = pencil(12)
    with pytest.raises(TypeError, match="hermitian=True"):
        eigen.near(A, 2, 1.5)
    with pytest.raises(TypeError, match="boolean"):
        eigen.near(A, 2, 1.5, hermitian="yes")
    A[0, 1] += 1j
    for bad in (A, aslinearoperator(A)):
        with pytest.raises(ValueError, match="Hermitian"):
            eigen.near(bad, 2, 1.5, hermitian=True)
    with pytest.raises(ValueError, match="positive definite"):
        eigen.near(M, 2, 1.5, M=-M, hermitian=True)
