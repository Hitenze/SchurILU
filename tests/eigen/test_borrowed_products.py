# SPDX-License-Identifier: LGPL-2.1-only
"""An operator may overwrite its input or lend out one shared work array."""

import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen


def _borrowed(d, work):
    def product(x):
        assert x.ndim == 1
        np.multiply(x, d, out=work)
        x[:] = np.nan
        return work
    return product


@pytest.mark.parametrize("kind", ["callback", "scipy", "blocks"])
@pytest.mark.parametrize("hermitian", [False, True])
def test_recycled_mass_and_operator_products(kind, hermitian):
    n = 12
    dtype = complex if hermitian else float
    work = np.empty(n, dtype=dtype)
    blocks = {}
    d = np.arange(n, dtype=float)
    m = np.linspace(.6, 1.2, n)

    def operator(diag):
        mv = _borrowed(diag, work)
        if kind == "callback":
            return mv

        def mm(X):
            k = X.shape[1]
            if k not in blocks:
                blocks[k] = np.empty(X.shape, dtype=dtype)
            np.multiply(diag[:, None], X, out=blocks[k])
            X[:] = np.nan
            return blocks[k]

        return LinearOperator((n, n), mv, matmat=mm if kind == "blocks" else None, dtype=dtype)

    start = np.arange(1, n+1, dtype=float)
    r = eigen.evsl(operator(d * m), operator(m), a=3., b=7., n=n, method="PLanR",
                   hermitian=hermitian, dos_deg=6, dos_nvec=2, filter_deg=8, dos="lanczos",
                   bsolve=_borrowed(1/m, work), bsqrt=_borrowed(1/np.sqrt(m), work),
                   v0=start, refinement="ritz")
    np.testing.assert_array_equal(start, np.arange(1, n+1, dtype=float))
    np.testing.assert_allclose(r.eigenvalues, d[3:8], atol=1e-11)
    V = r.eigenvectors
    np.testing.assert_allclose(V.conj().T @ (m[:, None] * V), np.eye(5), atol=1e-11)
    assert max(r.residuals) <= 1e-10
    if kind == "blocks":
        assert max(blocks) >= 5  # Keep a real matmat when the user supplies one.


def test_shift_invert_with_one_shared_matvec_buffer():
    n = 15
    work = np.empty(n)
    d = np.arange(n, dtype=float)
    m = np.linspace(1., 1.5, n)
    r = eigen.near(_borrowed(d * m, work), 3, 7.45, n=n, M=_borrowed(m, work),
                   solve_shift=lambda z, b: b / ((d - z) * m))
    np.testing.assert_allclose(r.eigenvalues, [6., 7., 8.], atol=1e-10)
    assert max(r.residuals) <= 1e-8
