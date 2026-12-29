# SPDX-License-Identifier: LGPL-2.1-only
import numpy as np
import pytest
from scipy.sparse.linalg import aslinearoperator

from schurilu import eigen
from .test_hermitian_near import pencil


@pytest.mark.parametrize("mass", ["lu", "poly", "callback"])
def test_bounds_and_lanczos_density(mass):
    A, M, w, _ = pencil(15)
    d = np.linspace(.6, 1.7, len(w))
    # This congruence preserves the generalized spectrum while making
    # M^{-1} A non-Hermitian in the ordinary Euclidean product.
    A = d[:, None] * A * d
    M = d[:, None] * M * d
    solve = mass if mass != "callback" else lambda x: np.linalg.solve(M, x)
    matrices = (A, M) if mass == "lu" else (aslinearoperator(A), aslinearoperator(M))
    opts = dict(hermitian=True, bsolve=solve, seed=64)
    lo, hi = eigen.spectrum_bounds(*matrices, **opts)
    np.testing.assert_allclose([lo, hi], [w.min(), w.max()], atol=2e-9)
    dos = eigen.spectral_density(*matrices, method="lanczos", msteps=15, nvec=6, **opts)
    assert dos.info["dtype"] == "complex128"
    assert dos.count(-10., 25.) == pytest.approx(15.)
    assert dos.count_stderr(3., 9.) > 0
    if mass == "poly":
        assert dos.info["bsolve_err"] <= 1e-12


def test_complex_kpm_matches_direct_probe_quadratic_forms():
    A, M, _, _ = pencil(12)
    dos = eigen.spectral_density(A, M, hermitian=True, bounds=(-2., 14.), method="kpm",
                                 deg=1, nvec=5, damping=0, seed=101)
    d, U = np.linalg.eigh(M)
    W = (U / np.sqrt(d)) @ U.conj().T
    T = W @ (A - 6 * M) @ W / 8
    rng = np.random.default_rng(101)
    expected = []
    for _ in range(5):
        x = (rng.standard_normal(12) + 1j * rng.standard_normal(12)) / np.sqrt(2)
        expected.append(12 * np.vdot(x, .5 * x - (2 / np.pi) * (T @ x)).real / np.vdot(x, x).real)
    assert dos.count(-2., 6.) == pytest.approx(np.mean(expected))
    assert dos.count_stderr(-2., 6.) == pytest.approx(np.std(expected, ddof=1) / np.sqrt(5))
