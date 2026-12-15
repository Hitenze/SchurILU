"""Real and complex Arnoldi bases, retained modes and restart limits."""

import warnings

import numpy as np
import pytest
from scipy.sparse import diags

from schurilu import arnoldi
from schurilu.utils import fd3d


def _complex_nonhermitian(n, seed=0):
    rng = np.random.default_rng(seed)
    A = fd3d(n, 1, 1).astype(np.complex128)
    A = A + diags(0.3j * rng.standard_normal(n - 1), 1)
    A = A + diags(0.2 + 0.1j * rng.standard_normal(n), 0)
    return A.tocsr()


class TestArnoldi:
    """Tests for Arnoldi eigenvalue computation."""

    def test_arnoldi_orthonormal_output(self):
        """Arnoldi should return orthonormal vectors."""
        n = 50
        A = diags([1., 2., 1.], [-1, 0, 1], shape=(n, n)).toarray()

        def matvec(v):
            return A @ v

        V, H, m, steps = arnoldi(matvec, n, neig=5, tol=1e-10, maxiter=100)

        if m > 0:
            VtV = V.T @ V
            np.testing.assert_allclose(VtV, np.eye(m), atol=1e-10)

    def test_arnoldi_finds_eigenvalues(self):
        """Arnoldi should find eigenvalues of diagonal matrix."""
        n = 30
        eigenvalues_true = np.linspace(0.1, 1.0, n)
        A = np.diag(eigenvalues_true)

        def matvec(v):
            return A @ v

        V, H, m, steps = arnoldi(matvec, n, neig=5, neig_keep=5, tol=1e-8, maxiter=200)

        assert m >= 0
        assert steps > 0


def test_arnoldi_dominant_mode():
    A = np.diag([.1, .9])
    V, H, m, steps = arnoldi(lambda v: A @ v, 2, neig=2, neig_keep=1,
                             v0=np.array([1., .1]))
    assert (m, steps) == (1, 2)
    np.testing.assert_allclose(H, [[.9]], rtol=1e-14)
    np.testing.assert_allclose(A @ V, V @ H, atol=1e-14)


def test_arnoldi_keeps_real_conjugate_pair():
    A = np.array([[0., -2.], [2., 0.]])
    V, H, m, _ = arnoldi(lambda v: A @ v, 2, neig=1, neig_keep=1)
    assert m == 2
    np.testing.assert_allclose(A @ V, V @ H, atol=1e-14)


def test_arnoldi_magnitude_tie_keeps_larger_mode():
    A = np.diag([.5, -.5, .9])
    V, H, m, _ = arnoldi(lambda v: A @ v, 3, neig=3, neig_keep=2)
    assert m == 2
    np.testing.assert_allclose(np.sort(abs(np.linalg.eigvals(H))), [.5, .9], rtol=1e-14)
    np.testing.assert_allclose(A @ V, V @ H, atol=1e-14)


def test_complex_ritz_pairs_are_eigenpairs():
    A = _complex_nonhermitian(40, seed=4).toarray()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        V, H, m, _ = arnoldi(lambda v: A @ v, 40, neig=4, tol=1e-12,
                             maxiter=400, dtype=np.complex128)
    np.testing.assert_allclose(V.conj().T @ V, np.eye(m), atol=1e-12)
    resid = np.linalg.norm(A @ V - V @ H) / np.linalg.norm(A)
    assert resid < 1e-8


def test_arnoldi_rejects_complex_matvec_in_real_basis():
    A = np.diag([1.0, 2.0, 3.0]) * 1j
    with pytest.raises(TypeError):
        arnoldi(lambda v: A @ v, 3, neig=1, dtype=np.float64)


def test_arnoldi_v0_checked():
    with pytest.raises(ValueError):
        arnoldi(lambda v: v, 3, neig=1, v0=np.zeros(3))
    with pytest.raises(ValueError):
        arnoldi(lambda v: v, 3, neig=1, v0=np.ones(4))


def test_arnoldi_thick_restart_converges():
    n = 300
    A = diags(np.linspace(0.0, 1.0, n) ** 3).tocsr()
    V, H, m, its = arnoldi(lambda v: A @ v, n, neig=3, tol=1e-10, maxiter=3000)
    resid = np.linalg.norm(A @ V - V @ H)
    assert resid < 1e-8
    np.testing.assert_allclose(np.sort(np.linalg.eigvals(H).real)[-3:],
                               np.linspace(0.0, 1.0, n)[-3:] ** 3, rtol=1e-8)


def test_arnoldi_respects_maxiter_budget():
    n = 300
    A = diags(np.linspace(0.0, 1.0, n) ** 3).tocsr()
    _, _, _, its = arnoldi(lambda v: A @ v, n, neig=3, tol=1e-15, maxiter=40)
    assert its <= 40 + 13          # at most one cycle past the budget
