# SPDX-License-Identifier: LGPL-2.1-only
"""Numerical and input edge cases for real symmetric eigensolvers."""
import subprocess
import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import schurilu.eigen as ae
from schurilu.eigen import evsl_tools as et
from schurilu.eigen.linalg import trlan


def check_pairs(result, values, A, M=None):
    """Check multiplicity before tolerances, then the original pencil."""
    w, X = result
    assert w.shape == (len(values),), (w.shape, len(values))
    np.testing.assert_allclose(w, values, atol=1e-11, rtol=1e-10)
    assert X.shape == (A.shape[0], len(values))
    MX = X if M is None else M @ X
    np.testing.assert_allclose(X.T @ MX, np.eye(len(w)), atol=1e-9)
    actual = np.linalg.norm(A @ X - MX * w, axis=0)
    np.testing.assert_allclose(actual, result.residuals, atol=1e-12)
    assert np.all(actual <= result.info.get("tol", 1e-9)), actual


def test_full_band_trace_cancellation():
    A = 2 * sp.eye(100, format="csr")
    r = ae.evsl(A, a=1, b=3)
    assert r.info["slice_results"][0].converged
    check_pairs(r, np.full(100, 2.), A)


@pytest.mark.parametrize("method", ["PLanN", "RLanN"])
def test_explicit_identity_mass(method):
    A = sp.diags(np.arange(1., 11.))
    M = sp.eye(10)
    r = ae.evsl(A, M, 2., 5., method)
    check_pairs(r, np.arange(2., 6.), A, M)


def test_residual_on_the_original_pencil():
    A = 1.e8 * ae.utils.laplacian(40)
    M = 1.e8 * sp.eye(40)
    r = ae.evsl(A, M, 1., 2., "PSI", tol=1e-10, dos="kpm", dos_deg=30, dos_nvec=2)
    w = ae.utils.laplacian_eigenvalues(40, interval=(1., 2.))
    assert r.info["tol"] == 1.e-10
    check_pairs(r, w, A, M)


def test_no_false_convergence_near_the_roundoff_limit():
    A = 1.e10 * ae.utils.laplacian(40)
    M = 1.e10 * sp.eye(40)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        r = ae.evsl(A, M, 1., 2., "PSI", tol=1e-10, dos="kpm", dos_deg=30, dos_nvec=2, seed=2)
    actual = np.linalg.norm(A @ r.eigenvectors - (M @ r.eigenvectors) * r.eigenvalues, axis=0)
    assert np.all(actual < r.info["tol"]), actual
    exact = ae.utils.laplacian_eigenvalues(40, interval=(1., 2.))
    if r.info["slice_results"][0].converged:
        check_pairs(r, exact, A, M)
    else:
        assert any("stopped before convergence" in str(w.message) for w in caught)


def test_merging_keeps_converged_repeated_vectors():
    A = ae.utils.laplacian(30, 30)
    r = ae.evsl(A, a=.4, b=1., method="PSI", nslices=3)
    w = ae.utils.laplacian_eigenvalues(30, 30, interval=(.4, 1.))
    check_pairs(r, w, A)


@pytest.mark.parametrize("d", [np.full(12, 2.), np.arange(11.)], ids=["scalar", "midpoint"])
def test_psi_preserves_the_midpoint(d):
    A = sp.diags(d)
    r = ae.evsl(A, a=d.min()-1, b=d.max()+1, method="PSI", max_its=1)
    check_pairs(r, d, A)


def test_small_complement_is_actually_checked():
    d = np.sort(np.random.default_rng(22).uniform(-1., 1., 48))
    A = sp.diags(d)
    r = ae.evsl(A, a=.044, b=.054, method="PSI", dos_nvec=2, dos_deg=8, max_deg=100)
    check_pairs(r, d[(d >= .044) & (d <= .054)], A)


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI"])
def test_matrix_free_empty_interior_gap(method):
    A = sp.diags(np.arange(1., 11.))
    r = ae.evsl(lambda x: A @ x, n=10, a=1.2, b=1.5, method=method)
    check_pairs(r, [], A)


@pytest.mark.parametrize("kind", ["callable", "LinearOperator", "declared_float"])
def test_matrix_free_complex_input_is_rejected(kind):
    C = np.array([[2., -1j], [1j, 2.]])
    if kind == "LinearOperator":
        op = sp.linalg.aslinearoperator(C)
    elif kind == "declared_float":
        op = sp.linalg.LinearOperator(C.shape, matvec=lambda x: C @ x, dtype=float)
    else:
        op = C.__matmul__
    with pytest.raises(TypeError, match="complex"):
        ae.evsl(op, n=2, a=0., b=4., dos_nvec=2, dos_deg=4)


@pytest.mark.parametrize("kind", [et.RatFilter, et.LSRatFilter])
def test_filter_reuse_follows_the_pencil(kind):
    filt = kind(0., 2.)
    for first in (1., 4.):
        d = np.arange(first, first + 3)
        pencil = et.Pencil(sp.diags(d))
        np.testing.assert_allclose(filt.apply(pencil, np.ones(3)), filt(d), atol=1e-12)


@pytest.mark.parametrize("method", ["PLanR", "RLanR"])
def test_restart_honours_the_iteration_limit(method):
    A = sp.diags(np.arange(40.))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = ae.evsl(A, a=1., b=20., method=method, nev=4, mlan=20,
                    max_its=1, complete=False, dos_nvec=2, dos_deg=10)
    assert r.info["slice_results"][0].matvecs <= 1


def test_trlan_last_ritz_vectors_belong_to_the_last_basis():
    A = np.diag(np.arange(1., 21.))
    r = trlan(lambda x: A @ x, 20, 2, m=5, maxiter=1)
    assert not r.converged
    X = r.eigenvectors
    np.testing.assert_allclose(X.T @ X, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(X.T @ A @ X, np.diag(r.eigenvalues), atol=1e-12)


def test_schurcheb_closed_interval():
    A = np.array([[2., -1.], [-1., 2.]])
    r = ae.schurcheb(A, a=0., b=1., neig=1, nnode=4, partition=([0, 1], [0, 1]))
    assert abs(r.info["ritz_values"][0] - 1.) < 1e-13
    check_pairs(r, [1.], A)


def test_check_dd_does_not_require_invertibility_at_zero():
    # Odd zero-diagonal path with spectrum in (-2, 2), plus a positive block.
    A = sp.diags([np.ones(803), np.r_[np.zeros(401), np.full(403, 3.)], np.ones(803)],
                 [-1, 0, 1], format="csr")
    partition = (np.r_[0:401, 403:804, 401:403], [0, 401, 802])
    r = ae.schurcheb(A, a=-2.5, b=-2.1, neig=2, nnode=2, ndom=2,
                     check_dd=True, partition=partition)
    check_pairs(r, [], A)


@pytest.mark.parametrize("method", ["lanczos", "kpm"])
def test_count_single_point(method):
    A = 2 * sp.eye(10)
    assert ae.eigenvalue_count(A, a=1, b=3, method=method) == pytest.approx(10)


def test_gaussian_count_keeps_tails_in_a_wide_interval():
    d = ae.exact_density([1., 2.], (1., 2.))
    expected = np.diff(d.cumulative(np.array([0., 3.])))[0]
    assert expected == pytest.approx(2.)
    assert d.count(0., 3.) == pytest.approx(expected)


@pytest.mark.parametrize("base", [0, 1])
def test_complex_matrix_market_is_not_silently_projected_to_real(tmp_path, base):
    p = tmp_path / "complex.mtx"
    p.write_text("%%MatrixMarket matrix coordinate complex hermitian\n2 2 3\n"
                 f"{base} {base} 2 0\n{base+1} {base+1} 2 0\n{base+1} {base} 0 1\n")
    with pytest.raises((TypeError, ValueError)):
        ae.utils.mmread(p, index_base=base)


def test_mm0_rejects_incomplete_entries(tmp_path):
    p = tmp_path / "truncated.mtx"
    p.write_text("%%MatrixMarket matrix coordinate real symmetric\n2 2 4\n0 0 2\n1 1 3\n")
    with pytest.raises(ValueError):
        ae.utils.mmread(p, index_base=0)


def test_mm0_zero_entries(tmp_path):
    p = tmp_path / "zero.mtx"
    p.write_text("%%MatrixMarket matrix coordinate real symmetric\n2 2 0\n")
    A = ae.utils.mmread(p, index_base=0)
    assert A.shape == (2, 2) and A.nnz == 0


def test_mm0_missing_dimensions_terminates(tmp_path):
    p = tmp_path / "missing.mtx"
    p.write_text("%%MatrixMarket matrix coordinate real symmetric\n% missing size\n")
    code = """import sys
from schurilu.eigen.utils import mmread
try:
    mmread(sys.argv[1], index_base=0)
except ValueError:
    sys.exit(0)
sys.exit(1)
"""
    try:
        subprocess.run([sys.executable, "-c", code, str(p)], check=True, timeout=30)
    except subprocess.TimeoutExpired:
        pytest.fail("MM0 reader did not stop at EOF")


def test_outside_spectrum_diagnostics():
    r = ae.evsl(sp.diags(np.arange(1., 11.)), a=12., b=14.)
    assert len(r) == 0
    assert r.info["matvecs"] >= 0 and r.info["solves"] >= 0
    assert r.info["dos"] == "lanczos"


def test_trlan_identity_does_not_overwrite_the_basis():
    r = trlan(lambda x: x, 12, 3)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, 1.0)
    np.testing.assert_allclose(r.eigenvectors.T @ r.eigenvectors, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("n", [3, 12])
def test_trlan_checks_vectors_before_casting_or_orthogonalizing(n):
    with pytest.raises(TypeError, match="real"):
        trlan(lambda x: x * 1j, n, 2)
    with pytest.raises(ValueError, match="finite"):
        trlan(lambda x: np.full_like(x, np.nan), n, 2)
    with pytest.raises(ValueError, match="shape"):
        trlan(lambda x: x[:, None], n, 2)
    with pytest.raises(ValueError, match="nonzero"):
        trlan(lambda x: x, n, 2, v0=np.zeros(n))
    result = trlan(lambda x: np.broadcast_to(0, (n,)), n, 2)
    np.testing.assert_array_equal(result.eigenvalues, np.zeros(2))


@pytest.mark.parametrize("opts", [dict(maxiter=0), dict(m=0), dict(tr_factor=1.1), dict(tol=np.nan)])
def test_trlan_rejects_invalid_controls(opts):
    with pytest.raises(ValueError):
        trlan(lambda x: x, 10, 1, **opts)


def test_evsl_rejects_complex_start_before_casting():
    with pytest.raises(TypeError, match="complex"):
        ae.evsl(np.eye(8), v0=np.ones(8) + 1j)


def test_operator_nonfinite_result_and_wrong_mass_solve_length():
    with pytest.raises(ValueError, match="finite"):
        ae.evsl(lambda x: np.full_like(x, np.nan), n=8)
    with pytest.raises(ValueError, match="callback returned"):
        ae.evsl(np.diag(np.arange(1., 9.)), np.eye(8), a=1.5, b=5.5,
                bsolve=lambda x: 1., bsqrt=lambda x: x)


@pytest.mark.parametrize("which,sign", [("SA", 1.), ("LA", -1.)])
def test_trlan_checks_repeated_extremes_after_apparent_convergence(which, sign):
    # A single Krylov start can converge to one copy of zero, then 1 and 2.
    a = sign * np.r_[np.zeros(3), np.arange(1., 48.)]
    calls = []

    def op(x):
        calls.append(1)
        return a * x

    r = trlan(op, a.size, 3, which=which, m=15, tol=1e-10)
    assert r.converged and r.nconv == 3
    assert len(calls) == r.matvecs <= 100 * 15
    np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-10)
    X = r.eigenvectors
    np.testing.assert_allclose(X.T @ X, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(a[:, None] * X, 0., atol=1e-10)


def test_trlan_rechecks_intermediate_multiplicity_in_both_directions():
    rng = np.random.default_rng(2)
    a = np.r_[-2., -1., -1., -1., np.arange(20.), 34., 34., 35.]
    Q, _ = np.linalg.qr(rng.normal(size=(a.size, a.size)))
    A = (Q * a) @ Q.T
    for which, target in [("SA", a[:5]), ("LA", a[::-1][:5])]:
        r = trlan(lambda x: A @ x, a.size, 5, which=which, m=13, tol=1e-9)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, target, atol=1e-10)
        X = r.eigenvectors
        np.testing.assert_allclose(A @ X, X * target, atol=1e-9)


def test_trlan_multiplicity_checks_respect_budget_and_preserve_last_vectors():
    a = np.arange(20.)
    v0 = np.eye(20)[0]
    r = trlan(lambda x: a * x, len(a), 1, m=4, v0=v0, maxiter=1, tol=1e-10)
    assert r.matvecs == 4 and r.nconv == 1 and not r.converged
    X = r.eigenvectors
    np.testing.assert_allclose(X.T @ X, np.eye(1), atol=1e-12)
    np.testing.assert_allclose(X.T @ (a[:, None] * X), np.diag(r.eigenvalues), atol=1e-12)
    with pytest.raises(TypeError, match="check_multiplicity"):
        trlan(lambda x: a * x, len(a), 3, check_multiplicity="no")


@pytest.mark.parametrize("scale", [1.e-200, 1.e200])
def test_trlan_normalizes_extreme_finite_initial_vectors(scale):
    a = np.arange(30.)
    initial = np.zeros(30)
    initial[0] = scale
    seen = []

    def op(x):
        seen.append(x.copy())
        return a * x

    r = trlan(op, a.size, 1, m=8, v0=initial, check_multiplicity=False)
    assert r.converged
    np.testing.assert_array_equal(seen[0], np.eye(30)[0])
    assert initial[0] == scale
    np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-10)


def test_duplicate_zero_on_slice_boundary_preserves_multiplicity():
    from schurilu.eigen._evsl.solver import _merge

    # The same null space arrives from adjacent slices with very different
    # relative rounding errors, the two copies span only two dimensions.
    V = np.eye(3)[:, :2]
    W = V @ np.array([[1., 1.], [-1., 1.]]) / np.sqrt(2)
    mu, X = _merge(np.diag([0., 0., 1.]), lambda x: x,
                   [np.array([1e-37, 2e-36]), np.array([1e-32, 4e-31])],
                   [V, W], 3, 1.)
    np.testing.assert_allclose(mu, [0., 0.], atol=1e-15)
    np.testing.assert_allclose(X @ X.T, V @ V.T, atol=1e-15)
