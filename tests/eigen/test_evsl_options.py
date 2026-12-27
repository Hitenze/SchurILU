# SPDX-License-Identifier: LGPL-2.1-only
"""EVSL options from the original drivers: user start vector (vinit)."""

import numpy as np
import pytest

import schurilu.eigen as ae
from schurilu.eigen._evsl.solver import _StartVector

from ._problems import fem_2d, laplacian, reference


def test_start_vector_generator():
    rng = np.random.default_rng(3)
    v0 = np.arange(1.0, 6.0)
    s = _StartVector(rng, v0)
    np.testing.assert_array_equal(s.standard_normal(5), v0)
    assert not np.array_equal(s.standard_normal(5), v0)       # only the first draw
    s = _StartVector(np.random.default_rng(3), v0)
    X = s.standard_normal((5, 3))
    np.testing.assert_array_equal(X[:, 0], v0)
    assert s.integers(10) >= 0                                # other methods pass through


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI", "RLanN"])
def test_user_start_vector(method):
    A = laplacian(16, 15)
    w = reference(A)
    a, b = 0.5 * (w[20] + w[21]), 0.5 * (w[55] + w[56])
    ex = w[(w >= a) & (w <= b)]
    v0 = np.ones(A.shape[0])
    r1 = ae.evsl(A, None, a, b, method, 2, v0=v0, seed=1)
    r2 = ae.evsl(A, None, a, b, method, 2, v0=v0, seed=1)
    np.testing.assert_allclose(r1.eigenvalues, ex, rtol=1e-10)
    np.testing.assert_array_equal(r1.eigenvalues, r2.eigenvalues)
    r3 = ae.evsl(A, None, a, b, method, 2, seed=1)
    assert r3.eigenvalues.size == ex.size
    with pytest.raises(ValueError, match="v0"):
        ae.evsl(A, None, a, b, method, v0=np.zeros(A.shape[0]))


def test_user_start_vector_generalized_scaled():
    K, M = fem_2d(14, 12)
    w = reference(K, M)
    a, b = 0.5 * (w[10] + w[11]), 0.5 * (w[40] + w[41])
    ex = w[(w >= a) & (w <= b)]
    v0 = np.random.default_rng(5).standard_normal(K.shape[0])
    for kw in (dict(), dict(bsolve="poly"), dict(diag_scale=False)):
        r = ae.evsl(K, M, a, b, "PLanN", 2, v0=v0, **kw)
        np.testing.assert_allclose(r.eigenvalues, ex, rtol=1e-9)


@pytest.mark.parametrize("hermitian", [False, True])
def test_common_pencil_scale_does_not_exhaust_directions(hermitian):
    d = np.arange(12.)
    scale = 1.e-24
    M = scale*np.eye(len(d))
    r = ae.evsl(scale*np.diag(d), M, 3., 6., diag_scale=False, hermitian=hermitian,
                dos_nvec=2, dos_deg=6)
    assert r.info["slice_results"][0].converged
    np.testing.assert_allclose(r.eigenvalues, d[3:7], atol=1.e-12)
    V = r.eigenvectors*np.sqrt(scale)
    np.testing.assert_allclose(V.conj().T @ V, np.eye(4), atol=1.e-12)
    np.testing.assert_allclose(d[:, None]*V, V*r.eigenvalues, atol=1.e-12)


@pytest.mark.parametrize("method", ["PLanN", "PSI"])
def test_hermitian_interval_extreme_start(method):
    d = np.arange(12.)
    start = np.full(len(d), 1.e200 + 1.e200j)
    start.setflags(write=False)
    r = ae.evsl(np.diag(d), a=3., b=6., method=method, hermitian=True, v0=start,
                dos_nvec=2, dos_deg=6)
    assert r.info["slice_results"][0].converged
    np.testing.assert_allclose(r.eigenvalues, d[3:7], atol=1.e-10)


# -- least-squares rational filter (EVSL find_ratf) ------------------------------
from schurilu.eigen._evsl._lsrat import LSRatFilter  # noqa: E402


@pytest.mark.parametrize("num,pw,rule", [(1, 2, "midpoint"), (2, 2, "midpoint"),
                                         (3, 1, "gauss"), (1, 4, "midpoint")])
def test_ls_rational_filter_shape(num, pw, rule):
    f = LSRatFilter(2.0, 5.0, num, pw, rule)
    np.testing.assert_allclose(f(np.array([2.0, 5.0])), 0.5, rtol=1e-10)
    inside = f(np.linspace(2.0, 5.0, 3001)[1:-1])
    outside = f(np.r_[np.linspace(-200.0, 2.0, 4000)[:-1], np.linspace(5.0, 200.0, 4000)[1:]])
    assert inside.min() >= 0.5 - 1e-10 and outside.max() < 0.5
    assert f(3.5) > 1.0                       # L-S filters amplify the wanted part


def test_ls_rational_one_pole_is_cauchy():
    # one simple pole at i: the L-S fit is the mid-point Cauchy filter 1/(1+t^2)
    f = LSRatFilter(-1.0, 1.0, 1, 1)
    t = np.linspace(-5, 5, 101)
    np.testing.assert_allclose(f(t), 1.0 / (1.0 + t * t), atol=1e-8)


@pytest.mark.parametrize("method", ["RLanN", "RLanR"])
@pytest.mark.parametrize("gen", [False, True])
def test_evsl_with_ls_rational_filter(method, gen):
    K, M = fem_2d(18, 16)
    A, B = (K, M) if gen else (K, None)
    w = reference(A, B)
    a, b = 0.5 * (w[30] + w[31]), 0.5 * (w[90] + w[91])
    ex = w[(w >= a) & (w <= b)]
    for kw in (dict(), dict(num_poles=2, pole_pow=2), dict(num_poles=3, pole_pow=1,
                                                         pole_rule="gauss")):
        r = ae.evsl(A, B, a, b, method, 2, rational="ls", **kw)
        np.testing.assert_allclose(r.eigenvalues, ex, rtol=1e-9)
    with pytest.raises(ValueError, match="rational"):
        ae.evsl(A, B, a, b, method, rational="cauchy")
