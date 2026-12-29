"""Extreme operators, product budgets and multiplicity checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen


@pytest.mark.parametrize("which", ["SA", "LA"])
@pytest.mark.parametrize("form", ["dense", "sparse", "operator"])
def test_extreme_pairs(which, form):
    values = np.array([1., 1., 1., 2., 2.00001, *range(3, 29)])
    q = np.linalg.qr(np.random.default_rng(18).normal(size=(len(values), len(values))))[0]
    A = (q * values) @ q.T
    M = {"dense": A, "sparse": sp.csc_matrix(A),
         "operator": LinearOperator(A.shape, matvec=A.__matmul__, dtype=float)}[form]
    res = eigen.extreme(M, 3, which=which, m=14, seed=3, tol=1e-9)
    w, V = res
    assert isinstance(res, eigen.EigResult) and isinstance(res, eigen.ExtremeResult)
    assert res.converged and res.nconv == 3 and res.restarts >= 1
    assert res.matvecs <= res.info["budget"]
    np.testing.assert_allclose(w, values[:3] if which == "SA" else values[:-4:-1], atol=1e-10)
    np.testing.assert_allclose(V.T @ V, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(res.residuals, np.linalg.norm(A @ V - V*w, axis=0), atol=1e-12)
    if which == "SA":
        np.testing.assert_allclose(V @ V.T, q[:, :3] @ q[:, :3].T, atol=2e-9)


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
def test_positive_absolute_tolerance_below_machine_epsilon(method):
    scale = 1.e-20
    d = np.arange(25.)
    tol = scale*1.e-8
    r = eigen.extreme(np.diag(scale*d), 3, method=method, tol=tol)
    assert r.converged and r.info["tol"] == tol
    w, V = r
    np.testing.assert_allclose(w/scale, d[:3], atol=1.e-10, rtol=0.)
    assert max(np.linalg.norm(d[:, None]*V - V*(w/scale), axis=0)) <= 1.e-8
    assert max(r.residuals) <= tol
    zero = eigen.extreme(np.zeros((6, 6)), 1, method=method, tol=0.)
    assert zero.converged and zero.info["tol"] == np.finfo(float).eps


@pytest.mark.parametrize("scale", [1.e-200, 1.e200])
def test_trlan_avoids_squaring_extreme_lengths(scale):
    d = np.arange(25.)
    result = eigen.extreme(np.diag(scale*d), 3, m=9, tol=scale*1.e-8)
    assert result.converged and result.info["multiplicity"] == "independent_search"
    assert result.matvecs <= result.info["budget"]
    w, V = result
    np.testing.assert_allclose(w/scale, d[:3], atol=1.e-10, rtol=0.)
    reference = np.linalg.norm(d[:, None]*V - V*(w/scale), axis=0)
    np.testing.assert_allclose(result.residuals/scale, reference, atol=1.e-14)
    assert max(reference) <= 1.e-8


def test_dense_symmetrization_preserves_large_finite_entries():
    A = np.diag([1.05e308, 1.12e308])
    r = eigen.extreme(A, 1, allow_dense=True, m=2, tol=1.e300)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, [A[0, 0]])


@pytest.mark.parametrize("check", [True, False])
def test_single_step_cycles_can_retain_the_requested_pairs(check):
    d = np.arange(6.)
    products = []

    def action(x):
        products.append(x.copy())
        return d*x

    A = LinearOperator((6, 6), matvec=action, dtype=float)
    r = eigen.extreme(A, 3, m=1, tol=1e-8, maxiter=100, check_multiplicity=check)
    assert r.converged and r.nconv == 3
    assert len(products) == r.matvecs <= r.info["budget"] == 100
    np.testing.assert_allclose(r.eigenvalues, d[:3], atol=1.e-10)
    np.testing.assert_allclose(d[:, None]*r.eigenvectors, r.eigenvectors*d[:3], atol=1.e-8)


def test_zero_residual_at_smallest_positive_tolerance():
    tol = np.nextafter(0., 1.)
    r = eigen.extreme(np.zeros((20, 20)), 3, tol=tol, m=4, maxiter=10)
    assert r.converged and r.info["tol"] == tol
    np.testing.assert_array_equal(r.residuals, np.zeros(3))


def test_budget_includes_final_verification():
    a = np.arange(50., dtype=float)
    calls = []
    buf = np.zeros_like(a)

    def mv(x):
        calls.append(1)
        buf[:] = x * a
        return buf

    op = SimpleNamespace(matvec=mv, shape=(50, 50), dtype=float)
    short = eigen.extreme(op, 3, m=6, maxiter=1, tol=1e-12)
    assert len(calls) == short.matvecs == 6
    assert short.info["reason"] == "verification_budget"
    assert not short.converged and short.residuals is None and short.nconv == 0
    calls.clear()
    start = np.r_[np.zeros(5), np.ones(45)] * 1.e300
    full = eigen.extreme(op, 3, v0=start, m=15, maxiter=80, tol=1e-9)
    assert len(calls) == full.matvecs <= 15 * 80
    assert full.converged and full.info["multiplicity"] == "independent_search"
    np.testing.assert_allclose(full.eigenvalues, [0, 1, 2], atol=1e-9)
    assert all(full.residuals <= 1e-9)


def test_dense_opt_in_and_scalar():
    calls = []
    A = SimpleNamespace(shape=(3, 3), dtype=float, matvec=lambda x: calls.append(None) or -x)
    for kw in (dict(k=3), dict(k=1, m=3)):
        with pytest.raises(ValueError, match="allow_dense"):
            eigen.extreme(A, **kw)
    assert not calls
    r = eigen.extreme(A, 3, allow_dense=True)
    assert r.converged and r.info["dense"] and len(calls) == r.matvecs
    np.testing.assert_allclose(r.eigenvalues, -1)
    np.testing.assert_allclose(eigen.extreme([[7.]], 1).eigenvalues, [7.])
    with pytest.raises(ValueError, match="nonzero"):
        eigen.extreme([[7.]], 1, v0=[0.])
    r = eigen.extreme(np.diag([1., 2., 3.]), 2)
    assert r.converged and not r.info["dense"]


@pytest.mark.parametrize("options", [
    dict(k=0), dict(k=True), dict(k=7), dict(k=2, which="LM"),
    dict(k=1, method="unknown"), dict(k=1, tol=np.nan), dict(k=2, m=0),
    dict(k=2, tr_factor=1.1), dict(k=2, seed=-2), dict(k=1, maxiter=-3),
    dict(k=1, allow_dense=1), dict(k=1, check_multiplicity="true"),
])
def test_option_checks(options):
    with pytest.raises((TypeError, ValueError)):
        eigen.extreme(sp.eye(6), **options)


def test_operator_checks():
    with pytest.raises(TypeError, match="shape"):
        eigen.extreme(lambda x: x, 3)
    with pytest.raises(ValueError, match="symmetric"):
        eigen.extreme(np.array([[1., 2.], [3., 4.]]), 1)
    fake = SimpleNamespace(shape=(4, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="square"):
        eigen.extreme(fake, 2)
    fake.shape = (4, 4)
    with pytest.raises(TypeError, match="matvec"):
        eigen.extreme(fake, 2)
    fake.matvec = lambda x: x
    fake.is_symmetric = False
    with pytest.raises(ValueError, match="symmetric"):
        eigen.extreme(fake, 2)
    fake.is_symmetric = True
    fake.dtype = np.float32
    with pytest.raises(TypeError, match="float64"):
        eigen.extreme(fake, 2)
    fake.dtype = np.complex128
    with pytest.raises(TypeError, match="real"):
        eigen.extreme(fake, 2, method="trlan")
    fake.dtype = float
    fake.matvec = lambda x: 1j * x
    with pytest.raises(TypeError, match="real"):
        eigen.extreme(fake, 2)
    fake.layout = object()
    with pytest.raises(TypeError, match="row-distributed"):
        eigen.extreme(fake, 2)
