"""Mass-orthogonal block eigensolvers on real and complex Hermitian maps."""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen


def known_pencil(complex_data, n=32):
    rng = np.random.default_rng(1234)
    C = rng.standard_normal((n, n))
    if complex_data:
        C = C + 1j*rng.standard_normal((n, n))
    d = np.r_[np.full(3, 1.), np.arange(2., n-1)]
    mass = np.linspace(.4, 1.7, n)
    Q = la.qr(C)[0]
    U = Q / np.sqrt(mass[:, None])
    V = Q * np.sqrt(mass[:, None])
    return (V * d) @ V.conj().T, np.diag(mass), d, U


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("which", ["LA", "SA"])
@pytest.mark.parametrize("form", ["dense", "sparse", "operator"])
def test_generalized_extremes(complex_data, which, form):
    A, M, d, U = known_pencil(complex_data)
    if form == "dense":
        a, b = A, M
    elif form == "sparse":
        a, b = sp.csr_matrix(A), sp.csc_matrix(M)
    else:
        a = LinearOperator(A.shape, matvec=A.__matmul__, dtype=A.dtype)
        b = LinearOperator(M.shape, matvec=M.__matmul__, matmat=M.__matmul__, dtype=M.dtype)
    r = eigen.extreme(a, 3, M=b, which=which, tol=1e-9, seed=5, maxiter=160)
    w, X = r
    assert r.converged and r.nconv == 3
    assert r.info["method"] == "lobpcg" and r.info["mass_products"] > 0
    np.testing.assert_allclose(w, d[:3] if which == "SA" else d[:-4:-1], atol=1e-10)
    np.testing.assert_allclose(X.conj().T @ M @ X, np.eye(3), atol=1e-11)
    np.testing.assert_allclose(r.residuals, la.norm(A @ X - M @ X*w, axis=0), atol=1e-12)
    assert max(r.residuals) <= 1e-9
    if which == "SA":
        np.testing.assert_allclose(la.svdvals(U[:, :3].conj().T @ M @ X), 1., atol=1e-11)


@pytest.mark.parametrize("complex_data", [False, True])
def test_constraints_duplicate_columns_and_preconditioner(complex_data):
    A, M, d, U = known_pencil(complex_data)
    # The supplied guesses span an unrelated, exactly invariant subspace.
    start = U[:, [14, 14, 14]].copy()
    fixed = U[:, [0, 0, 1, 2]]
    widths = []
    inverse = la.inv(A)

    def precondition(X):
        widths.append(X.shape[1])
        X[:] = inverse @ X
        return X

    P = SimpleNamespace(solve=precondition, accepts_blocks=True)
    r = eigen.extreme(A, 3, M=M, v0=start, constraints=fixed, preconditioner=P,
                      tol=1.e-9, seed=4)
    assert r.converged and r.info["constraint_rank"] == 3
    assert r.info["initial_rank"] == 1 and r.info["guard"]
    assert sum(widths) == r.info["preconditioner_products"]
    assert max(widths) > 1
    np.testing.assert_allclose(fixed.conj().T @ M @ r.eigenvectors, 0., atol=1.e-11)
    np.testing.assert_allclose(r.eigenvalues, d[3:6], atol=1.e-10)
    np.testing.assert_allclose(start, U[:, [14, 14, 14]])


def test_default_hermitian_dispatch_and_real_operator():
    A, _, _, _ = known_pencil(True, n=14)
    r = eigen.extreme(A, 2)
    assert r.converged and r.info["method"] == "lobpcg"
    np.testing.assert_allclose(r.eigenvalues, la.eigvalsh(A)[:2])
    diagonal = np.arange(10.)
    calls = []

    def only_real(x):
        assert not np.iscomplexobj(x)
        calls.append(1)
        return diagonal * x
    op = LinearOperator((10, 10), matvec=only_real, dtype=float)
    r = eigen.extreme(op, 2, v0=1j*np.ones(10))
    assert r.converged and len(calls) == r.matvecs
    np.testing.assert_allclose(r.eigenvalues, [0., 1.], atol=1e-10)


@pytest.mark.parametrize("dtype", [float, complex])
def test_block_columns_normalize_independently_at_extreme_scales(dtype):
    v0 = np.ones((12, 2), dtype=dtype)
    v0[::2, 1] = 0.
    v0 *= [1.e308, 1.e-310]
    if dtype is complex:
        v0.imag = v0.real
    v0.setflags(write=False)
    r = eigen.extreme(np.diag(np.arange(12.)), 2, v0=v0)
    assert r.info["initial_rank"] == 2 and r.converged
    np.testing.assert_allclose(r.eigenvalues, [0., 1.], atol=1.e-10)
    np.testing.assert_allclose(r.eigenvectors.conj().T @ r.eigenvectors, np.eye(2), atol=1.e-11)


def test_noninvariant_constraints_report_both_residuals():
    A = np.diag([1., 2., 3.])
    constraint = np.array([1., 1., 0.])
    r = eigen.extreme(A, 1, constraints=constraint)
    assert r.info["reason"] == "projected_only" and not r.converged
    np.testing.assert_allclose(r.eigenvalues, [1.5])
    assert r.info["projected_residuals"][0] <= 1e-8
    np.testing.assert_allclose(r.residuals, [.5])


def test_ill_conditioned_metric_with_nullspace_constraint():
    n = 18
    weights = np.geomspace(1., 1.e10, n)
    d = np.r_[0., 1., 1., np.arange(3., n)]
    M = sp.diags(weights)
    A = sp.diags(d * weights)
    r = eigen.extreme(A, 3, M=M, constraints=np.eye(n)[:, 0],
                      preconditioner=lambda v: v / weights, tol=1e-8, maxiter=150)
    assert r.converged
    w, X = r
    np.testing.assert_allclose(w, d[1:4], atol=1e-10)
    np.testing.assert_allclose(X.T @ (M @ X), np.eye(3), atol=1e-11)
    np.testing.assert_allclose(X[0], 0., atol=1e-12)
    assert np.max(la.norm(A @ X - (M @ X)*w, axis=0)) <= 1e-8


def test_limits_and_rank_stall():
    A = np.diag(np.arange(30.))
    r = eigen.extreme(A, 2, method="lobpcg", maxiter=0)
    assert r.info["reason"] == "iteration_limit" and not r.converged
    assert r.info["iterations"] == 0
    r = eigen.extreme(A, 2, preconditioner=lambda v: 0.*v)
    assert not r.converged and r.info["reason"] == "rank_deficient"
    r = eigen.extreme(A, 2, v0=np.eye(30)[:, :2], maxiter=0, check_multiplicity=False)
    assert r.converged and r.nconv == 2
    r = eigen.extreme(A, 2, v0=np.zeros((30, 2)), maxiter=100)
    assert r.converged and r.info["initial_rank"] == 0


@pytest.mark.parametrize("options", [
    dict(M=np.eye(4)), dict(M=np.diag([1., 1., -1.])),
    dict(M=np.ones((3, 3))), dict(constraints=np.eye(3)),
    dict(v0=np.ones((3, 4))), dict(v0=[np.nan, 1., 2.]),
    dict(which="LM"), dict(m=2), dict(k=4), dict(k=3), dict(maxiter=-1),
    dict(check_multiplicity="false"), dict(allow_dense=1),
])
def test_lobpcg_bad_input(options):
    with pytest.raises((TypeError, ValueError)):
        eigen.extreme(np.eye(3), method="lobpcg", **dict({"k": 2}, **options))


def test_reject_incompatible_operators():
    with pytest.raises(ValueError, match="Hermitian"):
        eigen.extreme(np.array([[1., 2.j], [2.j, 1.]]), 1)
    with pytest.raises(ValueError, match="lobpcg"):
        eigen.extreme(np.eye(3), 1, method="trlan", M=np.eye(3))
    with pytest.raises(TypeError, match="float64"):
        eigen.extreme(LinearOperator((3, 3), matvec=lambda v: v, dtype=np.complex64), 1)
    bad_mass = LinearOperator((8, 8), matvec=lambda x: -x, dtype=float)
    with pytest.raises(ValueError, match="positive definite"):
        eigen.extreme(sp.eye(8), 2, M=bad_mass)
    with pytest.raises(ValueError, match="preconditioner"):
        eigen.extreme(np.diag(np.arange(8.)), 2, preconditioner=lambda v: v[:-1])


@pytest.mark.parametrize("as_mass", [True, False])
def test_nonhermitian_matrix_free_projection(as_mass):
    # A and M can have the *same* invalid complex phase. The original
    # equation then has zero residual even though Xᴴ M X is not a metric.
    bad = LinearOperator((9, 9), matvec=lambda x: (1.+1.j)*x, dtype=complex)
    with pytest.raises(ValueError, match="Hermitian"):
        eigen.extreme(bad, 2, M=bad if as_mass else None, method="lobpcg")
    declared = SimpleNamespace(shape=(9, 9), dtype=float, matvec=lambda x: x, is_hermitian=False)
    with pytest.raises(ValueError, match="Hermitian"):
        eigen.extreme(np.eye(9), 2, M=declared)


def test_indefinite_hermitian_zero_rayleigh_quotient():
    # A tiny imaginary rounding error on a vanishing projection must not
    # invalidate a true Hermitian indefinite operator.
    A = np.diag([-1., 1., 2., 5.])
    x = np.array([.6+.8j, -.8+.6j, 0., 0.])
    r = eigen.extreme(A, 1, v0=x, check_multiplicity=False)
    assert r.converged and r.info["orthogonality_error"] < 1.e-12
    np.testing.assert_allclose(r.eigenvalues, [-1.])


@pytest.mark.parametrize("complex_data", [False, True])
def test_repeated_zero_next_to_a_wide_spectrum(complex_data):
    # A converged vector must not disturb the search for the remaining ones.
    n = 22
    for seed in range(3):
        rng = np.random.default_rng(seed)
        C = rng.standard_normal((n, n))
        if complex_data:
            C = C + 1j*rng.standard_normal((n, n))
        Q = la.qr(C)[0]
        A = (Q * np.r_[np.zeros(n//2), np.geomspace(1e-3, 1e3, n//2)]) @ Q.conj().T
        r = eigen.extreme((A + A.conj().T)/2, 3, method="lobpcg", maxiter=1000, seed=seed)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-9)
