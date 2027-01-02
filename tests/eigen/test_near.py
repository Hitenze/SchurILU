# SPDX-License-Identifier: LGPL-2.1-only
import warnings

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, aslinearoperator, splu

from schurilu import eigen
from schurilu.eigen import _near
from schurilu.eigen._params import check_spd
from schurilu.utils import fd3d


def random_pencil(nx, ny, seed):
    """SPD pencil with random weights on the 5-point grid graph."""
    rng = np.random.default_rng(seed)
    r, c = sp.triu(fd3d(nx, ny), 1).nonzero()
    n = nx * ny

    def spd(scale, shift):
        v = -rng.uniform(0.2, 1.0, r.size) * scale
        W = sp.coo_matrix((np.r_[v, v], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
        d = np.asarray(abs(W).sum(axis=1)).ravel() + rng.uniform(0.0, shift, n)
        return (W + sp.diags(d)).tocsr()

    return spd(1.0, 0.5), spd(0.2, 1.0)


def pencil(n=42):
    rng = np.random.default_rng(106)
    Q = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
    d = np.linspace(.65, 1.35, n)
    w = np.arange(n, dtype=float)
    w[7] = 6.
    return (Q * (w*d)) @ Q.conj().T, (Q * d) @ Q.conj().T, w, Q


@pytest.mark.parametrize("mass", [False, True])
def test_near_known_generalized_interior(mass):
    A, M = random_pencil(12, 9, seed=21)
    M = M if mass else None
    w = la.eigvalsh(A.toarray(), None if M is None else M.toarray())
    shift, k = .7 * w[45] + .3 * w[46], 5
    expected = np.sort(w[np.argsort(abs(w - shift))[:k]])
    r = eigen.near(A, k, shift, M=M)
    assert r.info["converged"] and r.info["nconv"] == k
    np.testing.assert_allclose(r.eigenvalues, expected, rtol=0, atol=1e-10)
    V = r.eigenvectors
    MV = V if M is None else M @ V
    np.testing.assert_allclose(V.T @ MV, np.eye(k), atol=1e-12)
    np.testing.assert_allclose(r.residuals, la.norm(A @ V - MV * expected, axis=0), atol=1e-12)
    rec = r.info["shift_solver"]
    assert rec["method"] == "sparse_lu" and rec["solves"] == r.info["matvecs"]
    assert rec["max_relative_residual"] < 1e-9


def test_near_operator_repeated_space_absent_from_start():
    w = np.r_[np.ones(3), np.arange(3., 113.)]
    n = w.size
    d = np.linspace(.5, 1.5, n)
    start = np.ones(n)
    start[:3] = 0

    def product(X):
        assert X.ndim == 1
        return w * d * X

    def shift(z, x):
        x /= ((w - z) * d)
        return x

    M = LinearOperator((n, n), lambda x: d * x.ravel(), dtype=float)
    r = eigen.near(product, 4, 1.25, n=n, M=M, solve_shift=shift, v0=start, m=15)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [1., 1., 1., 3.], atol=1e-10)
    assert la.norm(r.eigenvectors[3:, :3]) < 1e-9


def test_near_symmetric_ties_and_tiny_pencil():
    r = eigen.near(np.diag(np.arange(101.)), 4, 50.5, m=17, eigvecs=False)
    assert r.info["converged"] and r.eigenvectors is None
    np.testing.assert_allclose(r.eigenvalues, [49., 50., 51., 52.])
    r = eigen.near(np.diag([0., 2.]), 1, 1.2)
    np.testing.assert_allclose(r.eigenvalues, [2.])


@pytest.mark.parametrize("scale", [1.e-200, 1.e-4, 1.e12, 1.e192])
@pytest.mark.parametrize("hermitian", [False, True])
def test_near_restarts_follow_the_spectral_units(scale, hermitian):
    d = np.arange(25.)
    r = eigen.near(np.diag(scale*d), 3, scale*11.2, tol=scale*1.e-8,
                   m=9, maxiter=40, hermitian=hermitian)
    assert r.info["converged"] and r.info["restarts"] > 0
    assert r.info["matvecs"] == r.info["shift_solver"]["solves"] <= 360
    w, V = r
    np.testing.assert_allclose(w/scale, [10., 11., 12.], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(V.conj().T @ V, np.eye(3), atol=1.e-12)
    reference = la.norm(d[:, None]*V - V*(w/scale), axis=0)
    assert max(reference) <= 1.e-8
    np.testing.assert_allclose(r.residuals/scale, reference, atol=1.e-14)


@pytest.mark.parametrize("hermitian", [False, True])
def test_near_projection_avoids_doubling_large_eigenvalues(hermitian):
    d = np.array([1.05e308, 1.12e308, 1.14e308, 1.18e308, 1.22e308])
    r = eigen.near(np.diag(d), 2, 1.1e308, hermitian=hermitian, tol=1.e300)
    assert r.info["converged"] and max(r.residuals) <= 1.e300
    np.testing.assert_allclose(r.eigenvalues/1.e308, [1.12, 1.14], rtol=1.e-12)


@pytest.mark.parametrize("scale", [1.e-290, 1.e-170, 1.e170, 1.e290])
@pytest.mark.parametrize("n", [6, 40])
def test_complex_factors_with_extreme_scales(n, scale, monkeypatch):
    # The dense and the sparse LU, with the complex division of a plain BLAS.
    def lu_solve(factors, b):
        U, x = factors[0], np.array(b)
        assert np.isfinite(U.real**2 + U.imag**2).all() and U.diagonal().all()
        assert (np.abs(U.diagonal())**2 > 0).all()
        return solve(factors, x)

    solve = la.lu_solve
    monkeypatch.setattr(la, "lu_solve", lu_solve)
    A = np.diag(np.arange(1., n + 1)) + np.diag(np.full(n - 1, .1j), 1)
    A = scale * (A + np.diag(np.full(n - 1, -.1j), -1))
    r = eigen.near(A, 2, 3.2 * scale, hermitian=True)
    assert r.info["converged"]
    w = la.eigvalsh(A / scale)
    np.testing.assert_allclose(r.eigenvalues / scale, w[2:4], rtol=1.e-12)


def test_close_shift_verifies_the_inverse_in_its_own_units():
    d = np.arange(32.)
    solves = []

    def solve(z, b):
        solves.append(z)
        return b/(d-z)

    r = eigen.near(lambda x: d*x, 3, 11.+1.e-5, n=len(d), solve_shift=solve, m=12)
    assert r.info["converged"] and r.info["shift_solver"]["solves"] == len(solves)
    np.testing.assert_allclose(r.eigenvalues, [10., 11., 12.], atol=1.e-10)
    assert max(r.residuals) <= r.info["tol"]


def test_scaled_inverse_does_not_override_original_residuals():
    A = np.diag(np.arange(12.)) + np.diag(np.ones(11), 1) + np.diag(np.ones(11), -1)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = eigen.near(A, 2, 4.2, tol=1.e-30)
    assert not r.info["converged"] and r.info["status"] == "residual_rejected"
    assert len(r) < 2 and np.all(r.residuals <= 1.e-30)


def test_inverse_residual_magnification_does_not_drop_repeated_values():
    d = np.random.default_rng(5).uniform(.1, 10., 226)
    w = np.round(np.arange(226) / 4) * 4
    r = eigen.near(sp.diags(w * d), 5, 172.321, M=sp.diags(d), m=17, tol=1e-9)
    assert r.info["converged"] and max(r.residuals) < 1e-9
    assert r.info["matvecs"] == r.info["shift_solver"]["solves"]
    np.testing.assert_allclose(r.eigenvalues, [172.] * 3 + [176.] * 2)


def test_near_failures_and_short_budget():
    A = sp.diags(np.arange(100.))
    with pytest.raises(ValueError, match="solve_shift"):
        eigen.near(lambda x: x, 2, .5, n=12)
    with pytest.raises(ValueError, match="residual"):
        eigen.near(A, 2, 3.5, solve_shift=lambda z, b: b)
    with pytest.raises(ValueError, match="real"):
        eigen.near(A, 2, 3.5, solve_shift=lambda z, b: b + 1j)
    with pytest.raises(ValueError, match="v0"):
        eigen.near(A, 2, .1, v0=np.zeros(100))
    with pytest.raises(ValueError, match="k"):
        eigen.near(A, 100, .1)
    with pytest.raises(ValueError, match="n"):
        eigen.near(A, 4, .1, m=100)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = eigen.near(A, 4, 72.55, m=5, maxiter=1)
    assert not r.info["converged"]
    assert r.info["matvecs"] == 5 and np.all(r.residuals <= r.info["tol"])


@pytest.mark.parametrize("scale", [0., 2.])
@pytest.mark.parametrize("cond", [1e2, 1e4, 1e6, 1e10])
@pytest.mark.filterwarnings("ignore:shift-invert Lanczos did not converge")
def test_stiffness_proportional_to_an_ill_conditioned_mass(scale, cond):
    for seed in range(3):
        rng = np.random.default_rng(seed)
        Q = np.linalg.qr(rng.standard_normal((40, 40)))[0]
        M = (Q * cond**-rng.random(40)) @ Q.T
        M = (M + M.T) / 2
        r = eigen.near(scale * M, 3, .3, M=M)
        np.testing.assert_allclose(r.eigenvalues, np.full(3, scale), atol=1e-14 * cond)
        V = r.eigenvectors
        np.testing.assert_allclose(V.T @ M @ V, np.eye(3), atol=1e-6)
        assert cond > 1e4 or r.info["converged"]


@pytest.mark.parametrize("offset", [1e4, 1e8])
def test_near_resolves_eigenvalues_far_from_zero(offset):
    n = 200
    A = sp.diags([-np.ones(n-1), np.full(n, 2. + offset), -np.ones(n-1)], [-1, 0, 1]).tocsr()
    d = 2. - 2.*np.cos(np.arange(1, n+1)*np.pi/(n+1))
    r = eigen.near(A, 4, sigma=offset + 1.003)
    assert r.info["converged"] and r.info["tol"] <= max(1e-9, 1e-12*offset*1.01)
    np.testing.assert_allclose(np.sort(r.eigenvalues - offset),
                               np.sort(d[np.argsort(np.abs(d - 1.003))[:4]]),
                               rtol=0., atol=1e-13*offset)


@pytest.mark.parametrize("offset", [0., 1e-14, 1e-10, 1e-6])
@pytest.mark.parametrize("mass", [False, True])
def test_shift_on_or_next_to_a_repeated_eigenvalue(offset, mass):
    A = fd3d(12, 12)
    M = sp.diags(np.full(144, 2.)) if mass else None
    w = la.eigvalsh(A.toarray()) / (2. if mass else 1.)
    sigma = w[5] + offset
    for k in (1, 2, 4, 9):
        r = eigen.near(A, k, sigma, M=M)
        assert r.info["converged"] and r.info["matvecs"] <= 200
        np.testing.assert_allclose(np.sort(abs(r.eigenvalues - sigma)),
                                   np.sort(abs(w - sigma))[:k], atol=1e-10)
        V = r.eigenvectors
        np.testing.assert_allclose(V.T @ V, np.eye(k) / (2. if mass else 1.), atol=1e-9)


@pytest.mark.parametrize("copies", [1, 3])
@pytest.mark.parametrize("hermitian", [False, True])
def test_null_space_of_a_graph_laplacian(copies, hermitian):
    n = 60
    d = np.r_[1., np.full(n - 2, 2.), 1.]
    L = sp.diags([-np.ones(n - 1), d, -np.ones(n - 1)], [-1, 0, 1])
    A = sp.block_diag([L] * copies).tocsr()
    r = eigen.near(A, 5, 0., hermitian=hermitian)
    assert r.info["converged"]
    w = np.sort(np.tile(2. - 2.*np.cos(np.arange(n)*np.pi/n), copies))
    np.testing.assert_allclose(r.eigenvalues, w[:5], atol=1e-13)
    assert 0. < abs(r.info["shift_solver"]["moved_by"]) < 1e-13


def test_shift_outside_a_dense_end_of_the_spectrum():
    # The diagonal of the projected inverse is nearly constant here.
    n = 141
    A = sp.diags([-np.ones(n - 1), np.full(n, 2.), -np.ones(n - 1)], [-1, 0, 1])
    r = eigen.near(A, 6, -.217)
    assert r.info["converged"] and r.info["matvecs"] <= 300
    np.testing.assert_allclose(r.eigenvalues, 2. - 2.*np.cos(np.arange(1, 7)*np.pi/(n + 1)),
                               atol=1e-12)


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
    assert r.info["shift_solver"]["method"] == ("callback" if operator else "sparse_lu")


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


@pytest.mark.parametrize("solve,msg", [(lambda z, b: np.zeros_like(b), "residual"),
                                       (lambda z, b: np.ones(7), "shape"),
                                       (lambda z, b: b * np.nan, "finite")])
def test_bad_shift_results(solve, msg):
    with pytest.raises(ValueError, match=msg):
        eigen.near(sp.diags(np.arange(8.)), 2, 2.5, solve_shift=solve)
    with pytest.raises(TypeError, match="solve_shift"):
        eigen.near(sp.diags(np.arange(8.)), 2, 2.5, solve_shift=True)


def laplacian(n, offset=0., ends=0.):
    d = np.full(n, 2. + offset)
    d[[0, -1]] += ends
    return sp.diags([-np.ones(n - 1), d, -np.ones(n - 1)], [-1, 0, 1]).tocsr()


def closest(w, sigma, k):
    return np.sort(w[np.argsort(abs(w - sigma))[:k]])


@pytest.mark.parametrize("sigma,k", [(0., 6), (-.01, 6), (1.0003, 20)])
@pytest.mark.parametrize("tol", [None, 1e-6])
def test_huge_entries_do_not_hide_eigenvalues(sigma, k, tol):
    # Dirichlet rows imposed by a penalty.
    n = 1000
    w = 2 - 2 * np.cos(np.arange(1, n - 1) * np.pi / (n - 1))
    r = eigen.near(laplacian(n, ends=1e14), k, sigma, tol=tol)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, closest(w, sigma, k), atol=1e-12)


def test_huge_entries_do_not_hide_copies():
    # Two edges of the grid are fixed by a penalty.
    nx = 28
    A = fd3d(nx, nx).tocsr()
    i, j = np.divmod(np.arange(nx * nx), nx)
    fixed = (i == 0) | (j == 0)
    free = np.flatnonzero(~fixed)
    w = la.eigvalsh(A[free][:, free].toarray())
    for penalty, sigma in ((1e12, 6.731), (1e14, 6.416)):
        r = eigen.near(A + sp.diags(penalty * fixed), 2, sigma)
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, closest(w, sigma, 2), rtol=1e-10)


@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("offset", [1e10, 1e12, -1e12])
def test_a_large_offset_keeps_the_order(offset, hermitian):
    n = 800
    w = 2 - 2 * np.cos(np.arange(1, n + 1) * np.pi / (n + 1))
    r = eigen.near(4 * laplacian(n, offset), 6, offset + 1.0003, M=4 * sp.eye(n),
                   hermitian=hermitian)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues - offset, closest(w, 1.0003, 6),
                               atol=4 * np.spacing(abs(offset)))


@pytest.mark.parametrize("digits,shift_tol", [(np.float32, 1e-4), (np.float64, 1e-8)])
def test_solves_with_few_digits_are_corrected(digits, shift_tol):
    A = fd3d(20, 20).tocsc()
    n, calls = A.shape[0], []
    lu = splu((A - sp.eye(n)).tocsc().astype(digits))
    noise = np.random.default_rng(0)

    def solve(z, b):
        calls.append(1)
        e = noise.standard_normal(n)
        return lu.solve((b + .3 * shift_tol * la.norm(b) / la.norm(e) * e).astype(digits))

    r = eigen.near(A, 4, 1., solve_shift=solve, shift_tol=shift_tol)
    assert r.info["converged"] and r.info["matvecs"] < 200
    assert len(calls) == r.info["shift_solver"]["solves"] > r.info["matvecs"]
    np.testing.assert_allclose(r.eigenvalues, closest(la.eigvalsh(A.toarray()), 1., 4),
                               atol=1e-12)


@pytest.mark.parametrize("m", [None, 6])
def test_one_eigenvalue_with_a_shift_near_the_midpoint(m):
    rng = np.random.default_rng(4)
    for delta in 10. ** -np.arange(2, 8):
        for seed in range(6):
            w = np.sort(rng.uniform(size=300))
            j = int(rng.integers(20, 280))
            sigma = .5 * (w[j] + w[j + 1]) - delta * (w[j + 1] - w[j])
            best = closest(w, sigma, 1)
            r = eigen.near(sp.diags(w), 1, sigma, m=m, seed=seed)
            assert r.info["converged"]
            np.testing.assert_allclose(r.eigenvalues, best, rtol=1e-11)


@pytest.mark.parametrize("k", [3, 20, 58])
def test_shift_on_a_null_space_of_a_dense_matrix(k):
    # The null space comes out as eigenvalues of the size of rounding errors.
    for seed in range(8):
        rng = np.random.default_rng(seed)
        Q = np.linalg.qr(rng.standard_normal((60, 60)))[0]
        w = np.r_[np.zeros(25), 1 + rng.random(35)]
        r = eigen.near((Q * w) @ Q.T, k, 0., seed=seed)
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, np.sort(w)[:k], atol=1e-12)
        np.testing.assert_allclose(r.eigenvectors.T @ r.eigenvectors, np.eye(k), atol=1e-10)


def test_zero_matrix_and_column_vectors():
    r = eigen.near(sp.csr_matrix((9, 9)), 3, 0.)
    np.testing.assert_array_equal(r.eigenvalues, np.zeros(3))
    d = np.arange(1., 41.)
    r = eigen.near(sp.diags(d), 2, 3.4, v0=np.ones((40, 1)),
                   solve_shift=lambda z, b: (b / (d - z))[:, None])
    np.testing.assert_allclose(r.eigenvalues, [3., 4.])


@pytest.mark.parametrize("n", [100, 400])
def test_mass_matrix_check(n):
    A, w = laplacian(n), np.cos(np.pi / (n + 1))
    with pytest.raises(ValueError, match="M must be symmetric positive definite"):
        eigen.near(A, 2, 1., M=sp.diags([1., 2 * w - .01, 1.], [-1, 0, 1], shape=(n, n)))
    # Ill-conditioned, but positive definite.
    block = np.array([[1., 1. - 1e-13], [1. - 1e-13, 1.]])
    check_spd(sp.block_diag([sp.csr_matrix(block), sp.eye(n - 2)], format="csr"))


def test_status_tells_budget_from_accuracy():
    A = sp.diags(np.arange(100.))
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = eigen.near(A, 4, 72.55, m=5, maxiter=1)
    assert r.info["status"] == "budget_exhausted"
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = eigen.near(random_pencil(12, 12, 0)[0], 4, 1., tol=1e-30)
    assert r.info["status"] == "residual_rejected"


@pytest.mark.parametrize("huge", [1e13, 1e15, 1e16])
def test_singular_shift_and_huge_entries(huge):
    A = sp.diags(np.r_[np.arange(100.), huge])
    for tol in (None, 1e-6):
        for k, want in ((1, [40.]), (3, [39., 40., 41.])):
            r = eigen.near(A, k, 40., tol=tol)
            assert r.info["converged"]
            np.testing.assert_allclose(r.eigenvalues, want, rtol=1e-12)
    # A free chain next to one that is held by a penalty.
    free, held = laplacian(60, ends=-1.), laplacian(60, ends=huge)
    w = np.r_[2 - 2 * np.cos(np.arange(60) * np.pi / 60),
              2 - 2 * np.cos(np.arange(1, 59) * np.pi / 59)]
    r = eigen.near(sp.block_diag([free, held]), 3, 0.)
    assert r.info["converged"] and abs(r.info["shift_solver"]["moved_by"]) < 1e-12
    np.testing.assert_allclose(r.eigenvalues, np.sort(w)[:3], atol=1e-12)


def free_chain(springs):
    d = np.r_[springs, 0.] + np.r_[0., springs]
    return sp.diags([-springs, d, -springs], [-1, 0, 1]).tocsr()


@pytest.mark.parametrize("stiff", [40, 99, 101, 150])
def test_singular_shift_with_many_huge_rows(stiff):
    r = eigen.near(sp.diags(np.r_[np.arange(100.), np.full(stiff, 1e15)]), 3, 40.)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [39., 40., 41.], rtol=1e-12)
    # The same eigenvalues by tiny masses.
    mass = np.r_[np.ones(100), np.full(stiff, 1e-15)]
    r = eigen.near(sp.diags(np.r_[np.arange(100.), np.ones(stiff)]), 1, 40., M=sp.diags(mass))
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [40.], rtol=1e-12)


@pytest.mark.parametrize("stiffness", [1e4, 1e6, 1e8, 1e10, 1e12])
def test_free_chain_with_stiff_links(stiffness):
    # The stiff rows make the solves inaccurate, and the null vector meets them.
    for seed in range(12):
        links = np.random.default_rng(seed).random(79) < .2
        A = free_chain(np.where(links, stiffness, 1.))
        r = eigen.near(A, 4, 0., seed=seed)
        assert r.info["converged"]
        # Rigid links join their ends to one mass.
        group = np.r_[0, np.cumsum(~links)]
        G = sp.csr_matrix((np.ones(80), (np.arange(80), group)))
        soft = free_chain(np.ones(79) * ~links)
        w = la.eigvalsh((G.T @ soft @ G).toarray(), (G.T @ G).toarray())[:4]
        # The links stretch by 1 / stiffness, the entries carry eps * stiffness.
        np.testing.assert_allclose(r.eigenvalues, w, atol=w[3] * (4 / stiffness) + 1e-15 * stiffness)


def near_or_warn(*args, **options):
    """Rounding errors may hide the answer, which the result has to say."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = eigen.near(*args, **options)
    return r


@pytest.mark.parametrize("stiffness", [1e10, 1e12, 1e13, 1e15, 1e16])
def test_soft_and_stiff_free_chains(stiffness):
    A = sp.block_diag([free_chain(np.ones(59)), free_chain(np.full(99, stiffness))])
    soft = 2. - 2. * np.cos(np.arange(60) * np.pi / 60)
    for k in (1, 2, 3, 5):
        r = near_or_warn(A, k, 0.)
        assert r.info["converged"] or stiffness > 1e14
        if r.info["converged"]:
            np.testing.assert_allclose(r.eigenvalues, np.r_[0., soft][:k],
                                       atol=1e-15 * min(stiffness, 1e13))


@pytest.mark.parametrize("mass", [1e4, 1e6])
def test_a_heavy_block_does_not_make_the_shift_a_far_one(mass):
    def block(rng, n):
        A = sp.random(n, n, .3, random_state=rng, data_rvs=rng.standard_normal)
        return (A + A.T).tocsr()

    M = sp.diags(np.r_[np.ones(30), np.full(45, mass)])
    for seed in range(20):
        rng = np.random.default_rng(seed)
        A = sp.block_diag([block(rng, 30), block(rng, 45)]).tocsr()
        w = la.eigvalsh(A[:30, :30].toarray())
        assert eigen.near(A, 5, .5*(w[0] + w[-1]), M=M).info["converged"]


@pytest.mark.parametrize("apart", [1e-12, 1e-14])
def test_shift_on_one_of_two_close_eigenvalues(apart):
    d = np.r_[1., 1. + apart, np.arange(2., 40.)]
    for seed in range(5):
        r = eigen.near(sp.diags(d), 3, d[1], seed=seed)
        assert r.info["converged"] and r.info["matvecs"] < 250
        np.testing.assert_allclose(r.eigenvalues, d[:3], atol=1e-10)


@pytest.mark.parametrize("nugget", [1e-5, 1e-8])
def test_ill_conditioned_dense_mass_matrix(nugget):
    """A product with a random vector does not show the largest eigenvalues."""
    X = np.random.default_rng(0).random((150, 2))
    D = np.sum((X[:, None] - X)**2, axis=-1)
    A, M = np.exp(-np.sqrt(D)/.3), np.exp(-D/.18) + nugget*np.eye(150)
    w = la.eigh(A, M, eigvals_only=True)
    r = eigen.near(A, 3, 1.001*w[-1], M=M)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, w[-3:], rtol=1e-3)


@pytest.mark.parametrize("n, seed", [(5, 2), (5, 3), (5, 12), (8, 21), (10, 8), (19, 23)])
def test_one_more_than_a_multiple_eigenvalue_at_sigma(n, seed):
    """A rounding error among the inverse values is not the next eigenvalue."""
    rng = np.random.default_rng([n, seed])
    copies = int(rng.integers(2, max(3, n // 2)))
    w = np.r_[np.ones(copies), 1. + np.sort(rng.integers(1, 4, n - copies))]
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    A = Q @ np.diag(w) @ Q.T
    r = eigen.near((A + A.T)/2, copies + 1, 1.)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, w[:copies+1])


@pytest.mark.parametrize("distance", [1e-12, 1e-8, 1e-6])
def test_shift_close_to_a_multiple_eigenvalue(distance):
    T = sp.diags([-np.ones(11), 2*np.ones(12), -np.ones(11)], [-1, 0, 1])
    one = sp.kron(T, sp.identity(12)) + sp.kron(sp.identity(12), T)
    w = 4 - 4*np.cos(np.pi/13)
    for k in (3, 20):
        r = eigen.near(sp.block_diag([one]*20), k, w*(1 - distance))
        assert r.info["converged"] and r.info["matvecs"] < 100
        np.testing.assert_allclose(r.eigenvalues, w)


@pytest.mark.parametrize("zeros, k", [(7, 5), (9, 5), (20, 5)])
def test_null_space_at_sigma(zeros, k):
    r = eigen.near(np.diag(np.r_[np.zeros(zeros), 1.]), k, 0.)
    assert r.info["converged"] and r.info["searches"] == 1
    np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-14)


@pytest.mark.parametrize("stiff", [2., 1e3, 1e9])
def test_many_copies_take_one_search(stiff):
    r = eigen.near(sp.diags(np.r_[np.ones(99), stiff]), 2, 0.)
    assert r.info["converged"] and r.info["searches"] == 1 and r.info["matvecs"] < 40
    np.testing.assert_allclose(r.eigenvalues, [1., 1.])


def test_identity_with_one_lanczos_step():
    r = eigen.near(sp.identity(110), 1, 0., m=1, check_multiplicity=False)
    assert r.info["converged"] and r.info["searches"] == 1
    np.testing.assert_allclose(r.eigenvalues, [1.])


def test_solves_without_a_value_for_a_huge_eigenvalue():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = eigen.near(np.diag([0., 1., 1e20]), 2, 0.)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [0., 1.], atol=1e-10)


@pytest.mark.parametrize("seed", range(3))
def test_tie_of_stiff_eigenvalues_behind_the_wanted(seed):
    stiff = 2.**45 * np.array([[1., -1.], [-1., 1.]])
    r = eigen.near(sp.block_diag([1., 1.] + 3*[stiff]), 3, 1., seed=seed)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [0., 1., 1.], atol=1e-6)


@pytest.mark.parametrize("n", [3, 12])
def test_all_but_one_eigenvalue_next_to_a_singular_shift(n):
    r = eigen.near(sp.diags(np.arange(n) - 1.), n - 1, 0.)
    assert r.info["converged"]
    np.testing.assert_allclose(np.sort(abs(r.eigenvalues)),
                               np.sort(abs(np.arange(n) - 1.))[:-1], atol=1e-13)


@pytest.mark.parametrize("stiffness", [1e12, 1e13, 1e14, 1e15])
def test_soft_eigenvalues_closer_than_a_stiff_one(stiffness):
    # The zero of the stiff chain is only known to eps * stiffness.
    A = sp.block_diag([free_chain(np.ones(59)), free_chain(np.full(39, stiffness))])
    soft = 2. - 2. * np.cos(np.arange(60) * np.pi / 60)
    for j, k in ((2, 2), (4, 3), (7, 5), (35, 5)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = eigen.near(A, k, soft[j])
        if stiffness < 1e14:
            assert r.info["converged"]
        if r.info["converged"]:
            farthest = np.max(abs(r.eigenvalues - soft[j]))
            closer = soft[abs(soft - soft[j]) < farthest - 1e-9]
            assert np.all(np.min(abs(closer[:, None] - r.eigenvalues), axis=1) < 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = eigen.near(A, 1, .01654509)
    assert not r.info["converged"] or abs(r.eigenvalues[0] - soft[2]) < 1e-9


@pytest.mark.parametrize("stiffness", [1e11, 1e12])
def test_soft_eigenvalues_next_to_a_stiff_part_are_accurate(stiffness):
    # A free grid with a stiff inclusion.
    n = 30
    c = np.ones((n, n))
    c[5:15, 8:20] = stiffness * np.random.default_rng(3).uniform(.5, 2., (10, 12))
    p = np.arange(n * n).reshape(n, n)
    i = np.r_[p[:, 1:].ravel(), p[1:].ravel()]
    j = np.r_[p[:, :-1].ravel(), p[:-1].ravel()]
    v = np.r_[np.minimum(c[:, 1:], c[:, :-1]).ravel(), np.minimum(c[1:], c[:-1]).ravel()]
    G = sp.csr_matrix((np.r_[v, v], (np.r_[i, j], np.r_[j, i])), shape=(n * n, n * n))
    A = sp.diags(np.asarray(G.sum(axis=1)).ravel()) - G
    # The inclusion moves as one body.
    group = np.where(c.ravel() > 1., 0, np.cumsum(c.ravel() == 1.))
    P = sp.csr_matrix((np.ones(n * n), (np.arange(n * n), group)))
    soft = (G.toarray() == 1.).astype(float)
    B = np.diag(soft.sum(axis=1)) - soft
    w = la.eigvalsh(P.T @ B @ P, (P.T @ P).toarray())[:6]
    r = eigen.near(A, 6, 0.)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, w, atol=w[1] * 1e-15 * stiffness)


def free_chains(n1, n2, stiffness):
    """Two chains that are not connected, and the eigenvalues of the first."""
    def chain(n):
        d = np.r_[1., np.full(n - 2, 2.), 1.]
        return sp.diags([-np.ones(n - 1), d, -np.ones(n - 1)], [-1, 0, 1])
    A = sp.block_diag([chain(n1), stiffness * chain(n2)]).tocsr()
    return A, 2 - 2*np.cos(np.arange(n1)*np.pi/n1)


@pytest.mark.parametrize("offset", [1e-10, 1e-7, 1e-3])
@pytest.mark.parametrize("stiffness", [2.**45, 2.**47])
def test_shift_beside_a_soft_eigenvalue(offset, stiffness):
    # The LU of A - sigma M has no added diagonal, and its rounding errors
    # still move the zero of the stiff chain among the closest eigenvalues.
    A, w = free_chains(60, 40, stiffness)
    w = np.r_[w, 0.]
    for j in range(1, 18):
        for k in (1, 2, 3):
            sigma = w[j]*(1 + offset)
            r = eigen.near(A, k, sigma)
            assert r.info["converged"]
            want = np.sort(abs(w - sigma))[:k]
            np.testing.assert_allclose(np.sort(abs(r.eigenvalues - sigma)), want, atol=1e-6)


def test_soft_eigenvalues_next_to_a_stiff_part_keep_their_digits():
    for stiffness in (1e12, 1e13, 4e14):
        A, w = free_chains(30, 100, stiffness)
        for seed in range(10):
            r = eigen.near(A, 2, 1.001*w[2], seed=seed)
            assert r.info["converged"]
            np.testing.assert_allclose(r.eigenvalues, w[1:3], rtol=1e-10)


def test_small_masses_do_not_loosen_the_residual_limit():
    t = 1e-25
    r = eigen.near(np.diag([1., 2., 3., 4*t, 1.]), 4, 1., M=np.diag([1., 1., 1., t, t]))
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [1., 2., 3., 4.], rtol=1e-12)


def test_no_direction_left_next_to_a_huge_mass():
    d, m = np.arange(1., 4.), np.array([1., 1e52, 1.])
    with pytest.raises(la.LinAlgError, match="direction"):
        eigen.near(lambda x: d*m*x, 2, 1.0000001, n=3, M=np.diag(m), v0=[1., 0., 1.],
                   solve_shift=lambda z, b: b/m/(d - z))


def test_wrong_soft_eigenvalues_among_stiff_rows_are_rejected():
    for stiffness in (1e14, 4e14):
        A, w = free_chains(30, 100, stiffness)
        r = eigen.near(A, 2, 1.001*w[2], seed=1)
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, w[1:3], atol=1e-9)
    A, w = free_chains(30, 100, 1e15)
    for seed in range(4):
        for k in (2, 3, 4, 6):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                r = eigen.near(A, k, 1.001*w[2], seed=seed)
            # The zero of the stiff chain is only known to about eps |A| = 0.9.
            soft = la.norm(r.eigenvectors[:30], axis=0) > .7
            for x in r.eigenvalues[soft]:
                assert np.min(abs(w - x)) < 1e-3


@pytest.mark.parametrize("mass", [1e12, 1e14])
def test_one_huge_mass_is_not_a_shift_too_far(mass):
    M = np.ones(200)
    M[100] = mass
    A = laplacian(200)
    h = np.diag(M**-.5)
    r = eigen.near(A, 6, .5, M=sp.diags(M))
    assert r.info["converged"]
    w = la.eigvalsh(h @ A.toarray() @ h)
    np.testing.assert_allclose(r.eigenvalues, np.sort(w[np.argsort(abs(w - .5))[:6]]), atol=1e-12)


def test_shift_too_far_to_tell_the_eigenvalues_apart():
    A = fd3d(12, 12, 1)
    w = la.eigvalsh(A.toarray())
    r = eigen.near(A, 3, -1e9)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, w[:3], atol=1e-5)
    r = near_or_warn(A, 3, -1e12)
    if r.info["converged"]:
        np.testing.assert_allclose(r.eigenvalues, w[:3], atol=1e-5)
    assert not near_or_warn(A, 3, -1e16).info["converged"]


def test_default_limit_includes_the_rounding_of_the_shift():
    d = np.r_[1e-17 * np.arange(1., 301.) / 300., 1. + np.linspace(0., 1., 100)]
    r = eigen.near(sp.diags(d), 3, .01)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, np.zeros(3), atol=2e-17)


def test_default_limit_of_tiny_eigenvalues():
    r = eigen.near(np.diag([1e-12, 1e-12, 2e-12, 1.]), 1, 0.)
    assert r.info["converged"] and r.info["tol"] < 1e-19
    np.testing.assert_allclose(r.eigenvalues, [1e-12])


def test_far_shift_next_to_a_huge_eigenvalue():
    # In double precision 1, 2 and 3 have the same distance from the shift.
    assert not near_or_warn(np.diag([1., 2., 3., 1e17]), 3, 1.5e17).info["converged"]


def test_start_with_an_exact_eigenvector_and_no_further_check():
    options = dict(m=1, v0=[1., 0., 0., 0.], check_multiplicity=False)
    r = eigen.near(np.diag([1., 2., 3., 4.]), 1, 0., **options)
    assert r.info["converged"] and r.info["matvecs"] == 1 and r.eigenvalues[0] == 1.


@pytest.mark.parametrize("n", [300, 600])
def test_corrections_go_on_after_one_that_stalls(n):
    A = laplacian(n)
    lu = splu(A.tocsc().astype(np.float32))
    r = eigen.near(A, 4, 0., shift_tol=1e-2,
                   solve_shift=lambda z, b: lu.solve(b.astype(np.float32)))
    assert r.info["converged"] and r.info["matvecs"] <= 60
    np.testing.assert_allclose(r.eigenvalues, 2 - 2*np.cos(np.arange(1, 5)*np.pi/(n + 1)),
                               atol=1e-12)


@pytest.mark.parametrize("m", [8, 20])
def test_one_cycle_stays_within_the_budget(m):
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = eigen.near(sp.diags(np.arange(1., 60.)), 1, 1. + 1e-15, m=m, maxiter=1)
    assert r.info["matvecs"] <= m


def null_space_with_a_penalty(seed, huge, n=60):
    """19 eigenvalues are zero. One entry couples the block to the huge one."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    w = np.r_[np.zeros(20), 1 + rng.random(n - 20)]
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = (Q * w) @ Q.T
    A = (A + A.T) / 2
    A[n, n] = huge
    A[0, n] = A[n, 0] = 1.
    return A


@pytest.mark.parametrize("huge", [1e10, 1e12, 1e14, 1e16])
def test_copies_next_to_a_huge_entry_are_accurate(huge):
    for seed in (2, 5, 11):
        A = null_space_with_a_penalty(seed, huge)
        r = eigen.near(A, 6, 0., seed=seed)
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-14)
        # The same with functions. Their LU leaves a residual close to the shift.
        sigma = -1e-9
        lu = splu(sp.csc_matrix(A - sigma * np.eye(61)))
        r = eigen.near(aslinearoperator(A), 6, sigma, seed=seed,
                       solve_shift=lambda z, b: lu.solve(b))
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, 0., atol=2 / huge + 1e-14)


def test_residual_that_only_passes_before_the_last_check():
    """The last residuals are the more accurate ones, which can ask for one step more."""
    failed = 0
    for seed in range(40):
        try:
            r = eigen.near(null_space_with_a_penalty(seed, 1e10), 6, 0., seed=seed)
        except ValueError:    # the shift is an eigenvalue
            failed += 1
            continue
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-14)
    assert failed < 5


@pytest.mark.parametrize("copies", [40, 100])
@pytest.mark.parametrize("sigma", [-.2, .26])
def test_many_copies_next_to_the_shift(copies, sigma):
    for seed in range(4):
        rng = np.random.default_rng(seed)
        Q = np.linalg.qr(rng.standard_normal((200, 200)))[0]
        A = (Q * np.r_[np.zeros(copies), 1 + rng.random(200 - copies)]) @ Q.T
        for k in (1, 3, 8):
            r = eigen.near((A + A.T) / 2, k, sigma, seed=seed)
            assert r.info["converged"] and r.info["matvecs"] < 400
            np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-13)


def test_an_empty_row_is_an_eigenvector():
    for seed in range(5):
        r = eigen.near(sp.diags(.1 * np.arange(300.)), 3, 0., m=9, seed=seed)
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, [0., .1, .2], atol=1e-14)


def test_residuals_belong_to_the_returned_values():
    # The spacing of the numbers next to 1e12 is 1.2e-4.
    A = np.array([[1e12, -1.], [-1., 1e12]])
    r = eigen.near(A, 1, 1e12 + .1)
    assert r.info["converged"] and abs(r.eigenvalues[0] - (1e12 + 1)) < 2e-4
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = eigen.near(A + np.diag([.1, 0.]), 1, 1e12 + .1, tol=1e-7)
    assert r.eigenvalues.size == 0 and r.info["status"] == "residual_rejected"


@pytest.mark.parametrize("own", [False, True])
def test_a_closer_eigenvalue_in_a_stiff_part(own):
    A = np.zeros((5, 5))
    A[:3, :3] = np.diag([.101, .21, 4.])
    A[3:, 3:] = 2.**49 * np.array([[1., -1.], [-1., 1.]])
    factors = la.lu_factor(A - .1 * np.eye(5))
    r = eigen.near(A, 2, .1, solve_shift=(lambda z, b: la.lu_solve(factors, b)) if own else None)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [0., .101], atol=1e-14)


def test_order_in_a_cluster_of_inverse_values():
    # From sigma = 0 these are at the same distance up to rounding errors.
    for v0 in np.eye(16):
        r = near_or_warn(np.diag(1e14 + np.arange(16.)), 1, 0., v0=v0)
        assert not r.info["converged"] or r.eigenvalues[0] == 1e14
    w = np.array([-3., -2., -2.*(1 - 1e-15), 1., 2., 3.*(1 + 1e-14)])
    space = _near._ShiftSpace.__new__(_near._ShiftSpace)
    out, Z = space.eigh(np.diag(w))
    np.testing.assert_allclose(np.abs(out), np.sort(np.abs(w))[::-1], rtol=1e-13)
    np.testing.assert_allclose(np.sign(out), [-1., 1., -1., -1., 1., 1.])
    np.testing.assert_allclose(Z.T @ np.diag(w) @ Z, np.diag(out), atol=1e-14)


@pytest.mark.parametrize("stiff", [1, 90])
@pytest.mark.parametrize("k", [1, 3])
def test_far_shift_with_stiff_rows(stiff, k):
    A = sp.diags(np.r_[np.arange(10.), np.full(stiff, 1e15)])
    r = near_or_warn(A, k, -1e13)
    if r.info["converged"]:
        np.testing.assert_allclose(r.eigenvalues, np.arange(k), atol=1e-4)


def test_closest_eigenvalue_next_to_a_huge_one():
    for big in (2.**52, 1e20, 1e36):
        for M in (None, np.eye(3)):
            r = eigen.near(np.diag([0., 1., big]), 1, 1., M=M)
            assert r.info["converged"]
            np.testing.assert_allclose(r.eigenvalues, [1.])
            r = eigen.near(np.diag([0., 0., big]), 1, 0., M=M)
            assert r.info["converged"]
            np.testing.assert_allclose(r.eigenvalues, [0.], atol=1e-14)
    # Its two rows cancel up to rounding errors.
    h = 2.**51
    r = eigen.near(np.array([[1., 0., 0.], [0., h, -h], [0., -h, h]]), 1, 1.)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [1.])
    s = 2.**52
    for M in (None, np.eye(3)):
        r = eigen.near(np.diag([s - 3, s, .1]), 1, s, M=M)
        assert r.info["converged"] and r.eigenvalues[0] == s


def test_far_shift_returns_the_closest_or_says_it_is_open():
    cases = [(1e14 + np.arange(4.), 0., 1e14), ([1., 2.], 1e14, 2.), ([1., 2.], -1e14, 1.),
             ([1., 1.0001, 1e4], -9e9, 1.)]
    for d, sigma, true in cases:
        for seed in range(4):
            for v0 in (None, np.eye(len(d))[0], np.eye(len(d))[1]):
                r = near_or_warn(np.diag(d), 1, sigma, seed=seed, v0=v0)
                assert not r.info["converged"] or r.eigenvalues[0] == pytest.approx(true, rel=1e-14)


@pytest.mark.parametrize("ratio", [1e10, 1e12, 1e20])
def test_soft_eigenvalues_next_to_a_huge_mass(ratio):
    d, m = np.array([1., 1.001, 1.002, 1.5]), np.array([ratio, 1., 1., 1.])
    for tol in (None, 1e-11):
        r = eigen.near(np.diag(d * m), 1, 1.1, M=np.diag(m), tol=tol)
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, [1.002], rtol=1e-12)
    r = eigen.near(np.diag([1e-10, 2e-10, 3e10]), 2, 0., M=np.diag([1e-10, 1e-10, 1e10]))
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, [1., 2.], rtol=1e-12)


def test_clusters_and_their_neighbours():
    close = 1. + 1e-12
    for sigma in (.9, close, 1.1):
        r = eigen.near(np.diag([1., close, 2., 3.]), 3, sigma)
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, [1., close, 2.], rtol=1e-13)
    d = 1. + 1e-12 * np.arange(30)
    r = eigen.near(np.diag(d), 3, 0.)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, np.ones(3), atol=1e-10)
    r = eigen.near(np.diag(np.r_[d, np.arange(2., 40.)]), 30, .5)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, d, atol=1e-13)


def test_kernel_next_to_the_shift_is_not_far():
    for d in (np.r_[np.zeros(60), np.arange(1., 41.)], np.arange(100.),
              np.r_[np.full(60, 1e-20), np.arange(1., 41.)]):
        for k in (1, 3):
            r = eigen.near(sp.diags(d), k, .1)
            assert r.info["converged"]
            np.testing.assert_allclose(r.eigenvalues, np.sort(d)[:k], atol=1e-13)


def test_own_solver_gets_the_test_of_the_rows():
    d = np.r_[np.arange(1., 11.), np.full(20, 1e30)]
    r = near_or_warn(sp.diags(d), 3, 2.25, solve_shift=lambda z, b: b / (d - z))
    np.testing.assert_allclose(r.eigenvalues, np.round(r.eigenvalues), atol=1e-3)
    assert not r.info["converged"] or np.allclose(r.eigenvalues, [1., 2., 3.])


def pairs(soft, *stiffness):
    return la.block_diag(np.diag(soft), *[s * np.array([[1., -1.], [-1., 1.]]) for s in stiffness])


def test_closer_eigenvalues_in_very_stiff_parts():
    for p in range(20, 125, 7):
        for soft in ([1., 2.], [.3, .5, 2.]):
            r = near_or_warn(pairs(soft, 2.**p), 1, 0.)
            assert not r.info["converged"] or abs(r.eigenvalues[0]) < 1e-6
    r = near_or_warn(pairs([1.], 2.**120), 1, 1.)
    assert not r.info["converged"] or r.eigenvalues[0] == 1.
    r = eigen.near(pairs([1.001, 1.11], 2.**55), 2, 1.)
    np.testing.assert_allclose(r.eigenvalues, [1.001, 1.11], rtol=1e-12)
    r = near_or_warn(pairs([.101, .21], 2.**49, 2.**49), 2, .1, m=5, maxiter=4)
    assert r.info["matvecs"] <= 20
    r = near_or_warn(pairs([1., 1.], *[2.**45] * 3), 3, 1.)
    assert np.all(np.diff(r.eigenvalues) >= 0)


def test_far_shift_without_digits_for_the_answer():
    d = np.arange(1., 4.)
    for sigma in (1e14, -1e14, 1e15):
        r = near_or_warn(lambda x: d * x, 1, sigma, n=3, solve_shift=lambda z, b: b / (d - z))
        assert not r.info["converged"] or np.allclose(r.eigenvalues, 3. if sigma > 0 else 1.)
        r = near_or_warn(np.diag([1., 2., 3., 4., 1e4]), 2, -abs(sigma))
        assert not r.info["converged"] or np.allclose(r.eigenvalues, [1., 2.])


def test_digits_of_a_fine_beam():
    """Hermite elements. Rounding errors of A x would leave five digits."""
    n, h = 2000, 1 / 2000
    K = np.array([[12, 6*h, -12, 6*h], [6*h, 4*h*h, -6*h, 2*h*h],
                  [-12, -6*h, 12, -6*h], [6*h, 2*h*h, -6*h, 4*h*h]]) / h**3
    M = np.array([[156, 22*h, 54, -13*h], [22*h, 4*h*h, 13*h, -3*h*h],
                  [54, 13*h, 156, -22*h], [-13*h, -3*h*h, -22*h, 4*h*h]]) * h / 420
    dofs = 2 * np.arange(n)[:, None] + np.arange(4)
    i, j = np.repeat(dofs, 4, axis=1).ravel(), np.tile(dofs, (1, 4)).ravel()
    K, M = (sp.csr_matrix((np.tile(E.ravel(), n), (i, j)))[2:, 2:] for E in (K, M))
    r = eigen.near(K, 3, 0., M=M)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues[0], 1.8751040687119611**4, rtol=1e-7)


@pytest.mark.parametrize("seed", [0, 2, 4, 7])
def test_soft_chain_among_stiff_rows(seed):
    rng = np.random.default_rng(seed)
    A = sp.block_diag([free_chain(np.ones(59)), free_chain(np.full(rng.integers(20, 110), 1e15))]).tocsr()
    p = rng.permutation(A.shape[0])
    soft = 2. - 2. * np.cos(np.arange(3) * np.pi / 60)
    r = near_or_warn(A[p][:, p], 2, soft[2], seed=seed)
    assert not r.info["converged"] or np.min(abs(r.eigenvalues - soft[1])) < 1e-9


def test_no_more_than_k_without_convergence():
    r = near_or_warn(np.diag([1., 2., 2.00000001, 2.00000002]), 1, -3., m=1, maxiter=2,
                     v0=[1., 0., 0., 0.], check_multiplicity=False)
    np.testing.assert_allclose(r.eigenvalues, [1.])


def test_exact_answers_converge():
    r = eigen.near(np.diag([1., 2., 3., 4.]), 1, 0., m=1, v0=[1., 0., 0., 0.],
                   check_multiplicity=False)
    assert r.info["converged"]
    r = eigen.near(np.diag(np.arange(10.)), 2, 1., m=2)
    assert r.info["converged"] and abs(r.eigenvalues - 1.).max() == 1.
    for c, sigma, n in ((.1, .1, 4), (7., 6.1238, 26), (.1, .10002, 24)):
        r = eigen.near(c * np.eye(n), 2, sigma)
        assert r.info["converged"]
        np.testing.assert_allclose(r.eigenvalues, [c, c], rtol=1e-15)


@pytest.mark.parametrize("maxiter", [1, 2, 3, 4, 5, 6])
def test_order_checks_stay_within_the_budget(maxiter):
    A = sp.diags(np.arange(11.))
    M = sp.diags(np.r_[1e-16, np.ones(10)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = eigen.near(A, 2, 0., M=M, maxiter=maxiter)
        assert r.info["matvecs"] <= maxiter * r.info["m"]
        rng = np.random.default_rng(maxiter)
        for seed in range(30):
            n, m = 30, int(rng.integers(3, 12))
            d = np.sort(rng.random(n)) * 10.**rng.choice([0., 6., 13.], n)
            calls = []

            def solve(z, b):
                calls.append(1)
                return b / (d - z)
            r = eigen.near(sp.diags(d), int(rng.integers(1, 4)), rng.random(), m=m,
                           maxiter=maxiter, seed=seed, solve_shift=solve)
            assert len(calls) == r.info["shift_solver"]["solves"]
            assert r.info["matvecs"] <= maxiter * m


@pytest.mark.parametrize("mass", [1e-100, 1e-32, 1.])
def test_an_empty_row_with_a_tiny_mass(mass):
    r = eigen.near(sp.diags(np.arange(10.)), 1, 0., M=sp.diags(np.r_[mass, np.ones(9)]))
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, 0., atol=1e-15)


@pytest.mark.parametrize("offset", [0., 1e3, 1e6])
@pytest.mark.parametrize("distance", [1e2, 1e5, 1e7, 1e9, 1e11, 1e13])
def test_far_shifts_give_the_right_eigenvalues_or_a_warning(offset, distance):
    """Limits relative to sigma let through errors of the size of the spectrum."""
    for seed in range(8):
        rng = np.random.default_rng(seed)
        d = np.sort(offset - 10**rng.uniform(-3, 0, 60))
        Q = la.qr(rng.standard_normal((60, 60)))[0]
        A = Q * d @ Q.T
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = eigen.near((A + A.T) / 2, 3, offset + distance * (-1)**seed)
        assert bool(caught) != r.info["converged"]
        if distance <= 1e7:
            assert r.info["converged"]
        if r.info["converged"]:
            np.testing.assert_allclose(r.eigenvalues, d[:3] if seed % 2 else d[-3:], atol=1e-7)


def test_shift_on_a_repeated_eigenvalue():
    """The first search finds the copies, whose inverse values are the largest by far."""
    rng = np.random.default_rng(0)
    d = np.r_[np.full(4, 1.), rng.uniform(2, 9, 56)]
    Q = la.qr(rng.standard_normal((60, 60)))[0]
    A = Q * d @ Q.T
    for sigma in (1., 1. + 1e-15, 1. - 1e-15):
        for k in (5, 6, 8):
            r = eigen.near((A + A.T) / 2, k, sigma)
            assert r.info["converged"]
            np.testing.assert_allclose(r.eigenvalues, np.sort(d)[:k], atol=1e-13)


@pytest.mark.parametrize("ratio,sigma", [(1e4, 0.), (1e8, 0.), (1e12, 0.), (1e18, 0.), (1e4, .5), (1e8, .5)])
def test_masses_of_very_different_size(ratio, sigma):
    """Eigenvalues of size 1 must not spoil those of size 1 / ratio in one projection."""
    K = laplacian(40)
    for seed in range(5):
        m = np.ones(40)
        m[np.random.default_rng(seed).permutation(40)[:4]] = ratio
        q = m**-.5
        w = la.eigvalsh(q[:, None] * K.toarray() * q)
        for k in (3, 5, 8):
            r = eigen.near(K, k, sigma, M=sp.diags(m))
            assert r.info["converged"]
            true = closest(w, sigma, k)
            np.testing.assert_allclose(r.eigenvalues, true, rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("ratio", [1e-120, 1e-200, 1e-280])
def test_eigenvalue_of_a_very_light_mass(ratio, seed):
    d = np.r_[.9999, 1., 1., np.geomspace(1.05, 1e4, 45)]
    m = np.r_[ratio, np.ones(47)]
    r = eigen.near(sp.diags(d * m), 1, 0., M=sp.diags(m), seed=seed)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, .9999, rtol=1e-12)


def test_a_mass_too_light_to_judge_is_not_converged():
    d = np.r_[.9999, 1., 1., np.geomspace(1.05, 1e4, 45)]
    m = np.r_[1e-300, np.ones(47)]
    with pytest.warns(RuntimeWarning, match="did not converge"):
        r = eigen.near(sp.diags(d * m), 1, 0., M=sp.diags(m))
    assert r.info["status"] == "order_open"


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("ratio", [1e-60, 1e-200])
def test_shift_on_an_eigenvalue_with_very_light_masses(ratio, coupled):
    """Rows of light masses are as soft as the others here, whatever their entries."""
    n = 40
    rng = np.random.default_rng(3)
    c = rng.random(n - 1) + .1
    B = sp.diags([np.r_[c, 0] + np.r_[0, c] + .01, -c, -c], [0, 1, -1])
    C = sp.diags([np.ones(n), .2 * c, .2 * c], [0, 1, -1]) if coupled else sp.eye(n)
    w = la.eigh(B.toarray(), C.toarray(), eigvals_only=True)
    root = np.ones(n)
    root[[4, 17, 30]] = 2.**np.round(np.log2(ratio) / 2)
    D = sp.diags(root)
    for i in (0, 12, 25):
        r = eigen.near(D @ B @ D, 3, w[i], M=D @ C @ D)
        assert r.info["converged"]
        expected = np.sort(w[np.argsort(abs(w - w[i]))[:3]])
        np.testing.assert_allclose(r.eigenvalues, expected, rtol=0, atol=1e-9)


def test_rows_without_stiffness_and_a_coupled_mass():
    """The mass of a vector can cancel in the empty rows of A."""
    M = np.array([[1.7664748939538306, -2.290861824055239], [-2.290861824055239, 5.978950340529554]])
    r = eigen.near(np.diag([1., 0.]), 1, -0.011252127264833678, M=M)
    assert r.info["converged"] and abs(r.eigenvalues[0]) < 1e-12
    for seed in range(40):
        rng = np.random.default_rng(seed)
        B, C = rng.standard_normal((2, 4, 4))
        A = B @ B.T + np.eye(4)
        A[-1] = A[:, -1] = 0
        M = C @ C.T + .1 * np.eye(4)
        w = la.eigh(A, M, eigvals_only=True)
        r = eigen.near(A, 1, -.1 * w[1], M=M)
        assert r.info["converged"] and abs(r.eigenvalues[0]) < 1e-10 * w[-1]


@pytest.mark.parametrize("kind", ["diagonal", "chain", "dense"])
def test_closest_next_to_a_large_shift(kind):
    # The differences are a few rounding errors of the eigenvalues, but exact in A - sigma I.
    for seed in range(40):
        rng = np.random.default_rng(seed)
        n = int(rng.choice([2, 5, 40]))
        k = 1 if n == 2 else 2
        if kind == "dense":
            B = np.triu(rng.integers(-5, 6, (n, n)), 1).astype(float)
        else:
            B = np.diag(rng.integers(-5, 6, n - 1) * (kind == "chain"), 1).astype(float)
        B = B + B.T + np.diag(rng.integers(-30, 31, n))
        r = eigen.near(sp.csr_matrix(B + 2.**52 * np.eye(n)), k, 2.**52, seed=seed)
        assert r.info["converged"]
        V = r.eigenvectors
        found = np.sort(abs(np.sum(V * (B @ V), axis=0)))
        np.testing.assert_allclose(found, np.sort(abs(la.eigvalsh(B)))[:k], atol=1e-10)
    r = eigen.near(sp.diags([2.**52 + 1, 2.**52 - 4]), 1, 2.**52)
    assert r.info["converged"] and r.eigenvalues[0] == 2.**52 + 1


@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.parametrize("a, b", [(0, 0), (900, 0), (-900, 0), (0, 951), (0, -951),
                                  (900, 500), (-600, 401), (-900, -900)])
def test_near_in_extreme_units(a, b, hermitian):
    A, M = random_pencil(6, 5, seed=3)
    if hermitian:
        q = sp.diags(np.exp(1j * np.arange(30.)))
        A, M = (q @ A @ q.conj()).tocsr(), (q @ M @ q.conj()).tocsr()
    w = la.eigvalsh(A.toarray(), M.toarray())
    sigma = .6 * w[10] + .4 * w[11]

    def scale(X, e):
        return X * 2.**(e // 2) * 2.**(e - e // 2)

    r = eigen.near(scale(A, a), 3, np.ldexp(sigma, a - b), M=scale(M, b), hermitian=hermitian)
    assert r.info["converged"] and r.info["sigma"] == np.ldexp(sigma, a - b)
    values = np.ldexp(r.eigenvalues, b - a)
    np.testing.assert_allclose(values, np.sort(w[np.argsort(abs(w - sigma))[:3]]), rtol=1e-10)
    V = scale(r.eigenvectors, b // 2) * np.sqrt(2.)**(b % 2)
    np.testing.assert_allclose(V.conj().T @ (M @ V), np.eye(3), atol=1e-12)
    # residuals and limit in the units of the caller
    unit = 2.**(a - b / 2)
    assert np.all(r.residuals <= r.info["tol"]) and 1e-14 < r.info["tol"] / unit < 1e-6
    if not b:
        R = scale(A, a) @ r.eigenvectors - (M @ r.eigenvectors) * r.eigenvalues
        np.testing.assert_allclose(la.norm(R / unit, axis=0), r.residuals / unit, atol=1e-13)


@pytest.mark.parametrize("seed, n, k, mass, tol", [
    (7, 5, 3, "chain", 1e-15), (107, 4, 2, None, 1e-15), (93, 5, 3, "heavy", 1e-14),
    (437, 5, 2, None, 5e-16)])
def test_limits_next_to_rounding(seed, n, k, mass, tol):
    """The last step may lose a vector, and the Rayleigh quotient can have a larger residual."""
    B = np.random.default_rng(seed).normal(size=(n, n))
    A, M, sigma = B + B.T, None, .1
    if mass == "chain":
        A, M, sigma = np.diag(np.arange(5.)), np.eye(n) + B @ B.T / n, 0.
        A[0, 1] = A[1, 0] = 1e-14
    elif mass == "heavy":
        M = np.diag([1e4, 1., 1., 1., 1.])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = eigen.near(A, k, sigma, M=M, tol=tol)
    w = la.eigh(A, M, eigvals_only=True)
    w = np.sort(w[np.argsort(abs(w - sigma))[:k]])
    assert len(r.eigenvalues) == k or not r.info["converged"]
    assert np.all(np.min(abs(r.eigenvalues[:, None] - w), axis=1) < 1e-12)
    if np.finfo(np.longdouble).eps < 1e-18:
        X = r.eigenvectors.astype(np.longdouble)
        R = A @ X - (X if M is None else M.astype(np.longdouble) @ X) * r.eigenvalues
        assert np.all(np.linalg.norm(R.astype(float), axis=0) <= 1.1 * tol)


def test_solver_that_fails_later():
    """A solve above shift_tol raises in the last step as well."""
    failed = 0
    for seed in range(12):
        B = np.random.default_rng(seed).normal(size=(5, 5))
        A = B + B.T
        for good in range(1, 12):
            calls = []

            def solve(z, b):
                calls.append(1)
                return la.solve(A - z * np.eye(5), b) if len(calls) <= good else 0. * b

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    eigen.near(A, 2, .1, tol=5e-16, solve_shift=solve)
            except ValueError as exc:
                assert "shift_tol" in str(exc)
                failed += 1
            else:
                assert len(calls) <= good
    assert failed
