"""General Krylov-Schur eigensolvers on real and complex operators."""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from schurilu import eigen


def _verify(A, result, tol):
    w, X = result
    assert isinstance(result, eigen.GeneralEigResult)
    assert result.converged and result.nconv == len(w)
    assert result["schur_vectors"] is result.schur_vectors
    Q = result.schur_vectors
    T = result.info["schur_form"]
    np.testing.assert_allclose(Q.conj().T @ Q, np.eye(len(w)), atol=1.e-11)
    np.testing.assert_allclose(result.info["schur_residuals"],
                               la.norm(A @ Q - Q @ T, axis=0), atol=1.e-11)
    np.testing.assert_allclose(result.residuals, la.norm(A @ X - X*w, axis=0), atol=1.e-11)
    assert np.max(result.residuals) <= tol
    assert np.max(result.info["schur_residuals"]) <= tol
    np.testing.assert_allclose(la.norm(X, axis=0), 1., atol=1.e-11)
    Y = result.left_eigenvectors
    if Y is not None:
        np.testing.assert_allclose(result.left_residuals,
                                   la.norm(A.conj().T @ Y - Y*w.conj(), axis=0), atol=1.e-11)
        assert np.max(result.left_residuals) <= tol
        np.testing.assert_allclose(result.condition_numbers, 1. / np.abs((Y.conj().T @ X).diagonal()))


def test_real_schur_pair_and_nonnormal_subspace():
    n = 55
    rng = np.random.default_rng(1)
    orth = la.qr(rng.normal(size=(n, n)))[0]
    T = np.diag(np.linspace(-1., 4., n)) + np.triu(.2*rng.normal(size=(n, n)), 1)
    T[:2, :2] = [[5., -9.], [3., 5.]]
    T[:2, 2:] *= 10.
    A = orth @ T @ orth.T
    r = eigen.eigs(sp.csr_matrix(A), 1, m=10, left=True, tol=1.e-9)
    _verify(A, r, 1.e-9)
    assert r.info["real_schur"] and r.restarts > 0
    assert np.isrealobj(r.schur_vectors)
    np.testing.assert_allclose(r.eigenvalues, [5.+1j*np.sqrt(27.), 5.-1j*np.sqrt(27.)],
                               atol=1.e-8)
    np.testing.assert_allclose(la.svdvals(orth[:, :2].T @ r.schur_vectors), 1., atol=1.e-10)
    assert np.all(r.condition_numbers > 1.2)


@pytest.mark.parametrize("scale", [1.e-200, 1.e200])
@pytest.mark.parametrize("complex_data", [False, True])
def test_extreme_units_in_restarted_nonnormal_solve(scale, complex_data):
    A = la.block_diag([[6., 8.], [-4., 6.]], np.diag(np.linspace(-2., 3., 16)))
    A[:2, 2:] = .25
    expected = [6.+1j*np.sqrt(32.), 6.-1j*np.sqrt(32.)]
    if complex_data:
        A = A + 1j*np.eye(len(A))
        expected = [expected[0] + 1j]
    r = eigen.eigs(scale*A, 1, m=7, left=True, tol=1.e-8*scale)
    assert r.converged and r.restarts > 0
    w, X = r
    Y = r.left_eigenvectors
    Q, T = r.schur_vectors, r.info["schur_form"]
    # Check in ordinary units so the reference norms neither overflow
    # nor underflow when forming squares.
    np.testing.assert_allclose(w/scale, expected, atol=1.e-8, rtol=0.)
    for residual in (A @ X - X*(w/scale), A.conj().T @ Y - Y*(w.conj()/scale),
                     A @ Q - Q @ (T/scale)):
        assert max(la.norm(residual, axis=0)) <= 1.e-8


@pytest.mark.parametrize("which", ["LM", "SM", "LR", "SR", "LI", "SI"])
def test_complex_spectrum_selection(which):
    d = np.array([1.+.2j, -4.+1.j, 3.-7.j, -1.-2.j, 6.+.6j, 2.+3.j])
    A = np.diag(d) + np.diag(np.full(len(d)-1, 1.5j), 1)
    target = {"M": np.abs(d), "R": d.real, "I": d.imag}[which[1]]
    order = np.argsort(target if which[0] == "S" else -target)
    r = eigen.eigs(A, 3, which=which, left=True, tol=1.e-11)
    _verify(A, r, 1.e-11)
    assert not r.info["real_schur"]
    np.testing.assert_allclose(r.eigenvalues, d[order[:3]], atol=1.e-11)


@pytest.mark.parametrize("sigma", [1.2, 1.2+.6j])
@pytest.mark.parametrize("sparse", [True, False])
def test_factored_shift_reuses_adjoint(sigma, sparse):
    d = np.linspace(-1., 4., 41)
    A = np.diag(d) + np.diag(np.full(40, .06), 1)
    op = sp.csr_matrix(A) if sparse else A
    r = eigen.eigs(op, 3, sigma=sigma, left=True, tol=1.e-9, m=14)
    _verify(A, r, 1.e-9)
    np.testing.assert_allclose(r.eigenvalues, d[np.argsort(np.abs(d-sigma))[:3]], atol=1.e-9)
    assert r.info["factorizations"] == 1
    assert r.info["shift_solves"] >= 14
    assert r.info["shift_max_relative_residual"] <= 1.e-8


def test_matrix_free_shifted_solve_and_product_accounting():
    n = 27
    d = np.linspace(.5, 4., n)
    A = np.diag(d) + np.diag(np.full(n-1, .025), 1)
    shift = 3.25+.04j
    count = []
    solves = []
    buffer = np.empty(n)

    def product(M, x):
        assert x.ndim == 1 and not np.iscomplexobj(x)
        count.append(1)
        buffer[:] = M @ x
        x.fill(0.)
        return buffer

    def solve(M, z, b):
        solves.append(z)
        b[:] = la.solve(M - z*np.eye(n), b)
        return b

    op = LinearOperator((n, n), matvec=lambda x: product(A, x),
                        rmatvec=lambda x: product(A.T, x), dtype=float)
    r = eigen.eigs(op, 2, sigma=shift, solve_shift=lambda z, x: solve(A, z, x), left=True,
                   solve_adjoint_shift=lambda z, x: solve(A.T, z, x), m=12)
    _verify(A, r, 1.e-8)
    np.testing.assert_allclose(r.eigenvalues, d[np.argsort(np.abs(d-shift))[:2]], atol=1.e-8)
    assert set(solves) == {shift, shift.conjugate()}
    assert len(count) == r.matvecs and len(solves) == r.info["shift_solves"]


def test_repeated_target_and_invariant_start():
    n = 48
    d = np.r_[np.full(3, 100.), np.arange(1., n-2)]
    A = np.diag(d)
    v0 = np.eye(n)[:, -1].copy()
    v0.setflags(write=False)
    r = eigen.eigs(A, 3, v0=v0, tol=1.e-9)
    _verify(A, r, 1.e-9)
    assert r.info["block_width"] == 4
    np.testing.assert_allclose(r.eigenvalues, 100., atol=1e-9)
    np.testing.assert_allclose(la.svdvals(r.schur_vectors[:3, :]), 1., atol=1.e-11)
    np.testing.assert_array_equal(v0, np.eye(n)[:, -1])


def test_condition_estimate_and_full_spectrum():
    A = np.array([[2., 50.], [0., 1.]])
    r = eigen.eigs(A, 2, allow_dense=True, left=True)
    _verify(A, r, 1.e-8)
    np.testing.assert_allclose(r.condition_numbers, np.sqrt(2501.))
    scalar = eigen.eigs(np.array([[1.j]]), 1, left=True)
    np.testing.assert_allclose(scalar.eigenvalues, 1.j)


def test_unfinished_cycles_report_true_residuals():
    A = np.diag(np.arange(50.)) + np.diag(np.ones(49), 1)
    r = eigen.eigs(A, 2, m=6, maxiter=1, left=True)
    assert not r.converged and r.nconv == 0 and r.info["reason"] == "iteration_limit"
    w, V = r
    np.testing.assert_allclose(r.residuals, la.norm(A @ V - V*w, axis=0))
    np.testing.assert_allclose(r.left_residuals,
                               la.norm(A.T @ r.left_eigenvectors - r.left_eigenvectors*w.conj(), axis=0))
    assert r.restarts == 0


@pytest.mark.parametrize("options", [
    dict(k=0), dict(k=9), dict(k=10, allow_dense=True), dict(m=2), dict(m=10),
    dict(which="SA"), dict(left="yes"), dict(tol=-1.), dict(shift_tol=0.), dict(seed=-2),
    dict(maxiter=0), dict(v0=np.ones((9, 3))), dict(v0=np.zeros(9)), dict(v0=np.ones(12)),
    dict(sigma=np.inf), dict(sigma=np.nan*1j), dict(sigma=[0]), dict(sigma=1., which="LR"),
    dict(solve_shift=lambda z, b: b), dict(sigma=.3, solve_adjoint_shift=lambda z, b: b),
    dict(left=True, sigma=.3, solve_shift=lambda z, b: b),
    dict(sigma=.3, solve_shift=lambda z, b: b[:-1]), dict(sigma=.3, solve_shift=lambda z, b: b*1j),
    dict(sigma=.3, solve_shift=lambda z, b: b*0.), dict(sigma=.3, solve_shift=lambda z, b: b*np.nan),
])
def test_invalid_eigs_inputs(options):
    with pytest.raises((ValueError, TypeError)):
        eigen.eigs(np.eye(9), **dict({"k": 2}, **options))


@pytest.mark.parametrize("op", [np.eye(7), sp.eye(7)])
def test_shift_on_eigenvalue_fails(op):
    with pytest.raises(ValueError, match="factor"):
        eigen.eigs(op, 2, sigma=1.)


def test_unavailable_capabilities():
    op = SimpleNamespace(shape=(5, 5), dtype=float, matvec=lambda x: x)
    with pytest.raises(ValueError, match="solve_shift"):
        eigen.eigs(op, 2, sigma=.1)
    with pytest.raises(TypeError, match="adjoint"):
        eigen.eigs(op, 2, left=True)
    op.dtype = np.float32
    with pytest.raises(TypeError, match="float64"):
        eigen.eigs(op, 2)


@pytest.mark.parametrize("case", ["complex_pair", "real_shift", "complex_shift", "real_tie"])
def test_adjoint_targets_the_selected_tie(case):
    if case == "complex_pair":
        d, k, seed, kw = [1.j, -1.j, .1], 1, 5, {}
    elif case == "real_shift":
        d, k, seed, kw = [1., -1., 2., 3., 4.], 1, 1, {"sigma": 0.}
    elif case == "complex_shift":
        d, k, seed, kw = [1.+1.j, 1.-1.j, 2., 3., 4.], 1, 0, {"sigma": 1.}
    else:
        d, k, seed, kw = [1.+1.j, 1.+2.j, 1.-1.j, 1.-2.j, 0.], 2, 0, {"which": "lr"}
    A = np.diag(d)
    r = eigen.eigs(A, k, left=True, seed=seed, **kw)
    _verify(A, r, 1.e-8)
    np.testing.assert_allclose(r.info["left_eigenvalues"], r.eigenvalues.conj(), atol=1.e-11)
    assert r.info["which"] == kw.get("which", "lm").upper()


def test_narrow_restart_preserves_repeated_shifted_pairs():
    pair = np.array([[1., .6], [-.5, 1.]])
    A = la.block_diag(pair, pair, pair, np.diag(np.arange(2., 10.)))
    r = eigen.eigs(A, 3, sigma=1., left=True, m=5, tol=1.e-8, maxiter=220)
    _verify(A, r, 1.e-8)
    assert len(r) == 4
    np.testing.assert_allclose(r.eigenvalues, [1.+1j*np.sqrt(.3), 1.-1j*np.sqrt(.3)]*2,
                               atol=1.e-8)
    assert r.info["right_steps"] + r.info["left_steps"] == r.info["shift_solves"]
    for side in ("right_steps", "left_steps"):
        assert r.info[side] <= r.info["arnoldi_budget_per_side"] == 5*220


def test_narrow_restart_has_an_independent_chain_for_a_supplied_start():
    d = np.r_[np.full(3, 100.), np.arange(1., 34.)]
    v0 = np.r_[np.zeros(3), np.full(33, 1.e308)]
    result = eigen.eigs(np.diag(d), 1, v0=v0, m=3, maxiter=160)
    assert result.converged and result.info["block_width"] == 2
    np.testing.assert_allclose(result.eigenvalues, [100.])


@pytest.mark.parametrize("size", [2, 5])
def test_dependent_eigenvectors_never_claim_a_complete_basis(size):
    A = np.eye(size) + np.diag(np.ones(size-1), 1)
    r = eigen.eigs(A, size, allow_dense=True)
    assert not r.converged and r.nconv < size
    assert r.info["reason"] == "ill_conditioned_eigenvectors"
    assert r.info["verified_residuals"] == size
    assert r.info["eigenvector_condition"] > 1.e7
    assert r.info["schur_orthogonality_error"] < 1.e-12
    np.testing.assert_allclose(A @ r.schur_vectors, r.schur_vectors @ r.info["schur_form"],
                               atol=1.e-12)


def test_rank_breakdown_while_residual_chains_are_queued():
    r = eigen.eigs(np.eye(13), 4, m=6, maxiter=5, tol=1.e-25)
    assert r.info["right_steps"] <= 30
    assert r.info["breakdowns"] > 0
    if r.converged:
        assert max(r.residuals) <= 1.e-25
    else:
        assert r.info["reason"] in ("iteration_limit", "subspace_residual")


def test_reject_nonstrings_complex_loss_and_defective_shift_callback():
    A = np.diag([1., 2., 3.])
    with pytest.raises(ValueError, match="which"):
        eigen.eigs(A, 1, which=np.array("LM"))
    op = SimpleNamespace(shape=A.shape, dtype=float, matvec=lambda x: (1.+1.j)*x)
    with pytest.raises(TypeError, match="dtype"):
        eigen.eigs(op, 1)
    with pytest.raises(ValueError, match="residual"):
        eigen.eigs(A, 1, sigma=1.+.1j, left=True,
                   solve_shift=lambda z, x: x/(A.diagonal()-z),
                   solve_adjoint_shift=lambda z, x: x/(A.diagonal()-z.conjugate()))


def test_exact_but_unwanted_start_is_not_a_certificate():
    d = np.arange(1., 31.)
    A = np.diag(d)
    v0 = np.eye(len(A))[:, -2]
    short = eigen.eigs(A, 1, m=4, v0=v0, maxiter=1)
    assert not short.converged and short.info["reason"] == "start_unverified"
    assert short.info["right_steps"] == 4
    full = eigen.eigs(A, 1, m=6, v0=v0, maxiter=400)
    assert full.converged and full.info["start_recheck"]
    np.testing.assert_allclose(full.eigenvalues, [30.])


@pytest.fixture
def without_trexc(monkeypatch):
    """Keep SciPy 1.6's block exchange path covered on newer SciPy releases."""
    original = la.lapack.get_lapack_funcs

    def lookup(name, *args, **kwargs):
        if name == "trexc":
            raise ValueError("LAPACK function trexc could not be found")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(la.lapack, "get_lapack_funcs", lookup)


@pytest.mark.parametrize("real", [True, False])
def test_sorted_schur_fallback_preserves_individual_repeated_blocks(without_trexc, real):
    from schurilu.eigen._krylov_schur import _ordered

    rng = np.random.default_rng(913)
    if real:
        pair = np.array([[5., -.6], [.5, 5.]])
        H = la.block_diag(np.array([[1., -.5], [.2, 1.]]), [3.], pair, pair, [-4.])
        H += np.triu(.01*rng.normal(size=H.shape), 2)
        expected = [5., 5., 5., 5., -4., 3., 1., 1.]
        which = "LM"
    else:
        H = np.diag([.25+.5j, 1.-3.j, 2.+9.j, 2.+9.j, -1.+7.j])
        H += np.triu(.01j*rng.normal(size=H.shape), 1)
        expected = [2.+9.j, 2.+9.j, -1.+7.j, .25+.5j, 1.-3.j]
        which = "LI"
    T, Z, count, _ = _ordered(H, len(H), len(H), which)
    assert count == len(H)
    np.testing.assert_allclose(T.diagonal(), expected, atol=1.e-12)
    np.testing.assert_allclose(Z.conj().T @ Z, np.eye(len(H)), atol=1.e-12)
    np.testing.assert_allclose(H @ Z, Z @ T, atol=1.e-12)
    pairs = [0, 2, 6] if real else []
    np.testing.assert_array_equal(np.flatnonzero(T.diagonal(-1)), pairs)


@pytest.mark.parametrize("sigma", [1., 1.+.6j])
def test_sorted_schur_fallback_shift_and_adjoint(without_trexc, sigma):
    pair = np.array([[1., .6], [-.5, 1.]])
    A = la.block_diag(np.diag(np.arange(2., 8.)), pair, pair)
    r = eigen.eigs(A, 1, sigma=sigma, left=True, tol=1.e-10)
    _verify(A, r, 1.e-10)
    expected = [1.+np.sqrt(.3)*1j]
    if np.isrealobj(sigma):
        expected.append(expected[0].conjugate())
    np.testing.assert_allclose(r.eigenvalues, expected, atol=1.e-10)


def test_sorted_schur_fallback_on_singular_matrices(without_trexc):
    # Rounding errors form tiny conjugate pairs in the null space.
    for seed in range(8):
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(80, 6)) @ rng.normal(size=(6, 80))
        r = eigen.eigs(A, 3, which="SM", seed=seed)
        assert r.converged and np.all(np.abs(r.eigenvalues) < 1e-10)


def test_sorted_schur_fallback_rejects_incomplete_exchange(without_trexc, monkeypatch):
    from schurilu.eigen._krylov_schur import _ordered

    original = la.schur

    def incomplete(A, **kwargs):
        T, Z = original(A)
        return (T, Z, 0) if "sort" in kwargs else (T, Z)

    monkeypatch.setattr(la, "schur", incomplete)
    with pytest.raises(la.LinAlgError, match="too close"):
        _ordered(np.diag([1., 2., 4.]), 1, 1, "LM")


def test_sorted_schur_fallback_at_a_repeated_real_root(without_trexc):
    from schurilu.eigen._krylov_schur import _exchange_adjacent

    # A projection of 2 I can contain a tiny complex pair next to a
    # scalar root. Exchanging the pair must preserve its two-column block.
    eps = np.finfo(float).eps
    H = np.array([[2.-2*eps, -eps, eps], [0., 2., eps], [0., -.5*eps, 2.]])
    T, Z = H.copy(), np.eye(3)
    _exchange_adjacent(T, Z, 1, 0)
    assert T[1, 0] != 0. and T[2, 1] == 0.
    np.testing.assert_allclose(H @ Z, Z @ T, atol=1.e-14)
    A = 2.*np.eye(60)
    r = eigen.eigs(A, 3, m=10, left=True, tol=1.e-10)
    _verify(A, r, 1.e-10)
    np.testing.assert_allclose(r.eigenvalues, 2., atol=1.e-12)
