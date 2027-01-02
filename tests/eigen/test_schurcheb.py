# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb against dense reference eigenvalues on self-made problems."""

import warnings

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import schurilu.eigen as ae
from schurilu.eigen._block_space import BlockSpace
from schurilu.eigen._schurcheb._dd import decompose
from schurilu.eigen._schurcheb._schur import ShiftedSchur, SplitPencil
from schurilu.eigen._schurcheb._solver import chebyshev_nodes, orthonormal_basis
from schurilu.utils import fd3d as laplacian


def mass_1d(n):
    """P1 finite element mass matrix on a uniform grid with ``n`` interior nodes."""
    h = 1.0 / (n + 1)
    return sp.diags([np.full(n - 1, h / 6), np.full(n, 4 * h / 6), np.full(n - 1, h / 6)],
                    [-1, 0, 1], format="csr")


def stiff_1d(n):
    h = 1.0 / (n + 1)
    return sp.diags([np.full(n - 1, -1 / h), np.full(n, 2 / h), np.full(n - 1, -1 / h)],
                    [-1, 0, 1], format="csr")


def fem_2d(nx, ny):
    """Q1-like tensor product pencil (K, M) on the unit square, both SPD."""
    Kx, Ky, Mx, My = stiff_1d(nx), stiff_1d(ny), mass_1d(nx), mass_1d(ny)
    K = sp.kron(My, Kx) + sp.kron(Ky, Mx)
    M = sp.kron(My, Mx)
    return K.tocsr(), M.tocsr()


def random_pencil(nx, ny, seed=0):
    """SPD pencil with random weights on the 5-point grid graph."""
    rng = np.random.default_rng(seed)
    P = laplacian(nx, ny).tocoo()
    off = P.row < P.col
    r, c = P.row[off], P.col[off]
    n = nx * ny

    def spd(scale, shift):
        v = -rng.uniform(0.2, 1.0, r.size) * scale
        W = sp.coo_matrix((np.r_[v, v], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
        d = np.abs(W).sum(axis=1).A1 + rng.uniform(0.0, shift, n)
        return (W + sp.diags(d)).tocsr()

    return spd(1.0, 0.5), spd(0.2, 1.0)


def reference(A, M=None):
    Ad = A.toarray()
    if M is None:
        return np.linalg.eigvalsh(Ad)
    return sla.eigh(Ad, M.toarray(), eigvals_only=True)


def _expected(w, a, b, nev):
    w = w[:nev]
    return w[(w >= a) & (w <= b)]


def _check(A, M, r, a, b, nev, rtol):
    ref = _expected(reference(A, M), a, b, nev)
    assert len(r.eigenvalues) == len(ref)
    np.testing.assert_allclose(r.eigenvalues, ref, rtol=rtol, atol=rtol * max(abs(a), abs(b)))
    V = r.eigenvectors
    assert V.shape == (A.shape[0], len(ref))
    Mv = V if M is None else M @ V
    R = A @ V - Mv * r.eigenvalues
    np.testing.assert_allclose(np.linalg.norm(R, axis=0), r.residuals, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(V.T @ Mv, np.eye(len(ref)), atol=1e-8)


def test_nodes_are_chebyshev_lobatto():
    s = chebyshev_nodes(0.0, 2.0, 5)
    np.testing.assert_allclose(s, 1 + np.cos(np.arange(5) * np.pi / 4))
    assert chebyshev_nodes(1.0, 3.0, 1)[0] == 2.0


@pytest.mark.parametrize("partition", ["auto", "spectral"])
def test_laplacian_3d(partition):
    A = laplacian(12, 12, 12)
    r = ae.schurcheb(A, a=0.5, b=1.0, nev=30, partition=partition)
    _check(A, None, r, 0.5, 1.0, 30, 1e-10)


def test_laplacian_2d_more_nodes_is_exact():
    A = laplacian(40, 40)
    r = ae.schurcheb(A, a=0.0, b=0.5, nev=20, nnode=16)
    _check(A, None, r, 0.0, 0.5, 20, 1e-10)


def test_generalized_fem():
    A, M = fem_2d(30, 25)
    r = ae.schurcheb(A, M, a=0.0, b=400.0, nev=20)
    _check(A, M, r, 0.0, 400.0, 20, 1e-8)


def test_random_pencil_and_options():
    A, M = random_pencil(30, 20, seed=3)
    w = reference(A, M)
    a, b = w[0] - 0.1, 0.5 * (w[14] + w[15])
    # Fewer nodes give a coarser Chebyshev approximation, hence the looser tolerance.
    for kw, rtol in ((dict(), 1e-8), (dict(m=40), 1e-8),
                     (dict(ndom=4, nnode=6), 1e-4)):
        r = ae.schurcheb(A, M, a=a, b=b, nev=15, **kw)
        _check(A, M, r, a, b, 15, rtol)


def test_ritz_values_and_dict_access():
    A = laplacian(15, 15)
    r = ae.schurcheb(A, a=0.0, b=0.3, nev=10)
    assert r["eigenvalues"] is r.eigenvalues
    assert len(r.info["ritz_values"]) == 10
    inside = r.info["ritz_values"][(r.info["ritz_values"] >= 0) & (r.info["ritz_values"] <= 0.3)]
    np.testing.assert_array_equal(inside, r.eigenvalues)
    w, V = r
    assert V.shape[1] == len(w)


def test_eigvecs_off():
    A = laplacian(10, 10)
    r = ae.schurcheb(A, a=0.0, b=1.0, nev=5, eigvecs=False)
    assert r.eigenvectors is None and len(r.eigenvalues) == len(r.residuals)


def test_node_vectors_improve_accuracy():
    # [a, b] holds many more eigenvalues than nev: the interpolation, not the
    # Krylov tolerance, limits accuracy, and more Ritz vectors per node help.
    A = laplacian(30, 30)
    w = sla.eigh(A.toarray(), eigvals_only=True)[:20]
    ref = w[w <= 0.6]
    errs = {}
    for nv in (20, None):
        r = ae.schurcheb(A, a=0.0, b=0.6, nev=20, ndom=8, node_vectors=nv)
        assert len(r.eigenvalues) == len(ref)
        errs[nv] = np.max(np.abs(r.eigenvalues - ref) / ref)
    assert errs[None] < errs[20] / 10
    assert errs[None] < 1e-6
    with pytest.raises(ValueError):
        ae.schurcheb(A, a=0.0, b=0.6, nev=20, node_vectors=0)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 9])
def test_default_partition_of_small_matrices(n):
    G = np.random.default_rng(n).standard_normal((n, n))
    path = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n)).tocsr()
    M = sp.diags(np.arange(1., n + 1)).tocsr()
    for A in (path, sp.csr_matrix(G + G.T)):
        for mass in (None, M):
            w = sla.eigh(A.toarray(), None if mass is None else M.toarray(), eigvals_only=True)
            r = ae.schurcheb(A, mass, w[0] - 1., w[-1] + 1.)
            np.testing.assert_allclose(r.eigenvalues, w, atol=1e-10)
            assert r.info["converged"]
            assert len(ae.schurcheb(A, mass, w[0] - 2., w[0] - 1.).eigenvalues) == 0


def test_partition():
    A = laplacian(20, 20)
    dd = decompose(A, None, 4)
    assert sorted(dd.perm) == list(range(A.shape[0]))
    B = SplitPencil(A, None, dd).B.tocoo()
    dom = np.repeat(np.arange(dd.ndom), np.diff(dd.dom_ptr))
    assert np.all(dom[B.row] == dom[B.col])
    assert 0 < dd.n_interface < A.shape[0] // 2


def test_schur_complement_matches_dense():
    A, M = fem_2d(12, 10)
    split = SplitPencil(A, M, decompose(A, M, 4))
    S = ShiftedSchur(split, 30., split.interface(30.))
    B, F, C = ((X - 30 * Y).toarray() for X, Y in ((split.B, split.MB), (split.F, split.MF),
                                                   (split.C, split.MC)))
    Z = np.random.default_rng(1).standard_normal((split.C.shape[0], 3))
    Y = np.linalg.solve(B, F @ Z)
    np.testing.assert_allclose(S.matvec(Z[:, 0]), (C @ Z - F.T @ Y)[:, 0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(S.extend(Z), np.vstack([-Y, Z]), rtol=1e-10, atol=1e-10)


def test_partition_of_the_user():
    A = laplacian(16, 16)
    dd = decompose(A, None, 4)
    r = ae.schurcheb(A, a=0., b=.5, nev=12, partition=(dd.perm, dd.dom_ptr))
    _check(A, None, r, 0., .5, 12, 1e-9)
    for bad in ((np.arange(256), [0, 10, 300]), (np.arange(256), [0, 128, 240]),
                (np.arange(5), [0, 2])):
        with pytest.raises(ValueError):
            ae.schurcheb(A, partition=bad)


def test_basis_drops_dependent_columns():
    X = np.random.default_rng(0).standard_normal((50, 6)) * 10. ** np.arange(-60, 60, 20)
    Y = np.hstack([X, X @ np.ones((6, 2)), np.zeros((50, 1))])
    Q = orthonormal_basis(BlockSpace(np.eye(50)), Y)
    assert Q.shape == (50, 6)
    np.testing.assert_allclose(Q.T @ Q, np.eye(6), atol=1e-14)
    unit = X / np.linalg.norm(X, axis=0)
    np.testing.assert_allclose(Q @ (Q.T @ unit), unit, atol=1e-13)


@pytest.mark.parametrize("options", [
    dict(nev=0), dict(nnode=0), dict(ndom=0),
    dict(a=1., b=1.), dict(partition="metis"), dict(node_tol=0.), dict(m=0),
    dict(M=-np.eye(64)), dict(M=np.eye(5))])
def test_bad_arguments(options):
    with pytest.raises(ValueError):
        ae.schurcheb(laplacian(8, 8), **options)


# Convergence reports

def check_report(A, M, r, b):
    V = r.eigenvectors
    MV = V if M is None else M @ V
    want = np.linalg.norm(A @ V - MV * r.eigenvalues, axis=0) / (b * np.linalg.norm(MV, axis=0))
    np.testing.assert_allclose(r.info["relative_residuals"], want, rtol=1e-3, atol=1e-13)
    assert r.info["nconv"] == np.count_nonzero(want <= 1e-5)


def coarse_case():
    A, M = fem_2d(30, 27)
    w = reference(A, M)
    return A, M, .5 * (w[14] + w[15])


def test_accurate_result_is_converged():
    A, M, b = coarse_case()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = ae.schurcheb(A, M, 0., b, nev=15, ndom=6, nnode=12)
    assert r.info["converged"] and r.info["nconv"] == 15 and not r.info["truncated"]
    check_report(A, M, r, b)


def test_coarse_result_is_reported():
    A, M, b = coarse_case()
    options = dict(nev=15, ndom=6, nnode=2, node_vectors=15)
    with pytest.warns(RuntimeWarning, match="relative residual above tol"):
        r = ae.schurcheb(A, M, 0., b, **options)
    assert not r.info["converged"] and r.info["nconv"] < 15
    check_report(A, M, r, b)
    # The limit only affects the report.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = ae.schurcheb(A, M, 0., b, tol=1., **options)
    np.testing.assert_array_equal(s.eigenvalues, r.eigenvalues)
    assert s.info["nconv"] == 15
    # With one node values are missing, which the inaccurate pair above b shows.
    with pytest.warns(RuntimeWarning, match="too inaccurate to tell"):
        s = ae.schurcheb(A, M, 0., b, tol=1., nev=15, ndom=6, nnode=1, node_vectors=15)
    assert len(s.eigenvalues) < 15 and not s.info["converged"]


@pytest.mark.parametrize("scale", [1e-9, 1., 1e9])
def test_report_does_not_depend_on_the_scale(scale):
    A = laplacian(20, 20)
    r = ae.schurcheb(scale * A, a=0., b=.3 * scale, nev=20, ndom=4)
    assert r.info["converged"]
    r = ae.schurcheb(scale * A, a=0., b=.3 * scale, nev=20, ndom=4, nnode=1, node_vectors=20)
    assert not r.info["converged"]


def test_interval_with_more_than_neig_eigenvalues():
    A = laplacian(16, 16)
    w = reference(A)
    b = .5 * (w[9] + w[10])
    r = ae.schurcheb(A, a=0., b=b, nev=10)
    assert len(r.eigenvalues) == 10 and r.info["converged"]
    with pytest.warns(RuntimeWarning, match="not complete"):
        r = ae.schurcheb(A, a=0., b=b, nev=9)
    assert len(r.eigenvalues) == 9 and r.info["truncated"] and not r.info["converged"]
    assert len(r.info["ritz_values"]) == 9


def test_empty_interval_and_bad_tolerance():
    A = laplacian(10, 10)
    r = ae.schurcheb(A, a=-2., b=-1., nev=4)
    assert len(r.eigenvalues) == 0 and r.info["nconv"] == 0 and r.info["converged"]
    for tol in (0., -1., np.nan):
        with pytest.raises(ValueError, match="tol"):
            ae.schurcheb(A, a=0., b=1., tol=tol)


def scaled_unknowns():
    """A pencil whose unknowns have units over seven orders of magnitude."""
    A = laplacian(12, 12)
    w = reference(A)
    S = sp.diags(10. ** (7. * np.random.default_rng(1).random(A.shape[0])))
    return (S @ A @ S).tocsr(), (S @ S).tocsr(), w[:8], .9*w[7] + .1*w[8]


def test_units_of_the_unknowns_do_not_move_the_interval():
    A, M, want, b = scaled_unknowns()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = ae.schurcheb(A, M, 0., b, nev=12, ndom=4)
    np.testing.assert_allclose(r.eigenvalues, want, rtol=1e-6)


@pytest.mark.parametrize("seed", range(3))
def test_inaccurate_pair_above_the_interval_is_reported(seed):
    """A Ritz value above b can belong to an eigenvalue in [a, b]."""
    A = laplacian(8, 8, 8)
    w = sla.eigvalsh(A.toarray())
    with pytest.warns(RuntimeWarning, match="too inaccurate to tell"):
        r = ae.schurcheb(A, a=.638, b=.7092, nev=9, nnode=1, seed=seed)
    assert len(r.eigenvalues) < np.count_nonzero((w >= .638) & (w <= .7092))
    assert not r.info["converged"]


@pytest.mark.parametrize("block, count, b, nev", [
    (3*np.eye(3) - 1, 90, 1e-3, 90), (4*np.eye(4) - 1, 70, 1e-3, 70),
    (laplacian(22, 1).toarray(), 22, .306719, 88)])
def test_many_equal_components(block, count, b, nev):
    A = sp.block_diag([block] * count, format="csr")
    r = ae.schurcheb(A, a=-1e-3, b=b, nev=nev)
    w = np.sort(np.tile(sla.eigvalsh(block), count))
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, w[w <= b], atol=1e-10)


def test_small_search_space_with_a_complete_result():
    n = 200
    A = sp.csr_matrix(n*np.eye(n) - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = ae.schurcheb(A, a=-.01, b=100., nev=5)
    assert r.info["converged"] and r.info["basis_rank"] < 5
    np.testing.assert_allclose(r.eigenvalues, [0.], atol=1e-10)


def test_complex_matrix_names_another_solver():
    with pytest.raises(TypeError, match="eigen.near"):
        ae.schurcheb(sp.csr_matrix(np.array([[2., 1j], [-1j, 2.]])))


@pytest.mark.parametrize("X", [lambda x: x, spla.aslinearoperator(sp.eye(5))])
def test_operators_are_rejected(X):
    with pytest.raises(TypeError, match="explicit"):
        ae.schurcheb(X)


def test_default_options_on_a_larger_problem():
    A = laplacian(20, 20, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = ae.schurcheb(A, a=0., b=.35, nev=17)
    assert r.info["converged"] and r.info["ndom"] == 16 and len(r.eigenvalues) == 17
    assert r.info["relative_residuals"].max() < 1e-6


@pytest.mark.parametrize("nev,b", [(1, .23), (4, .4)])
def test_few_eigenvalues(nev, b):
    """Lanczos needs more than 2 nev steps per cycle here."""
    A = laplacian(12, 12, 12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = ae.schurcheb(A, a=0., b=b, nev=nev)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, np.linalg.eigvalsh(A.toarray())[:nev], rtol=1e-10)


def test_eigenvalues_below_the_interval_count():
    with pytest.warns(RuntimeWarning, match="nev=10 eigenvalues lie below b"):
        r = ae.schurcheb(laplacian(12, 12), a=3., b=3.2, nev=10)
    assert not len(r.eigenvalues) and not r.info["converged"]


# Is the interval complete?

def quiet(*args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return ae.schurcheb(*args, **options)


@pytest.mark.parametrize("shift", [0., 1e6, -1e6])
def test_eigenvalue_just_inside_of_b(shift):
    lowest = 4 - 4 * np.cos(np.pi / 51)
    A = laplacian(50, 50) + shift * sp.identity(2500)
    r = quiet(A.tocsr(), a=shift, b=shift + lowest + 1e-7, nev=1)
    assert len(r.eigenvalues) == 1 or not r.info["converged"]


def test_eigenvalue_at_b():
    h = 2.**-16
    A = np.array([[2., h], [h, 1. + h * h]])    # the smallest one is 1
    r = quiet(A, b=1., nev=1, ndom=1, nnode=1)
    assert len(r.eigenvalues) == 1 or not r.info["converged"]
    # With units of the unknowns far apart
    T = np.array([[.01, 2 / 3], [0., 1.]])
    r = quiet(T.T @ np.array([[2., -1.], [-1., 2.]]) @ T, T.T @ T, b=1.01, nev=1, ndom=1, nnode=1)
    assert len(r.eigenvalues) == 1 or not r.info["converged"]


@pytest.mark.parametrize("diagonal, interior, b", [([1., 2., 3., 4.], 3, 2.1),
                                                   ([10., 1., 3.], 1, 4.)])
def test_nev_too_small_for_a_small_search_space(diagonal, interior, b):
    partition = np.arange(len(diagonal)), [0, interior]
    r = quiet(np.diag(diagonal), b=b, nev=1, node_vectors=1, partition=partition)
    assert r.eigenvalues == pytest.approx([1.]) and not r.info["converged"]


def test_ends_far_apart():
    r = ae.schurcheb(np.diag([1.00000001, 2.]), a=-1e6, b=1.)
    assert len(r.eigenvalues) == 0


def test_node_on_an_eigenvalue_of_a_subdomain():
    with pytest.warns(RuntimeWarning, match="more than nev"):
        r = ae.schurcheb(np.diag([1., 2., 3., 4.]), b=3., nev=1, ndom=1)
    assert r.eigenvalues == pytest.approx([1.]) and r.info["truncated"]


def test_zero_matrix():
    r = ae.schurcheb(np.zeros((2, 2)))
    assert r.info["converged"] and np.all(r.info["relative_residuals"] == 0.)


def test_residuals_and_lengths_of_the_returned_vectors():
    c = 5e11
    A = sp.csr_matrix([[c + 1, -c], [-c, c + 1]])
    r = quiet(A, b=2., nev=1, ndom=1)
    V = r.eigenvectors
    np.testing.assert_allclose(r.residuals, np.linalg.norm(A @ V - V * r.eigenvalues, axis=0))


def test_partition_with_fractions():
    with pytest.raises(ValueError, match="integers"):
        ae.schurcheb(np.diag([1., 2.]), b=1.5, partition=([.1, 1.1], [.2, 1.9]))


@pytest.mark.parametrize("seed", [126, 773])
def test_end_on_an_eigenvalue(seed):
    """Rounding errors can put the computed eigenvalue above b."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(30, 120))
    R = sp.random(n, n, 3 / n, random_state=seed)
    R = R + R.T
    A = sp.csr_matrix(sp.diags(np.asarray(abs(R).sum(1)).ravel() + rng.uniform(0, .3, n)) - R)
    M = sp.diags(10.**rng.uniform(-1, 1, n), format="csr")
    w, V = sla.eigh(A.toarray(), M.toarray())
    error = np.finfo(float).eps * abs(A).sum(axis=1).max() * (V**2).sum(axis=0)
    for count in range(1, 12):
        for b in (w[count - 1], w[count - 1] - 30 * error[count - 1]):
            r = ae.schurcheb(A, M, 0., b, count + 1)
            assert len(r.eigenvalues) == count or not r.info["converged"]


def test_end_with_very_different_units():
    """The bound of the rounding errors grows with the units of the unknowns, the errors do not."""
    A = laplacian(12, 12)
    S = sp.diags(10.**(7 * np.random.default_rng(0).random(144)))
    w = reference(A)
    r = ae.schurcheb(S @ A @ S, S @ S, 0., w[8] / 1.01, nev=12, ndom=4)
    assert r.info["converged"]
    np.testing.assert_allclose(r.eigenvalues, w[:8])


@pytest.mark.parametrize("b", [1e-9, 1e-12, 1e-13])
def test_interval_shorter_than_the_rounding_errors(b):
    for seed in range(12):
        R = sp.random(40, 40, .15, random_state=seed)
        R = R + R.T + sp.diags([1., 1.], [-1, 1], shape=(40, 40))
        A = sp.csr_matrix(sp.diags(np.asarray(R.sum(1)).ravel()) - R)    # a connected graph
        r = ae.schurcheb(A, b=b, nev=3, ndom=1, maxiter=5)
        assert len(r.eigenvalues) == 1 or not r.info["converged"]
