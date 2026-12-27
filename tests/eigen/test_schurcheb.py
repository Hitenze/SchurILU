# SPDX-License-Identifier: LGPL-2.1-only
"""SchurCheb against dense reference eigenvalues on self-made problems."""


import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import pytest

import schurilu.eigen as ae
from schurilu.eigen._schurcheb._dd import decompose
from schurilu.eigen._schurcheb._schur import SplitPencil
from schurilu.eigen._schurcheb.solver import chebyshev_nodes
from ._problems import fem_2d, laplacian, random_pencil, reference


def _expected(w, a, b, neig):
    w = w[:neig]
    return w[(w >= a) & (w <= b)]


def _check(A, M, r, a, b, neig, rtol):
    ref = _expected(reference(A, M), a, b, neig)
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


def test_dd_structure():
    A = laplacian(20, 20)
    dd = decompose(A, None, 4)
    assert sorted(dd.perm) == list(range(A.shape[0]))
    sp_ = SplitPencil(A, None, dd)
    B = sp_.B.tocoo()
    dom = np.repeat(np.arange(dd.ndom), np.diff(dd.dom_ptr))
    assert np.all(dom[B.row] == dom[B.col])
    assert 0 < dd.n_interface < A.shape[0] // 2


def test_schur_matvec_matches_dense():
    A, M = fem_2d(12, 10)
    sp_ = SplitPencil(A, M, decompose(A, M, 4))
    S = sp_.shifted(30.0)
    B = (sp_.B - 30 * sp_.MB).toarray()
    F = (sp_.F - 30 * sp_.MF).toarray()
    C = (sp_.C - 30 * sp_.MC).toarray()
    Sd = C - F.T @ np.linalg.solve(B, F)
    z = np.random.default_rng(1).standard_normal(S.n)
    np.testing.assert_allclose(S.matvec(z), Sd @ z, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("partition", ["auto", "spectral"])
def test_laplacian_3d(partition):
    A = laplacian(12, 12, 12)
    r = ae.schurcheb(A, a=0.5, b=1.0, neig=30, partition=partition)
    _check(A, None, r, 0.5, 1.0, 30, 1e-10)


def test_laplacian_2d_more_nodes_is_exact():
    A = laplacian(40, 40)
    r = ae.schurcheb(A, a=0.0, b=0.5, neig=20, nnode=16)
    _check(A, None, r, 0.0, 0.5, 20, 1e-10)


def test_generalized_fem():
    A, M = fem_2d(30, 25)
    r = ae.schurcheb(A, M, a=0.0, b=400.0, neig=20)
    _check(A, M, r, 0.0, 400.0, 20, 1e-8)


def test_random_pencil_and_options():
    A, M = random_pencil(30, 20, seed=3)
    w = reference(A, M)
    a, b = w[0] - 0.1, 0.5 * (w[14] + w[15])
    # Fewer nodes give a coarser Chebyshev approximation, hence the looser tolerance.
    for kw, rtol in ((dict(), 1e-8), (dict(krylov="arpack"), 1e-8), (dict(orth_block=4), 1e-8),
                     (dict(ndom=4, nnode=6), 1e-4)):
        r = ae.schurcheb(A, M, a=a, b=b, neig=15, **kw)
        _check(A, M, r, a, b, 15, rtol)


def test_ritz_values_and_dict_access():
    A = laplacian(15, 15)
    r = ae.schurcheb(A, a=0.0, b=0.3, neig=10)
    assert r["eigenvalues"] is r.eigenvalues
    assert len(r.info["ritz_values"]) == 10
    inside = r.info["ritz_values"][(r.info["ritz_values"] >= 0) & (r.info["ritz_values"] <= 0.3)]
    np.testing.assert_array_equal(inside, r.eigenvalues)
    w, V = r
    assert V.shape[1] == len(w)


def test_user_partition_and_reuse():
    A = laplacian(16, 16)
    dd = decompose(A, None, 4)
    s = ae.SchurCheb(A, partition=(dd.perm, dd.dom_ptr))
    r1 = s.solve(0.0, 0.5, 12)
    r2 = s.solve(0.5, 1.0, 12)
    _check(A, None, r1, 0.0, 0.5, 12, 1e-9)
    assert len(r2.eigenvalues) == 0 or r2.eigenvalues.min() >= 0.5
    with pytest.raises(ValueError):
        ae.SchurCheb(A, partition=(np.arange(256), [0, 10, 300]))


def test_check_dd_warns_when_interval_reaches_interior_spectrum():
    A = laplacian(10, 10)
    with pytest.warns(ae.DDQualityWarning):
        ae.schurcheb(A, a=0.0, b=7.9, neig=5, ndom=2, check_dd=True)


def test_check_dd_makes_accuracy_independent_of_the_partition():
    # The spectral partition cuts this grid into 2 x 3 rectangles, and w[7] has
    # an eigenvector that almost vanishes on the cuts.  Its interface part is
    # not among the smallest Schur eigenvectors, because b lies above the
    # smallest interior eigenvalue; refining the partition cures it.
    A, M = fem_2d(30, 27)
    w = reference(A, M)[:16]
    b = 0.5 * (w[14] + w[15])

    def error(partition, check_dd):
        S = ae.SchurCheb(A, M, ndom=6, partition=partition)
        r = S.solve(0.0, b, 15, nnode=6, check_dd=check_dd)
        assert len(r.eigenvalues) == 15
        return np.max(np.abs(r.eigenvalues - w[:15]) / w[:15])

    assert error("spectral", True) < 1e-4 * error("spectral", False)
    for partition in ("auto", "spectral"):
        assert error(partition, True) < 1e-9


def test_check_dd_warns_for_a_user_partition():
    # A partition given by the user cannot be refined: say so instead.
    A, M = fem_2d(30, 27)
    dd = decompose(A, M, 6, "spectral")
    S = ae.SchurCheb(A, M, partition=(dd.perm, dd.dom_ptr))
    with pytest.warns(ae.DDQualityWarning, match="interior blocks have an eigenvalue"):
        S.solve(0.0, 256.0, 15, nnode=6, check_dd=True)


def test_eigvecs_off():
    A = laplacian(10, 10)
    r = ae.schurcheb(A, a=0.0, b=1.0, neig=5, eigvecs=False)
    assert r.eigenvectors is None and len(r.eigenvalues) == len(r.residuals)


def test_node_vectors_improve_accuracy():
    # [a, b] holds many more eigenvalues than neig: the interpolation, not the
    # Krylov tolerance, limits accuracy, and more Ritz vectors per node help.
    A = laplacian(30, 30)
    w = sla.eigh(A.toarray(), eigvals_only=True)[:20]
    ref = w[w <= 0.6]
    errs = {}
    for nv in (20, None):
        r = ae.schurcheb(A, a=0.0, b=0.6, neig=20, ndom=8, node_vectors=nv)
        assert len(r.eigenvalues) == len(ref)
        errs[nv] = np.max(np.abs(r.eigenvalues - ref) / ref)
    assert errs[None] < errs[20] / 10
    assert errs[None] < 1e-6
    with pytest.raises(ValueError):
        ae.schurcheb(A, a=0.0, b=0.6, neig=20, node_vectors=0)


def test_check_dd_keeps_the_last_usable_partition():
    # Eight subdomains leave no interior unknowns on this small grid.
    A = laplacian(4, 4)
    w = np.linalg.eigvalsh(A.toarray())
    with pytest.warns(ae.DDQualityWarning):
        r = ae.schurcheb(A, a=0., b=w[-1] + 1., neig=16, ndom=2, check_dd=True)
    assert r.info["ndom"] == 4
    np.testing.assert_allclose(r.eigenvalues, w, atol=1e-11)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 9])
def test_default_partition_of_small_matrices(n):
    G = np.random.default_rng(n).standard_normal((n, n))
    path = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(n, n)).tocsr()
    M = sp.diags(np.arange(1., n + 1)).tocsr()
    for A in (path, sp.csr_matrix(G + G.T)):
        for mass in (None, M):
            w = sla.eigh(A.toarray(), None if mass is None else M.toarray(), eigvals_only=True)
            r = ae.schurcheb(A, mass, w[0] - 1., w[-1] + 1.)
            np.testing.assert_allclose(r.eigenvalues, w, atol=1e-10)
            assert r.info["converged"]
            assert len(ae.schurcheb(A, mass, w[0] - 2., w[0] - 1.).eigenvalues) == 0


def test_a_strict_partition_reports_missing_interior_unknowns():
    with pytest.raises(ValueError, match="interior"):
        decompose(sp.csr_matrix(np.ones((6, 6))), None, 3, strict=True)
