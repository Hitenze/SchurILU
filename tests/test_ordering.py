"""Tests for the fill-reducing orderings (RCM, AMD, nested dissection)."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import schurilu
from schurilu import backend
from schurilu.reordering import amd, nested_dissection, permute, rcm, reorder

compiled = pytest.mark.skipif(not backend.compiled_available(), reason="compiled extension not built")


def lap2d(m):
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    I = sp.eye(m)
    return (sp.kron(I, T) + sp.kron(T, I)).tocsr()


def lap3d(m):
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    I = sp.eye(m)
    return (sp.kron(sp.kron(I, I), T) + sp.kron(sp.kron(I, T), I) + sp.kron(sp.kron(T, I), I)).tocsr()


def random_nonsym(n, density, seed):
    A = sp.random(n, n, density=density, random_state=seed, format="csr")
    return (A + sp.eye(n) * 3).tocsr()


def cholesky_fill(A, perm):
    """nnz(L) + nnz(U) of an LU of the SPD matrix |A| + |A|^T + n I without pivoting."""
    n = A.shape[0]
    S = abs(A) + abs(A).T + n * sp.eye(n)
    B = S.tocsr()[perm][:, perm].tocsc()
    lu = splu(B, permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    return lu.L.nnz + lu.U.nnz


def is_perm(p, n):
    return p.dtype == np.int64 and p.shape == (n,) and np.array_equal(np.sort(p), np.arange(n))


MATRICES = {
    "lap2d": lambda: lap2d(20),
    "lap3d": lambda: lap3d(8),
    "random": lambda: random_nonsym(300, 0.01, 3),
    "dense_row": lambda: (lap2d(20) + sp.csr_matrix((np.ones(400), (np.zeros(400, int), np.arange(400))), shape=(400, 400))).tocsr(),
    "disconnected": lambda: sp.block_diag([lap2d(10), lap2d(7), sp.eye(5), lap3d(4)]).tocsr(),
    "diagonal": lambda: sp.eye(50, format="csr"),
    "tiny": lambda: sp.csr_matrix(np.array([[1.0, 2.0], [0.0, 3.0]])),
    "one": lambda: sp.csr_matrix(np.array([[4.0]])),
    "empty": lambda: sp.csr_matrix((0, 0)),
}



@pytest.mark.parametrize("name", list(MATRICES))
@pytest.mark.parametrize("method", ["rcm", pytest.param("amd", marks=compiled), pytest.param("nd", marks=compiled)])
def test_returns_permutation(name, method):
    A = MATRICES[name]()
    p = reorder(A, method)
    assert is_perm(p, A.shape[0])


@compiled
@pytest.mark.parametrize("method", ["amd", "nd"])
def test_index_dtypes_and_unsorted_input(method):
    A = random_nonsym(200, 0.02, 5)
    p32 = reorder(A, method)
    A64 = A.copy()
    A64.indptr = A64.indptr.astype(np.int64)
    A64.indices = A64.indices.astype(np.int64)
    assert np.array_equal(reorder(A64, method), p32)
    # Unsorted columns and duplicate entries give the same pattern.
    coo = A.tocoo()
    order = np.random.default_rng(0).permutation(coo.nnz)
    dup = sp.coo_matrix(
        (np.r_[coo.data[order], coo.data[:10]], (np.r_[coo.row[order], coo.row[:10]], np.r_[coo.col[order], coo.col[:10]])),
        shape=A.shape,
    )
    B = sp.csr_matrix((dup.data, (dup.row, dup.col)), shape=A.shape)
    B.has_sorted_indices = False
    assert is_perm(reorder(B, method), A.shape[0])


@compiled
def test_dense_input_and_values_ignored():
    A = lap2d(8)
    assert np.array_equal(amd(A.toarray()), amd(A))
    B = A.copy()
    B.data = np.random.default_rng(1).standard_normal(B.nnz)
    assert np.array_equal(amd(B), amd(A))
    assert np.array_equal(nested_dissection(B), nested_dissection(A))


@compiled
@pytest.mark.parametrize(
    "A,ratio_amd,ratio_nd",
    [(lap2d(40), 0.35, 0.40), (lap3d(14), 0.40, 0.35)],
    ids=["lap2d", "lap3d"],
)
def test_orderings_reduce_fill(A, ratio_amd, ratio_nd):
    n = A.shape[0]
    natural = cholesky_fill(A, np.arange(n))
    assert cholesky_fill(A, amd(A)) < ratio_amd * natural
    assert cholesky_fill(A, nested_dissection(A)) < ratio_nd * natural
    assert cholesky_fill(A, rcm(A)) < natural


@compiled
def test_amd_close_to_superlu_mmd():
    A = lap2d(40)
    n = A.shape[0]
    S = (abs(A) + abs(A).T + n * sp.eye(n)).tocsc()
    lu = splu(S, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    assert cholesky_fill(A, amd(A)) < 1.15 * (lu.L.nnz + lu.U.nnz)


@compiled
def test_nd_leaf_size_and_errors():
    A = lap2d(30)
    for leaf in (8, 50, 10_000):
        assert is_perm(nested_dissection(A, leaf_size=leaf), A.shape[0])
    with pytest.raises(ValueError):
        nested_dissection(A, leaf_size=0)


def test_bad_inputs():
    with pytest.raises(ValueError):
        rcm(sp.csr_matrix((3, 4)))
    with pytest.raises(ValueError):
        reorder(lap2d(3), "metis")
    with pytest.raises(ValueError):
        permute(lap2d(3), [0, 1])


def test_permute_and_ilu_on_reordered_matrix():
    A = lap2d(16)
    p = rcm(A)
    B = permute(A, p)
    assert np.allclose(B.toarray(), A.toarray()[np.ix_(p, p)])
    b = A @ np.ones(A.shape[0])
    M = schurilu.ilut(B, droptol=1e-3, lfil=20)
    x, info = schurilu.fgmres(B, b[p], M=M, tol=1e-10, maxiter=200)
    assert info == 0
    y = np.empty_like(x)
    y[p] = x
    assert np.allclose(y, 1.0, atol=1e-7)


def test_missing_extension_message(monkeypatch):
    monkeypatch.setattr(backend, "_core", None)
    with pytest.raises(ImportError, match="compiled extension"):
        amd(lap2d(3))
    assert is_perm(rcm(lap2d(3)), 9)
