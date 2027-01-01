import warnings

import numpy as np
import pytest
from scipy import sparse

from schurilu import backend, ddpq, fgmres, ilu0, iluc, iluk, ilut

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])

KERNELS = {
    "ilu0": lambda A, nB=None: ilu0(A, nB=nB),
    "iluk": lambda A, nB=None: iluk(A, lfil=2, nB=nB),
    "ilut": lambda A, nB=None: ilut(A, droptol=1e-2, lfil=10, nB=nB),
    "iluc": lambda A, nB=None: iluc(A, droptol=1e-2, drop="matlab", lfil=None),
    "iluc_itsol": lambda A, nB=None: iluc(A, droptol=1e-2, drop="itsol"),
}

M3 = np.array([[4.0, 1, 0], [1, 0, 2], [0, 2, 5]])


def _unsorted_duplicates():
    data = np.array([1.0, 4, 1, 0.5, 0.5, 2, 5, 2])
    indices = np.array([1, 0, 0, 2, 2, 2, 2, 1])
    return sparse.csr_matrix((data, indices, np.array([0, 2, 5, 8])), shape=(3, 3))


CASES = {
    "n0": sparse.csr_matrix((0, 0)),
    "n1": sparse.csr_matrix([[3.0]]),
    "n1_zero": sparse.csr_matrix((1, 1)),
    "n2": sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]]),
    "missing_diagonal": sparse.csr_matrix(np.array([[0.0, 1, 0], [1, 0, 1], [0, 1, 2]])),
    "empty_row_and_column": sparse.csr_matrix(np.array([[2.0, 0, 1], [0, 0, 0], [1, 0, 3]])),
    "all_zero": sparse.csr_matrix((4, 4)),
    "disconnected": sparse.block_diag([sparse.csr_matrix(M3)] * 3).tocsr(),
    "int": sparse.csr_matrix(np.array([[4, 1], [1, 3]])),
    "bool": sparse.csr_matrix(np.eye(2, dtype=bool)),
    "float32": sparse.csr_matrix(M3.astype(np.float32)),
    "complex64": sparse.csr_matrix(M3.astype(np.complex64) * (1 + 1j)),
    "coo": sparse.coo_matrix(M3),
    "csc": sparse.csc_matrix(M3),
    "dense": M3,
    "list": M3.tolist(),
    "unsorted_duplicates": _unsorted_duplicates(),
    "explicit_zeros": sparse.csr_matrix(
        (np.array([4.0, 0, 0, 3, 0, 5]), np.array([0, 1, 0, 1, 2, 2]), np.array([0, 2, 4, 6])),
        shape=(3, 3)),
    "int64_indices": (lambda B: sparse.csr_matrix(
        (B.data, B.indices.astype(np.int64), B.indptr.astype(np.int64)), shape=B.shape))(
        sparse.csr_matrix(M3)),
}


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("kernel", list(KERNELS))
@pytest.mark.parametrize("case", list(CASES))
def test_edge_cases(backend_name, kernel, case):
    A = CASES[case]
    n = np.shape(A)[0]
    with backend.use_backend(backend_name), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = KERNELS[kernel](A)
        assert r.n == n and r.D.shape == (n,)
        x = r.solve(np.ones(n, dtype=r.D.dtype))
    assert x.shape == (n,)
    if case not in ("n1_zero", "all_zero", "n2", "missing_diagonal", "empty_row_and_column"):
        assert np.isfinite(x).all()


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("kernel", ["ilu0", "iluk", "ilut"])
@pytest.mark.parametrize("nB", [0, 1, 2, 3])
def test_partial_factorization_sizes(backend_name, kernel, nB):
    with backend.use_backend(backend_name):
        r = KERNELS[kernel](sparse.csr_matrix(M3) + 3 * sparse.eye(3), nB=nB)
    assert r.nB == nB
    assert (r.S is None) == (nB == 3)


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("kernel", list(KERNELS))
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_input_raises(backend_name, kernel, bad):
    A = sparse.csr_matrix(np.array([[4.0, bad], [1, 3]]))
    with backend.use_backend(backend_name), pytest.raises(ValueError, match="array must not contain infs or NaNs"):
        KERNELS[kernel](A)


def test_ddpq_nonfinite_raises():
    with pytest.raises(ValueError, match="array must not contain infs or NaNs"):
        ddpq(sparse.csr_matrix(np.array([[np.nan, 1.0], [1, 3]])))


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("kernel", list(KERNELS))
def test_nonsquare_raises(backend_name, kernel):
    with backend.use_backend(backend_name), pytest.raises(ValueError, match="square"):
        KERNELS[kernel](sparse.csr_matrix(np.ones((2, 3))))


def test_nonfinite_factors_warn():
    from schurilu.preconditioners._base import ILUResult
    I = sparse.eye(2, format="csr")
    with pytest.warns(RuntimeWarning, match="NaN or Inf"):
        ILUResult(I, np.array([1.0, np.inf]), I, n=2, nB=2)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_krylov_reports_nonfinite_preconditioner(bad):
    A = sparse.eye(4, format="csr")
    with pytest.raises(ValueError, match="preconditioner returned NaN or Inf"):
        fgmres(A, np.ones(4), M=lambda v: np.full_like(v, bad), maxiter=5)


def _random_matrix(rng):
    n = int(rng.integers(0, 25))
    density = rng.choice([0.05, 0.2, 0.5])
    A = sparse.random(n, n, density=density, random_state=rng, format="lil")
    if rng.random() < 0.5:
        A.data[:] = [list(rng.standard_normal(len(row))) for row in A.rows]
    if rng.random() < 0.7 and n:
        d = rng.uniform(0.5, 3, n) * rng.choice([-1, 1], n)
        d[rng.random(n) < 0.2] = 0
        A.setdiag(d)
    A = A.tocsr()
    A.eliminate_zeros()
    if rng.random() < 0.3:
        A = A.astype(np.complex128)
        A.data = A.data * np.exp(1j * rng.uniform(0, np.pi, A.nnz))
    elif rng.random() < 0.2:
        A = A.astype(np.float32)
    return A


@pytest.mark.skipif("cpp" not in BACKENDS, reason="compiled backend not built")
@pytest.mark.parametrize("seed", range(150))
def test_fuzz_backends_agree(seed):
    rng = np.random.default_rng(seed)
    A = _random_matrix(rng)
    n = A.shape[0]
    calls = [
        (ilu0, dict(nB=int(rng.integers(0, n + 1)))),
        (iluk, dict(lfil=int(rng.integers(0, 4)), nB=int(rng.integers(0, n + 1)))),
        (ilut, dict(droptol=float(rng.choice([0, 1e-3, 1e-1])), lfil=int(rng.integers(0, n + 2)),
                    nB=int(rng.integers(0, n + 1)))),
        (iluc, dict(droptol=float(rng.choice([0, 1e-3, 1e-1])),
                    lfil=None if rng.random() < 0.5 else int(rng.integers(0, n + 2)),
                    drop=str(rng.choice(["matlab", "itsol"])))),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for f, kw in calls:
            out = []
            for b in ("cpp", "python"):
                with backend.use_backend(b):
                    out.append(f(A, **kw))
            r1, r2 = out
            for a, b in ((r1.L, r2.L), (r1.U, r2.U)):
                assert np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
                np.testing.assert_allclose(a.data, b.data, rtol=0,
                                           atol=0, equal_nan=True)
            np.testing.assert_allclose(r1.D, r2.D, rtol=0,
                                       atol=0, equal_nan=True)
            if r1.S is not None:
                assert r1.S.shape == r2.S.shape
                assert np.array_equal(r1.S.indptr, r2.S.indptr)
                assert np.array_equal(r1.S.indices, r2.S.indices)
                np.testing.assert_allclose(r1.S.data, r2.S.data, rtol=0,
                                           atol=0, equal_nan=True)


@pytest.mark.skipif("cpp" not in BACKENDS, reason="compiled backend not built")
@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("modified", [False, True])
def test_ilu0_dense_rows_backends_agree(seed, modified):
    rng = np.random.default_rng(seed)
    n = 300
    A = sparse.random(n, n, density=0.01, random_state=rng, format="lil")
    for r in rng.choice(n, 3, replace=False):
        A[r, :] = rng.standard_normal(n)
        A[:, r] = rng.standard_normal((n, 1))
    A.setdiag(rng.uniform(2, 5, n))
    A = A.tocsr()
    nB = int(rng.integers(n // 2, n + 1))
    out = []
    for b in ("cpp", "python"):
        with backend.use_backend(b):
            out.append(ilu0(A, nB=nB, modified=modified))
    r1, r2 = out
    for a, b in ((r1.L, r2.L), (r1.U, r2.U)):
        assert a.shape == b.shape and np.array_equal(a.indptr, b.indptr)
        assert np.array_equal(a.indices, b.indices) and np.array_equal(a.data, b.data)
    assert np.array_equal(r1.D, r2.D)
    if r1.S is not None:
        assert r1.S.shape == r2.S.shape and np.array_equal(r1.S.indptr, r2.S.indptr)
        assert np.array_equal(r1.S.indices, r2.S.indices) and np.array_equal(r1.S.data, r2.S.data)


def test_fsai0_non_spd_message():
    from scipy.linalg import LinAlgError
    from schurilu import fsai0
    A = sparse.csr_matrix(np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 1.0], [1.0, 1.0, 3.0]]))
    with pytest.raises(LinAlgError, match="symmetric positive definite"):
        fsai0(A)
