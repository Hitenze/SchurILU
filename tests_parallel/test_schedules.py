from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
from schurilu import parallel
from schurilu._operators import csr
from schurilu.utils import fd3d


def same_arrays(a, b):
    if isinstance(a, tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same_arrays(x, y)
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


def nonsymmetric(n, dtype):
    rng = np.random.default_rng(713)
    row = np.repeat(np.arange(n), 5)
    col = np.minimum(n - 1, row // 11 * 11 + rng.integers(0, 11, len(row)))
    data: np.ndarray = rng.normal(size=len(row))
    if np.issubdtype(dtype, np.complexfloating):
        data = data + 1j * rng.normal(size=len(row))
    A = sparse.csr_matrix((data.astype(dtype), (row, col)), shape=(n, n))
    A.setdiag(1 + np.asarray(abs(A).sum(axis=1)).ravel())
    A.sort_indices()
    return A


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("name,options", [
    ("ilu0", {}),
    ("iluk", {"lfil": [1, 2, 0]}),
    ("ilut", {"lfil": [5, 3, 4], "droptol": [.01, .02, .03], "drop_fill": False}),
])
def test_independent_subtrees(dtype, name, options):
    A = nonsymmetric(5347, dtype)
    kwargs = {"nB": 4719, "modified": True, **options}
    M = getattr(parallel, name)(A, **kwargs)
    ref = getattr(si, name)(A, **kwargs, backend="cpp")
    same_arrays(M.factor._native(dtype), ref._native(dtype))
    same_arrays(csr(M.factor.S, dtype), csr(ref.S, dtype))
    b = np.linspace(-1, 1, A.shape[0]).astype(dtype)
    np.testing.assert_array_equal(M(b), ref(b))
    np.testing.assert_array_equal(M(b)[4719:], b[4719:])


@pytest.mark.parametrize("method", ["iluk", "ilut"])
def test_nd_separator(method):
    A = fd3d(18, 17, 16)
    M = getattr(parallel, method)(A, ordering="nd", leaf_size=24)
    ref = getattr(si, method)(A[M.p][:, M.p])
    same_arrays(M.factor._native(M.dtype), ref._native(M.dtype))
    b = np.random.default_rng(37).standard_normal(A.shape[0])
    np.testing.assert_array_equal(M(b)[M.p], ref(b[M.p]))


@pytest.mark.parametrize("variant", ["itsol", "armsc"])
def test_arms_complex_hierarchy(variant):
    A = nonsymmetric(5120, np.complex64)
    options = {"tol_dd": .7, "last_pivot": True} if variant == "itsol" else {
        "tol_ind": .8, "last": "ilut",
    }
    kwargs = {"nlev": 2, "variant": variant, "lfil": 10, **options}
    M = parallel.arms(A, **kwargs)
    ref = si.arms(A, backend="cpp", **kwargs)
    assert ref.nlev > 0
    same_arrays(M.factor._native(M.dtype), ref._native(M.dtype))
    b = np.linspace(-1, 1, A.shape[0], dtype=np.float32)
    B = np.column_stack([b, 2j * b, b - 1j])
    np.testing.assert_array_equal(M(B), ref(B))
    np.testing.assert_array_equal(M(b), ref(b))


@pytest.mark.parametrize("variant", ["itsol", "armsc"])
def test_arms_zero_levels(variant):
    A = sparse.eye(9, format="csr")
    M = parallel.arms(A, nlev=0, variant=variant)
    assert M.factor.nlev == 0
    b = np.arange(9)
    np.testing.assert_array_equal(M(b), b)


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_gemslr_subspace_correction(rank):
    A = sparse.csr_matrix([[2., .3, .1], [.4, 2., .1], [.1, 0., 2.]])
    params = {"p": [0, 1, 2], "lev_ptr": [0, 1, 3], "rank_k": rank, "theta": .5}
    M = parallel.GeMSLR(A, **params)
    ref = si.GeMSLR(A, **params)
    b = np.array([1., -2., .5])
    np.testing.assert_array_equal(M(b), ref(b))
    if rank == 2:
        np.testing.assert_allclose(A @ M(b), b, rtol=1e-15, atol=1e-15)


def test_worker_error_does_not_poison_the_next_call():
    A = sparse.eye(1024, format="csr")
    A.data[808] = -1.
    with pytest.raises(ValueError, match="row 808"):
        parallel._runtime.fsai0(*csr(A, A.dtype), A.shape[0])
    A.data[808] = 1.
    np.testing.assert_array_equal(parallel.fsai0(A)(A.data), A.data)


def test_pivot_reporting_uses_matrix_order():
    diagonal = np.ones(1200)
    diagonal[[1023, 15, 800]] = 0
    A = sparse.diags(diagonal, format="csr")
    with pytest.warns(RuntimeWarning, match="replaced 3 .*first in row 15"):
        M = parallel.ilu0(A)
    assert M.factor.n_pivot_replaced == 3
    assert M.factor.first_pivot_replaced == 15


def test_tensor_and_numpy_thread_count_changes():
    A = fd3d(96, 96)
    b = torch.arange(A.shape[0], dtype=torch.float64)
    M = parallel.ilu0(A, ordering="multicolor")
    ref = si.ilu0(A[M.p][:, M.p]).solve(b.numpy()[M.p])
    before = torch.get_num_threads()
    try:
        for count in (1, 2, 4):
            torch.set_num_threads(count)
            assert parallel._runtime.team_size() == count
            np.testing.assert_array_equal(M(b).numpy()[M.p], ref)
            assert torch.get_num_threads() == count
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize("solver", ["pcg", "fgmres", "fgmrez"])
def test_original_system_residual(solver):
    A = fd3d(18, 17)
    b = np.random.default_rng(19).normal(size=A.shape[0])
    if solver == "fgmrez":
        b = b + 1j * b[::-1]
    M = parallel.fsai0(A) if solver == "pcg" else parallel.iluk(A, ordering="nd")
    x, info = getattr(si, solver)(A, b, M=M, tol=1e-10, maxiter=160)
    assert info == 0
    assert np.linalg.norm(b - A @ x) <= 1e-10 * np.linalg.norm(b)


@pytest.mark.usefixtures("two_threads")
def test_block_wavefront():
    width, pieces = 37, 1027
    n = width * pieces
    cross = width * (pieces // 2)
    near = np.full(n - 1, -.25)
    near[width - 1::width] = 0
    A = sparse.diags([-.3, near, 3., near, -.1],
                     [-cross, -1, 0, 1, cross], shape=(n, n), format="csr")
    b = np.random.default_rng(123).normal(size=n)
    M = parallel.ilu0(A, modified=True)
    ref = si.ilu0(A, modified=True)
    assert M.setup_widths[0].sum() == n
    same_arrays(M.factor._native(M.dtype), ref._native(M.dtype))
    np.testing.assert_array_equal(M(b), ref(b))


def test_ilutp_column_pivot():
    A = np.array([[.01, 3., 0.], [2., 1., .5], [0., 1., 2.]])
    f = si.ilutp(A, droptol=0)
    assert f.npivots > 0
    b = np.array([1j, 1., 2.])
    M = parallel.prepare(f)
    np.testing.assert_array_equal(M(b), f(b))
    np.testing.assert_allclose(A @ M(b), b, atol=1e-15, rtol=1e-15)


@pytest.mark.parametrize("shape", [(32, 48, 24), (512, 128)])
def test_concurrent_wavefronts(shape):
    A = fd3d(*shape)
    n = A.shape[0]
    rng = np.random.default_rng(77)
    row = rng.integers(n // 2, n - 1, size=215)
    col = rng.integers(1, n // 3, size=row.size)
    A = A + sparse.csr_matrix((rng.normal(size=row.size) * .01, (row, col)), shape=A.shape)
    A.data = A.data + .01j * rng.normal(size=A.nnz)
    ref = si.ilu0(A, modified=True, backend="cpp")
    M = parallel.ilu0(A, modified=True)
    same_arrays(M.factor._native(M.dtype), ref._native(M.dtype))
    B = rng.normal(size=(6, n)) + 1j * rng.normal(size=(6, n))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for x, b in zip(pool.map(M.solve, B), B):
            np.testing.assert_array_equal(x, ref(b))


@pytest.mark.parametrize("coupling", [.5, .5j])
def test_ilut_fill_across_pivot_groups(coupling):
    pivots = np.array([0, 2, 31, 32, 63, 64, 65, 127, 128, 4095, 4096, 4158])
    n = 4160
    seeds = [0, 63, 4095]
    A = sparse.eye(n, format="lil", dtype=np.result_type(coupling))
    A[pivots[:-1], pivots[1:]] = -coupling
    A[n - 1, seeds] = 1.
    A = A.tocsr()
    expected = []
    value = 0.
    for j in pivots:
        value = float(j in seeds) + value * coupling
        expected.append(value)
    for M in (si.ilut(A, droptol=0), parallel.ilut(A, droptol=0).factor):
        row = M.L.getrow(n - 1)
        np.testing.assert_array_equal(row.indices, pivots)
        np.testing.assert_array_equal(row.data, expected)
