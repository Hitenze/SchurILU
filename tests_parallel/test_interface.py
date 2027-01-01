import importlib.metadata
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from scipy import sparse
from scipy.sparse.linalg import gmres

import schurilu as si
from schurilu import parallel
from schurilu.utils import fd3d


def test_installation():
    meta = importlib.metadata.metadata("schurilu")
    assert "parallel" in (meta.get_all("Provides-Extra") or ())
    assert si.get_backend() == "cpp"
    assert parallel._runtime.team_size() == torch.get_num_threads()


@pytest.mark.parametrize("name", ["ilu0", "iluk", "ilut", "fsai0"])
def test_integer_duplicates_and_complex_rhs(name):
    A = sparse.csr_matrix((np.array([100, 100], np.int8), [0, 0], [0, 2]), shape=(1, 1))
    M = getattr(parallel, name)(A)
    np.testing.assert_allclose(M([1]), [.005], rtol=3e-16)
    np.testing.assert_allclose(M([1j]), [.005j], rtol=3e-16)
    np.testing.assert_array_equal(A.data, [100, 100])
    assert not A.has_canonical_format


@pytest.mark.parametrize("name", ["ilu0", "iluk", "ilut"])
@pytest.mark.parametrize("ordering", ["wavefront", "multicolor", "nd"])
def test_partial_extremes(name, ordering):
    for n in (0, 1, 50):
        A = sparse.eye(n, format="csr")
        for k in (0, n):
            M = getattr(parallel, name)(A, nB=k, ordering=ordering)
            assert M.factor.nB == k
            assert si.factor_nnz(M) == si.factor_nnz(M.factor)
            b = np.ones(n)
            np.testing.assert_array_equal(M(b), b)
            assert M(np.ones((n, 3))).shape == (n, 3)


@pytest.mark.parametrize("name", ["iluc", "ilutp", "ilu0", "fsai0"])
def test_prepare_snapshot(name):
    A = fd3d(10, 10)
    f = getattr(si, name)(A)
    M = parallel.prepare(f, readonly=False)
    rhs = np.arange(f.n, dtype=float)
    expected = f(rhs)
    f.L.data[:] = 0
    np.testing.assert_array_equal(M(rhs), expected)
    np.testing.assert_array_equal(M(1j * rhs), 1j * expected)


@pytest.mark.parametrize("name", ["iluc", "ilutp", "ilu0", "fsai0"])
def test_prepare_readonly(name):
    A = fd3d(10, 10)
    f = getattr(si, name)(A)
    M = parallel.prepare(f)
    rhs = np.arange(f.n, dtype=float)
    expected = f(rhs)
    with pytest.raises(ValueError, match="read-only"):
        f.L.data[:] = 0
    np.testing.assert_array_equal(f(rhs), expected)
    np.testing.assert_array_equal(M(rhs), expected)
    np.testing.assert_array_equal(M(1j * rhs), 1j * expected)


def test_permuted_partial_and_schur():
    A = fd3d(24, 21)
    M = parallel.ilut(A, nB=256, lfil=6, ordering="multicolor")
    inner = parallel.iluk(M.factor.S, ordering="nd", leaf_size=9)
    full = M.with_schur_solver(inner)
    b = np.linspace(-2, 1, A.shape[0])
    ref = M.factor.with_schur_solver(inner, p=M.p)
    np.testing.assert_array_equal(full(b), ref.solve(b))
    assert si.factor_nnz(full) == si.factor_nnz(ref)
    x, info = si.fgmres(A, b, M=full, tol=1e-11, maxiter=100)
    assert info == 0
    assert np.linalg.norm(A @ x - b) <= 1e-11 * np.linalg.norm(b)


def test_setup_context_restored_after_error():
    with si.use_backend("python"):
        with pytest.raises(ValueError):
            parallel.ilut([[1.]], droptol=-1.)
        assert si.get_backend() == "python"
        assert si.backend._executor.get() is None
        assert si.ilu0([[2.]]).backend == "python"
        assert parallel.ilu0([[2.]]).factor.backend == "cpp"
    assert si.get_backend() == "cpp"


@pytest.mark.parametrize("flag", [1, None, "true"])
def test_bad_drop_flag(flag):
    with pytest.raises(TypeError, match="boolean"):
        parallel.ilut(fd3d(12), drop_row=flag)


def test_bad_inputs():
    A = fd3d(12)
    with pytest.raises(ValueError, match="ordering"):
        parallel.ilu0(A, ordering="auto")
    with pytest.raises(ValueError, match="leaf_size"):
        parallel.iluk(A, ordering="nd", leaf_size=0)
    with pytest.raises(ValueError, match="square"):
        parallel.ilu0(np.ones((3, 2)))
    with pytest.raises(TypeError, match="native"):
        parallel.prepare(object())
    with pytest.raises(ValueError, match="nB"):
        parallel.ilut(A, nB=13)
    with pytest.raises(ValueError, match="NaN"):
        parallel.ilu0([[np.nan]])
    with pytest.raises(np.linalg.LinAlgError):
        parallel.fsai0([[1., 2.], [2., 1.]])
    M = parallel.ilu0(A)
    for shape in [(13,), (11, 2), (12, 2, 1), ()]:
        with pytest.raises(ValueError, match="shape"):
            M(np.ones(shape))
    with pytest.raises(TypeError, match="numeric"):
        M(["a"] * 12)
    with pytest.raises(ValueError, match="NaN"):
        M(np.full(12, np.inf))
    with pytest.raises(ValueError, match="autograd"):
        M(torch.ones(12, requires_grad=True))
    with pytest.raises(ValueError, match="autograd"):
        parallel.ilu0(torch.eye(2, requires_grad=True))
    with pytest.raises(ValueError, match="CPU"):
        M(torch.empty(12, device="meta"))


@pytest.mark.usefixtures("two_threads")
def test_multicolor_uses_structure_in_both_directions():
    A = sparse.csr_matrix([[4., 1., 0., 0.], [-1., 4., 0., 1.],
                           [2., 0., 4., 0.], [0., 0., 0., 4.]])
    M = parallel.ilu0(A, ordering="multicolor")
    pattern = A[M.p][:, M.p]
    rows, cols = pattern.nonzero()
    assert M.setup_widths[0].tolist() == [2, 2]
    assert np.all((rows == cols) | ((rows < 2) != (cols < 2)))


@pytest.mark.usefixtures("two_threads")
def test_wide_wavefront():
    A = fd3d(192, 192)
    M = parallel.ilu0(A, ordering="multicolor")
    assert M.setup_widths[0].tolist() == [18432, 18432]
    ref = si.ilu0(A[M.p][:, M.p])
    b = np.random.default_rng(33).normal(size=A.shape[0])
    np.testing.assert_array_equal(M(b)[M.p], ref(b[M.p]))
    B = np.stack((b, b**2, b**3), axis=1)
    np.testing.assert_array_equal(M(B), np.column_stack([M(v) for v in B.T]))


def test_concurrent_use():
    A = fd3d(25, 24)
    M = parallel.GeMSLR(A, nlev=3, rank_k=4, theta=.2)
    b = np.random.default_rng(0).normal(size=(32, A.shape[0]))
    expected = np.stack([M.factor.solve(row) for row in b])
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = np.stack(list(pool.map(M.solve, b)))
    np.testing.assert_array_equal(actual, expected)


def test_scipy_operator():
    A = fd3d(24, 24)
    M = parallel.ilut(A, ordering="nd", leaf_size=16)
    P = M.to_linear_operator()
    b = np.ones(A.shape[0])
    B = np.column_stack([b, -b])
    np.testing.assert_array_equal(P @ B, M(B))
    x, info = gmres(A, b, M=P, rtol=1e-10, atol=0.)
    assert info == 0
    assert np.linalg.norm(A @ x - b) <= 1e-10 * np.linalg.norm(b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_torch_csr(dtype):
    A = fd3d(18)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        matrix = torch.sparse_csr_tensor(torch.from_numpy(A.indptr), torch.from_numpy(A.indices),
                                         torch.from_numpy(A.data).to(dtype), size=A.shape,
                                         check_invariants=True)
    M = parallel.ilut(matrix, dtype=dtype)
    b = torch.arange(18, dtype=torch.float32).to(dtype)
    x = M.solve(b)
    assert isinstance(x, torch.Tensor) and x.dtype == dtype
    expected = si.ilut(A.astype(b.numpy().dtype)).solve(b.numpy())
    np.testing.assert_array_equal(x.numpy(), expected)


def test_torch_conjugate_views():
    A = torch.tensor([[3.+1j, 1j], [1., 2.]], dtype=torch.complex128).conj()
    b = torch.tensor([1j, 2.], dtype=A.dtype).conj()
    x = parallel.ilu0(A)(b)
    torch.testing.assert_close(A @ x, b, atol=1e-15, rtol=1e-15)
