"""cuDSS, dense LU and GeMSLR on a real GPU."""
import gc
import warnings
from typing import Any

import numpy as np
import pytest
import torch
from pivot_cases import (NAMES, SCALED, backward_error, componentwise_error, far_apart,
                         pivot_case, scaled_case)
from scipy import sparse

import schurilu as si
from schurilu.gpu import GpuMatrix, _cudss, _dense, _direct, cudss, dense_lu
from schurilu.utils import fd3d

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


@pytest.fixture(scope="module", autouse=True)
def need_cudss():
    if torch.cuda.is_available():
        pytest.importorskip("nvmath")


def matrix(n, dtype=np.float64):
    rng = np.random.default_rng(n)
    A = sparse.random(n, n, density=6 / n, random_state=rng, format="csr")
    if np.dtype(dtype).kind == "c":
        A = A + 1j * sparse.random(n, n, density=3 / n, random_state=rng)
    return sparse.csr_matrix(A + sparse.diags(rng.uniform(3, 5, n)), dtype=dtype)


def rhs(n, k, dtype):
    b = np.random.default_rng(1).standard_normal((n, 2 * k))
    b = b[:, :k] + 1j * b[:, k:] if np.dtype(dtype).kind == "c" else b[:, :k]
    return torch.from_numpy(b.astype(dtype)).cuda()


def residual(A, x, b):
    b = b.cpu().numpy()
    return np.linalg.norm(A @ x.cpu().numpy() - b) / np.linalg.norm(b)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("solver", [cudss, dense_lu])
def test_exact_solve(solver, dtype):
    A = matrix(500, dtype)
    M = solver(A, device="cuda")
    for k in (3, 1, 8, 3):
        b = rhs(500, k, dtype)
        x = M.solve(b)
        assert x.device == b.device and x.dtype == b.dtype
        assert residual(A, x, b) < 1e3 * np.finfo(dtype).eps
        assert residual(A, M.solve(b[:, 0]), b[:, 0]) < 1e3 * np.finfo(dtype).eps
    b = rhs(500, 2, np.complex64)
    assert residual(A, M.solve(b), b) < 1e-3
    with pytest.raises(TypeError, match="must be a tensor on cuda"):
        M.solve(np.ones(500))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nB", [1, 300, 499])
def test_schur_complement(dtype, nB):
    """The order of the rows of S and of the reduced right-hand side is that of A."""
    n = 500
    A = matrix(n, dtype)
    D = A.toarray().astype(np.result_type(dtype, np.float64))
    B, F, E, C = D[:nB, :nB], D[:nB, nB:], D[nB:, :nB], D[nB:, nB:]
    M = cudss(A, nB=nB)
    assert M.n_pivot_replaced == 0
    tol = 1e4 * np.finfo(dtype).eps
    S = C - E @ np.linalg.solve(B, F)
    assert M.S is not None
    np.testing.assert_allclose(M.S.to_dense().cpu().numpy(), S, atol=tol)
    b = rhs(n, 2, dtype)
    host = b.cpu().numpy()
    w, g = M.eliminate(b)
    np.testing.assert_allclose(
        g.cpu().numpy(), host[nB:] - E @ np.linalg.solve(B, host[:nB]), atol=tol)
    y = torch.ones_like(g)
    x = M.back_substitute(w, y).cpu().numpy()
    np.testing.assert_allclose(
        x[:nB], np.linalg.solve(B, host[:nB] - F.sum(axis=1, keepdims=True)), atol=tol)
    np.testing.assert_array_equal(x[nB:], 1)
    np.testing.assert_allclose(
        M.solve(b).cpu().numpy(), np.vstack((np.linalg.solve(B, host[:nB]), host[nB:])), atol=tol)
    exact = M.with_schur_solver(dense_lu(M.S))
    assert residual(A, exact.solve(b), b) < tol


@pytest.mark.parametrize("scale", [1e-20, 1e20])
def test_scaling_in_schur_mode(scale):
    A = sparse.csr_matrix(sparse.diags(np.logspace(-12, 12, 200)) @ matrix(200) * scale)
    M = cudss(A, nB=150)
    assert M.n_pivot_replaced == 0
    b = torch.from_numpy(A @ np.ones(200)).cuda()
    x = M.with_schur_solver(dense_lu(M.S)).solve(b)
    np.testing.assert_allclose(x.cpu().numpy(), 1, atol=1e-8)


def quiet(function, *args, **options):
    """Fail on warnings about replaced pivots or inaccurate factors."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return function(*args, **options)


def cyclic(n, weak=1e-3):
    """Regular, with a zero diagonal: pivots must come from other rows."""
    rng = np.random.default_rng(3)
    A = sparse.random(n, n, 0.02, random_state=rng, format="lil") * weak
    A.setdiag(0)
    A = A.tocsr() + sparse.csr_matrix((np.ones(n), (np.arange(n), np.roll(np.arange(n), 1))))
    return sparse.csr_matrix(A)


@pytest.mark.parametrize("dtype", DTYPES)
def test_zero_diagonal(dtype):
    """cuDSS matches the rows of a whole matrix itself."""
    A = cyclic(300).astype(dtype)
    b = rhs(300, 2, dtype)
    assert residual(A, quiet(cudss, A).solve(b), b) < 1e4 * np.finfo(dtype).eps


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", NAMES)
def test_rows_of_the_leading_block_are_matched(name, dtype):
    """Schur mode has no matching, so SchurILU orders the rows of B."""
    A, nB = pivot_case(name, dtype)
    double = np.finfo(dtype).bits == 64
    b = rhs(A.shape[0], 2, dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error" if double else "ignore")
        M = cudss(A, nB=nB)
        x = M.with_schur_solver(dense_lu(M.S)).solve(b)
    assert M.S is not None
    D = A.toarray().astype(np.result_type(dtype, np.float64))
    S = D[nB:, nB:] - D[nB:, :nB] @ np.linalg.solve(D[:nB, :nB], D[:nB, nB:])
    np.testing.assert_allclose(M.S.to_dense().cpu().numpy(), S, atol=1e-9 if double else 1e-2)
    error = backward_error(A, x.cpu().numpy(), b.cpu().numpy())
    print(f"{name}: rows matched {M._order is not None}, {M.n_pivot_replaced} pivots replaced, "
          f"backward error {error:.1e}")
    assert error < (1e-11 if double else 1e-3)


@pytest.mark.parametrize("dtype, name, scale", SCALED)
def test_scales_of_the_rows_of_the_leading_block(dtype, name, scale):
    A, nB = scaled_case(name, dtype, scale)
    M = quiet(cudss, A, nB=nB)
    b = rhs(A.shape[0], 2, dtype)
    x = M.solve(b)[:nB].cpu().numpy()
    assert componentwise_error(A[:nB, :nB], x, b[:nB].cpu().numpy()) < 1e4 * np.finfo(dtype).eps


@pytest.mark.parametrize("dtype, decades", [(np.float64, 4), (np.float32, 2), (np.complex64, 2)])
def test_schur_complement_with_rows_of_different_sizes(dtype, decades):
    rng = np.random.default_rng(0)
    for _ in range(10):
        A, nB, S = far_apart(rng, decades)
        M = quiet(cudss, sparse.csr_matrix(A.astype(dtype)), nB=nB)
        np.testing.assert_allclose(M.S.to_dense().cpu().numpy(), S,
                                   atol=1e4 * np.finfo(dtype).eps * abs(S).max())


def test_matched_rows_with_worse_factors():
    """Mixed Poisson. The matched rows need fewer replaced pivots here, but lose four digits."""
    m = 12
    rng = np.random.default_rng(132)
    cells = np.arange(m * m).reshape(m, m)
    i = np.append(cells[1:], cells[:, 1:])
    j = np.append(cells[:-1], cells[:, :-1])
    k = len(i)
    faces = np.arange(k)
    D = sparse.hstack((sparse.csr_matrix((np.ones(k), (i, faces)), shape=(m * m, k))
                       - sparse.csr_matrix((np.ones(k), (j, faces)), shape=(m * m, k)),
                       sparse.eye(m * m, m)))
    H = sparse.diags(10**rng.uniform(-2, 2, k + m))
    A = sparse.csr_matrix(sparse.bmat([[H, D.T], [D, None]]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = cudss(A, nB=A.shape[0] - m)
    b = torch.ones(A.shape[0], dtype=torch.float64, device="cuda")
    x, info = si.fgmres(GpuMatrix(A, device="cuda"), b, M=M.with_schur_solver(dense_lu(M.S)),
                        tol=1e-10, maxiter=20)
    assert not np.any(info) and residual(A, x, b) < 1e-9


def test_weak_diagonal():
    rng = np.random.default_rng(5)
    A = sparse.random(400, 400, 0.02, random_state=rng, format="csr")
    A = sparse.csr_matrix(A + sparse.diags(1e-3 * rng.uniform(1, 2, 400)))
    b = rhs(400, 2, np.float64)
    M = quiet(cudss, A)
    assert residual(A, M.solve(b), b) < 1e-7


def test_streams():
    """Work on another stream is ordered with the stream of the factorization."""
    n = 40**3
    A = fd3d(40, 40, 40)
    whole, partial = cudss(A), cudss(A, nB=n - 2000)
    exact = partial.with_schur_solver(dense_lu(partial.S))
    slow = torch.rand(6000, 6000, device="cuda")
    b = rhs(n, 1, np.float64)[:, 0]
    for M in (whole, exact):
        expected = M.solve(b)
        for _ in range(5):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                late = torch.zeros_like(b)
                for _ in range(5):
                    slow @ slow  # b is written long after the call of solve
                late.copy_(b)
                x = M.solve(late)
                y = x + 0  # reads x on the other stream
                del late, x
            stream.synchronize()
            torch.testing.assert_close(y, expected, rtol=1e-12, atol=1e-12)
    with torch.cuda.stream(torch.cuda.Stream()):
        inside = cudss(A)
    torch.testing.assert_close(inside.solve(b), whole.solve(b), rtol=1e-10, atol=1e-10)


def test_schur_solvers_on_two_streams():
    """A solver that returns the same storage each time, and one whose data is not ready yet."""
    P = cudss(np.eye(1), nB=0)
    home, side = torch.cuda.current_stream(), torch.cuda.Stream()
    one, zero = torch.ones(1, device="cuda"), torch.zeros(1, device="cuda")
    buffers: dict = {}

    def reuse(g):
        out = buffers.setdefault(torch.cuda.current_stream(), torch.empty_like(g))
        out.copy_(g)
        with torch.cuda.stream(side):
            torch.cuda._sleep(50_000_000)  # type: ignore[attr-defined]
        return out

    M = P.with_schur_solver(reuse)
    side.wait_stream(home)
    with torch.cuda.stream(side):
        x = M.solve(one)
    y = M.solve(zero)
    torch.cuda.synchronize()
    assert x.item() == 1 and y.item() == 0
    late = torch.zeros(1, device="cuda")
    side.wait_stream(home)
    with torch.cuda.stream(side):
        torch.cuda._sleep(50_000_000)  # type: ignore[attr-defined]
        late.fill_(1)
        M = P.with_schur_solver(lambda g: late * g)
    x = M.solve(one)
    torch.cuda.synchronize()
    assert x.item() == 1


def test_delete_factors_after_a_solve_on_another_stream():
    """Their memory must not be used again before that stream has read them."""
    A = matrix(3000)
    b = rhs(3000, 1, np.float64)[:, 0]
    slow = torch.rand(6000, 6000, device="cuda")

    def gemslr(method):
        return si.GeMSLR(A, device="cuda", block_method=method, last_method=method, rank_k=20)

    def two_level():
        M = cudss(A, nB=1500)
        return M.with_schur_solver(Inverse(M.S))

    for build in (lambda: dense_lu(A, device="cuda"), lambda: cudss(A), lambda: gemslr(dense_lu),
                  lambda: gemslr(Inverse), two_level):
        M = build()
        sizes = {3000, 1500, *np.diff(getattr(M, "lev_ptr", [])).tolist()} - {0}
        expected = M.solve(b)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            stream.wait_stream(torch.cuda.default_stream())
            for _ in range(5):
                slow @ slow
            x = M.solve(b)
        del M
        gc.collect()
        # Write over memory that is free on the first stream.
        filled = [torch.full((m, m), float("nan"), dtype=torch.float64, device="cuda")
                  for m in sorted(sizes) for _ in range(4)]
        del filled
        stream.synchronize()
        torch.testing.assert_close(x, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_wide_right_hand_sides_stay_in_range(dtype):
    A = matrix(300, dtype)
    b = rhs(300, 3, np.complex128 if np.dtype(dtype).kind == "c" else np.float64)
    size = torch.tensor([1e200, 1e-200, 1], dtype=torch.float64, device="cuda")
    partial = cudss(A, nB=200)
    for M in (dense_lu(A, device="cuda"), cudss(A), partial.with_schur_solver(dense_lu(partial.S))):
        torch.testing.assert_close(M.solve(b * size) / size, M.solve(b), rtol=0, atol=1e-4)
    # b fits into the type of the factors, but not the growth in the substitution.
    n = 124
    growth = (np.eye(n) - np.tri(n, k=-1)).astype(dtype)
    growth[:, -1] = 1
    for M in (dense_lu(growth, device="cuda"), cudss(growth)):
        x = M.solve(torch.full((n,), 32, dtype=b.dtype, device="cuda")).cpu()
        # Above the last entry are rounding errors of numbers up to 2**128.
        assert torch.isfinite(x).all()
        np.testing.assert_allclose(x[-1], 32, rtol=1e-4)


def test_tensors_on_the_device():
    """CSR entries with a stride, a COO matrix with duplicates, and GeMSLR from a tensor."""
    A = matrix(300)
    twice = torch.from_numpy(np.repeat(A.data, 2)).cuda()
    ptr, col = (torch.from_numpy(v).cuda() for v in (A.indptr, A.indices))
    T = torch.sparse_csr_tensor(ptr, col, twice[::2], size=A.shape, check_invariants=True)
    b = rhs(300, 2, np.float64)
    for solver in (cudss, dense_lu):
        assert residual(A, solver(T).solve(b), b) < 1e-12
    index = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]])
    values = torch.tensor([1e8, 2, -1e8, 1], dtype=torch.float32)
    sums = cudss(torch.sparse_coo_tensor(index, values, (2, 2), check_invariants=True).cuda())
    np.testing.assert_allclose(sums.solve(torch.ones(2, device="cuda")).cpu(), [0.5, 1])
    M = si.GeMSLR(T, rank_k=300)
    assert M.device == b.device
    assert residual(A, M.solve(b), b) < 1e-10


@pytest.mark.parametrize("dtype", DTYPES)
def test_largest_in_strided_batches(monkeypatch, dtype):
    # Both axes are strided, with a shorter last batch in each direction.
    A = rhs(34, 39, dtype)[::2, ::3]
    monkeypatch.setattr(_dense, "_CHUNK", 52)
    for dim in (0, 1):
        torch.testing.assert_close(_dense._largest(A, dim), A.abs().amax(dim=dim))


@pytest.mark.parametrize("dtype", DTYPES)
def test_memory_for_a_dense_schur_complement(monkeypatch, dtype):
    """Checking S takes one byte per entry, and dense LU little more than the matrix and its factors."""
    m = 2000
    corner = sparse.csr_matrix(np.random.default_rng(0).uniform(1, 2, (m, m)) + 2 * m * np.eye(m))
    A = sparse.block_diag((sparse.identity(40) * 3, corner)).tocsr().astype(dtype)
    S = cudss(A, nB=40, check_stability=False).S
    assert S is not None
    np.testing.assert_allclose(S.to_dense().cpu(), corner.toarray().astype(dtype), rtol=1e-4)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    _direct.csr_tensor(S, S.device, False, copy=False)
    assert torch.cuda.max_memory_allocated() - before < 3 * m**2
    for module in (_direct, _dense):
        monkeypatch.setattr(module, "_CHUNK", 2**16)
    torch.cuda.reset_peak_memory_stats()
    M = dense_lu(S)
    limit = 2 * np.dtype(dtype).itemsize + 16
    assert torch.cuda.max_memory_allocated() - before < limit * m**2
    b = rhs(m, 1, dtype)
    assert residual(corner, M.solve(b), b) < 1e3 * np.finfo(dtype).eps
    D = _dense._to_dense(S)

    def peak(factor):
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        factor(D)
        return (torch.cuda.max_memory_allocated() - before) / (np.dtype(dtype).itemsize * m**2)

    expected, found = peak(torch.linalg.lu_factor_ex), peak(dense_lu)
    print(f"dense tensor: torch {expected:.2f}, dense_lu {found:.2f} times the matrix")
    assert found < expected + 0.25
    assert residual(corner, dense_lu(D).solve(b), b) < 1e3 * np.finfo(dtype).eps


class Inverse:
    """A solver as users write it, which works in place."""

    def __init__(self, block):
        self.device = block.device
        self.inverse = torch.linalg.inv(getattr(block, "tensor", block).to_dense())

    def solve(self, b):
        return b.copy_(self.inverse @ b)


def test_users_solver_on_the_device():
    A = fd3d(8, 8)
    M = si.GeMSLR(A, rank_k=64, device="cuda", block_method=Inverse, last_method=Inverse)
    b = rhs(64, 2, np.float64)
    assert residual(A, M.solve(b), b) < 1e-10


def test_empty_blocks():
    A = fd3d(6, 6)
    for lev_ptr in ([0, 36, 36], [0, 0, 36], [0, 20, 20, 36], [0, 0, 0]):
        n = lev_ptr[-1]
        A_n = A[:n, :n]
        M = si.GeMSLR(A_n, np.arange(n), lev_ptr, rank_k=40, device="cuda")
        x = M.solve(torch.ones(n, 2, dtype=torch.float64, device="cuda"))
        np.testing.assert_allclose(A_n @ x.cpu().numpy(), 1, atol=1e-10)
    diagonal = sparse.block_diag((fd3d(5, 5), fd3d(4, 4))).tocsr()  # E and F without entries
    M = si.GeMSLR(diagonal, np.arange(41), [0, 25, 41], device="cuda")
    b = rhs(41, 1, np.float64)
    assert residual(diagonal, M.solve(b), b) < 1e-13
    S = cudss(diagonal, nB=25).S
    assert S is not None
    np.testing.assert_allclose(S.to_dense().cpu().numpy(), fd3d(4, 4).toarray(), atol=1e-14)
    for solver in (cudss(A), dense_lu(A, device="cuda")):
        assert solver.solve(torch.ones(36, 0, device="cuda")).shape == (36, 0)


def test_numpy_and_cpu_tensors_as_the_matrix():
    A = matrix(60)
    b = rhs(60, 1, np.float64)
    tensor = torch.from_numpy(A.toarray())
    for given in (A.toarray(), tensor, A.tocsc()):
        for M in (cudss(given, device="cuda"), dense_lu(given, device="cuda"),
                  cudss(given, device="cuda:0")):
            assert residual(A, M.solve(b), b) < 1e-12
    for given in (A.toarray(), A.tocsc()):  # the GPU is the default
        assert residual(A, cudss(given).solve(b), b) < 1e-12
    with pytest.raises(ValueError, match="NVIDIA GPUs only"):
        cudss(tensor)  # a tensor stays on its device
    G = si.GeMSLR(A.toarray(), device="cuda", rank_k=60)
    assert residual(A, G.solve(b), b) < 1e-11


@pytest.mark.parametrize("nB", [None, 100000])
def test_memory_held_by_pytorch_is_returned(monkeypatch, nB):
    """cuDSS allocates outside PyTorch's pool, so a full pool must be emptied for it.

    The matrix itself lives in the pool, where it would hold back the whole segment.
    """
    A = fd3d(48, 48, 48)
    gc.collect()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    M = cudss(A, nB=nB)
    torch.cuda.empty_cache()
    needed = free - torch.cuda.mem_get_info()[0]
    del M
    outcomes = []

    class Counted(_cudss._Handle):
        def __init__(self, *args):
            outcomes.append(False)
            super().__init__(*args)
            outcomes[-1] = True

    monkeypatch.setattr(_cudss, "_Handle", Counted)
    gc.collect()
    torch.cuda.empty_cache()
    held = torch.empty(int(torch.cuda.mem_get_info()[0] - needed / 2), dtype=torch.uint8, device="cuda")
    del held
    M = cudss(A, nB=nB)
    assert outcomes == [False, True]
    b = rhs(A.shape[0], 1, np.float64)
    if nB is None:
        assert residual(A, M.solve(b), b) < 1e-12


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_autocast_changes_nothing(dtype):
    A = fd3d(10, 10, 10, dtype=dtype)
    b = rhs(1000, 3, dtype)

    def results():
        partial: Any = cudss(A, nB=700)
        yield partial.S.values()
        for M in (cudss(A), dense_lu(A, device="cuda"), partial.with_schur_solver(dense_lu(partial.S)),
                  si.GeMSLR(A, nlev=2, k=2, rank_k=1000, device="cuda")):
            yield M.solve(b)

    expected = list(results())
    with torch.autocast("cuda"):
        found = list(results())
    for x, y in zip(found, expected):
        assert x.dtype == y.dtype and (x - y).norm() <= 1e-4 * y.norm()


def test_many_columns_with_memory_held_by_pytorch():
    """The factorization plans for one column. A large block comes when PyTorch holds the rest."""
    A = fd3d(30, 30, 30)
    M = cudss(A)
    gc.collect()
    torch.cuda.empty_cache()
    held = torch.empty(int(torch.cuda.mem_get_info()[0] - 60e6), dtype=torch.uint8, device="cuda")
    del held
    b = rhs(27000, 512, np.float64)  # 110 MB
    assert residual(A, M.solve(b), b) < 1e-12


def test_singular_matrix():
    A = sparse.lil_matrix(matrix(50))
    A[3] = 0
    with pytest.raises(RuntimeError, match="singular"):
        dense_lu(A.tocsr(), device="cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            cudss(A.tocsr())
        except RuntimeError as exc:
            assert "cuDSS" in str(exc)
        else:
            assert any("replaced" in str(w.message) for w in caught)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("last_method", [cudss, dense_lu, None])
def test_gemslr_is_exact_with_full_rank(dtype, last_method):
    A = fd3d(8, 8, 8, dtype=dtype)
    M = si.GeMSLR(A, nlev=3, k=2, rank_k=512, device="cuda", last_method=last_method)
    b = rhs(512, 3, dtype)
    assert residual(A, M.solve(b), b) < 1e4 * np.finfo(dtype).eps


def test_memory_is_released():
    A = fd3d(20, 20, 20)
    cudss(A)
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.mem_get_info()[0]
    for _ in range(10):
        M = cudss(A, nB=7000)
        M.solve(torch.ones(8000, dtype=torch.float64, device="cuda"))
        del M
    gc.collect()
    torch.cuda.empty_cache()
    assert before - torch.cuda.mem_get_info()[0] < 50e6


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two NVIDIA GPUs")
@pytest.mark.parametrize("nB", [400, 500])
def test_factor_on_another_device(nB):
    """The caller can keep its current device while using factors on a second GPU."""
    A = matrix(500)
    with torch.cuda.device(0):
        cudss(sparse.eye(3, format="csr"))
        b = rhs(500, 2, np.float64).to("cuda:1")
        M = cudss(A, nB=nB, device="cuda:1")
        assert torch.cuda.current_device() == 0
        assert M.device == b.device and M.n_pivot_replaced == 0
        solver = M if M.S is None else M.with_schur_solver(dense_lu(M.S))
        x = solver.solve(b)
        assert torch.cuda.current_device() == 0
        assert x.device == b.device and residual(A, x, b) < 1e-11


def test_scalings_of_well_conditioned_matrices():
    n = 32
    A = np.eye(n, dtype=np.float32) - np.tri(n, k=-1, dtype=np.float32)
    A[:, -1] = 1
    A[0] /= 16
    x = dense_lu(torch.from_numpy(A).cuda()).solve(torch.from_numpy(A.sum(axis=1)).cuda())
    np.testing.assert_allclose(x.cpu(), 1, rtol=1e-5)
    A[0] *= 16
    A[0, -1] = 4
    A[:, 0] /= 16
    x = dense_lu(torch.from_numpy(A).cuda()).solve(torch.from_numpy(A.sum(axis=1)).cuda())
    np.testing.assert_allclose(x.cpu(), 1, rtol=1e-5)
    L = 2.**18
    A = np.array([[L, L, 0, 0], [0, 1 / L, 1 / L, 1 / L], [0, 0, 1 / L, 0], [0, 1, 0, 2]], dtype=np.float32)
    M = cudss(sparse.csr_matrix(A), nB=3)
    assert M.n_pivot_replaced == 0
    x = M.with_schur_solver(dense_lu(M.S)).solve(torch.from_numpy(A.sum(axis=1)).cuda())
    np.testing.assert_allclose(x.cpu(), 1, rtol=1e-5)
    L = 2.**52
    A = np.array([[L, L, 0], [1 / L, -1 / L, 1], [0, 0, 1]], dtype=np.float32)
    M = cudss(sparse.csr_matrix(A), nB=2)
    x = M.with_schur_solver(dense_lu(M.S)).solve(torch.tensor([0, L, L], device="cuda"))
    np.testing.assert_allclose(x.cpu() / L, [0, 0, 1], atol=1e-5)


def test_nearly_singular_inner_level_in_single_precision():
    A = np.array([[1, 0, 4], [0, 1, 1], [4, 1, 1.00001]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "GeMSLR: dropped", RuntimeWarning)
        M = si.GeMSLR(sparse.csr_matrix(A), device="cuda", p=np.arange(3), lev_ptr=[0, 1, 2, 3], rank_k=2,
                   block_method=dense_lu)
    np.testing.assert_allclose(M.solve(torch.from_numpy(A[:, 1]).cuda()).cpu(), [0, 1, 0], atol=1e-5)
