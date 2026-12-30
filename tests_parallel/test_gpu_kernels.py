"""Products, fsai0 and ILU(0) in schurilu.gpu against the CPU results.

Every test runs on CPU tensors, and once more on the first NVIDIA GPU where there is one.
"""
import re
import warnings
from typing import Any

import numpy as np
import pytest
import torch
from scipy import sparse
from scipy.linalg import LinAlgError

import schurilu as si
import schurilu.parallel as sip
from schurilu.gpu import GpuMatrix, _csr, _fsai, _ilu0, _trisolve
from schurilu.utils import fd3d

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
no_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=no_gpu)])
def device(request):
    return request.param


def random_matrix(m, n=None, dtype=np.float64, seed=0, density=None):
    rng = np.random.default_rng(seed)
    n = m if n is None else n
    A = sparse.random(m, n, density=density or min(1, 5 / max(n, 1)), random_state=rng)
    if np.dtype(dtype).kind == "c":
        A = A + 1j * sparse.random(m, n, density=min(1, 2 / max(n, 1)), random_state=rng)
    return sparse.csr_matrix(A, dtype=dtype)


def build(method, A, device, **options) -> Any:
    """A preconditioner on the device. Its class differs from the annotated one for the CPU."""
    return method(GpuMatrix(A, device=device), **options)


def dominant(n, dtype=np.float64, seed=0):
    A = random_matrix(n, dtype=dtype, seed=seed)
    d = np.random.default_rng(seed + 1).uniform(3, 5, n)
    return sparse.csr_matrix(A + sparse.diags(d, shape=(n, n)), dtype=dtype)


def definite(n, dtype=np.float64, seed=0):
    A = random_matrix(n, dtype=dtype, seed=seed)
    A = A @ A.conj().T + .1 * sparse.eye(n)
    return sparse.csr_matrix((A + A.conj().T) / 2, dtype=dtype)


def rhs(n, k=None, dtype=np.float64, seed=3):
    rng = np.random.default_rng(seed)
    shape = n if k is None else (n, k)
    b = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        b = b + 1j * rng.standard_normal(shape)
    return b.astype(dtype)


def compare(M, reference, n, tol, kinds=DTYPES, widths=(None, 0, 1, 3)):
    """Apply M to tensors and compare with a function of NumPy arrays."""
    for kind in kinds:
        for k in widths:
            b = rhs(n, k, kind)
            y = M(torch.from_numpy(b).to(M.device))
            expected = reference(b)
            assert isinstance(y, torch.Tensor) and y.device == M.device
            y = y.cpu().numpy()
            assert y.shape == expected.shape and y.dtype == np.result_type(M.dtype, kind)
            np.testing.assert_allclose(y, expected, rtol=0,
                                       atol=tol * np.abs(expected).max(initial=1e-300))


def eps(dtype):
    return np.finfo(dtype).eps


# Matrix and products

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0), (1, 1), (60, 60), (60, 25), (25, 60)])
def test_product(device, dtype, shape):
    A = random_matrix(shape[0], shape[1], dtype)
    G = GpuMatrix(A, device=device)
    assert G.shape == A.shape and G.dtype == A.dtype and G.nnz == A.nnz
    compare(G, lambda b: A @ b, A.shape[1], 40 * eps(dtype))
    b = torch.from_numpy(rhs(shape[1], 2, dtype)).to(G.device)
    for y in (G @ b, G.matvec(b), G.matmat(b)):
        torch.testing.assert_close(y, G(b))
    x = b[:, 1]    # a column that is not contiguous, and a conjugated one
    torch.testing.assert_close(G @ x, G @ x.clone())
    torch.testing.assert_close(G @ x.conj(), G @ x.conj().resolve_conj())


def test_matrix_inputs(device):
    A = sparse.coo_matrix(([1, 2, 3], ([0, 0, 1], [1, 1, 0])), shape=(2, 2))
    expected = [6., 3.]
    dense = torch.tensor(A.toarray())
    for B in (A, A.toarray(), A.tocsc(), dense, dense.to_sparse_csr(), dense.to_sparse_coo(),
              dense.double().to(device).to_sparse_csr(), GpuMatrix(A, device=device)):
        G = GpuMatrix(B, device=device)
        assert G.dtype == np.float64
        b = torch.tensor([1, 2], device=G.device)
        np.testing.assert_array_equal((G @ b).cpu(), expected)
    H = type(G)(G._matrix, device=G.device)
    assert isinstance(H, GpuMatrix) and H.device == G.device and H.tensors is True


def test_matrix_is_a_copy(device):
    A = fd3d(4, 4)
    G = GpuMatrix(A, device=device)
    A.data[:] = 0
    b = torch.ones(16, dtype=torch.float64, device=G.device)
    assert G._matrix.data.any() and (G @ b).any()


def test_wrong_vectors(device):
    G = GpuMatrix(fd3d(4, 3), device=device)
    good = torch.ones(12, dtype=torch.float64, device=G.device)
    for op in (G, si.fsai0(G), si.ilu0(G)):
        op(good)
        with pytest.raises(TypeError, match="b must be a torch tensor"):
            op(np.ones(12))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="b must be on"):
            op(torch.ones(12, device="meta"))
        for shape in ((11,), (3, 12), (12, 1, 1), ()):
            with pytest.raises(ValueError, match="b must have shape"):
                op(torch.ones(shape, device=G.device))
        with pytest.raises(ValueError, match="autograd"):
            op(good.clone().requires_grad_())
        with pytest.raises(TypeError, match="dense"):
            op(torch.eye(12, device=G.device).to_sparse_csr())


def test_wrong_matrices(device):
    with pytest.raises(ValueError, match="NaN"):
        GpuMatrix(np.array([[1., np.nan]]), device=device)
    with pytest.raises(ValueError, match="autograd"):
        GpuMatrix(torch.eye(2, requires_grad=True), device=device)
    with pytest.raises(ValueError, match="2-D"):
        GpuMatrix(torch.ones(2), device=device)
    G = GpuMatrix(random_matrix(4, 3), device=device)
    for method in (si.ilu0, si.fsai0):
        with pytest.raises(ValueError, match="square"):
            method(G)
        with pytest.raises(TypeError, match="backend="):
            method(GpuMatrix(fd3d(3), device=device), backend="cpp")


def test_device_argument():
    A = fd3d(4, 4)
    assert isinstance(sip.SpMV(A), sip.SpMV) and isinstance(sip.SpMV(A, device="cpu"), sip.SpMV)
    with pytest.raises(ValueError, match="'cpu' or 'cuda'"):
        sip.SpMV(A, device="mps")
    if torch.version.cuda is None:
        with pytest.raises(RuntimeError, match="CUDA build of PyTorch"):
            sip.SpMV(A, device="cuda")
    elif not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="no usable NVIDIA GPU"):
            sip.SpMV(A, device="cuda")
    else:
        G = sip.SpMV(A, device="cuda")
        assert isinstance(G, GpuMatrix) and G.device.type == "cuda"
        assert sip.SpMV(G).device == G.device
        with pytest.raises(ValueError, match="does not exist"):
            sip.SpMV(A, device=f"cuda:{torch.cuda.device_count()}")
    with pytest.raises(TypeError, match="backend="):
        sip.SpMV(A, device="cuda", backend="cpp")


# FSAI(0)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("make", [lambda t: definite(150, t), lambda t: fd3d(6, 5, 4, dtype=t),
                                  lambda t: sparse.csr_matrix(np.array([[4]], t)),
                                  lambda t: sparse.csr_matrix((0, 0), dtype=t)])
def test_fsai0(device, dtype, make):
    A = make(dtype)
    M, reference = build(si.fsai0, A, device), sip.fsai0(A).factor
    plan = sip.prepare(reference)
    L = M._L.to_scipy()
    np.testing.assert_array_equal(L.indptr, reference.L.indptr)
    np.testing.assert_array_equal(L.indices, reference.L.indices)
    np.testing.assert_allclose(L.data, reference.L.data, rtol=0, atol=2e3 * eps(dtype))
    assert M.nnz == si.factor_nnz(M) == reference.nnz and M.shape == A.shape
    compare(M, plan.solve, A.shape[0], 2e3 * eps(dtype))


def test_fsai0_batches(device, monkeypatch):
    A = definite(300)
    whole = build(si.fsai0, A, device)._L.val
    monkeypatch.setattr(_fsai, "_BATCH_ENTRIES", 500)
    torch.testing.assert_close(build(si.fsai0, A, device)._L.val, whole)


def laplacian(n, off=-1., diagonal=2.):
    """A periodic chain of n rows."""
    return sparse.csr_matrix(sparse.diags([diagonal, off, off, off, off], [0, 1, -1, n - 1, 1 - n],
                                          shape=(n, n)))


@pytest.mark.parametrize("name,A,ok", [
    ("dominant", fd3d(20, 20), True),
    ("components", sparse.block_diag([fd3d(200), laplacian(200)]).tocsr(), False),
    ("singular", laplacian(300), False),
    ("not dominant", definite(200), True),
    ("indefinite", fd3d(15, 15, shift=1.), False),
    ("negative diagonal", -fd3d(20, 20), False),
    ("missing diagonal", sparse.csr_matrix((100, 100)), False),
    ("one-sided pattern", sparse.csr_matrix(fd3d(100) + sparse.eye(100, k=7)), False),
    ("not symmetric", sparse.csr_matrix(fd3d(100) @ sparse.diags(np.r_[np.ones(99), 1.1])), False),
])
def test_fsai0_definite(device, name, A, ok):
    G = GpuMatrix(A, device=device)
    assert _fsai._is_definite(G) is ok
    if ok:
        si.fsai0(G)
        return
    with pytest.raises(LinAlgError) as expected:
        si.fsai0(A)
    with pytest.raises(LinAlgError, match=re.escape(str(expected.value))):
        si.fsai0(G)


@pytest.mark.parametrize("A", [fd3d(15, 15, shift=1.),
                               sparse.csr_matrix(fd3d(10, 10) + .1 * sparse.eye(100, k=7))])
def test_fsai0_repair(device, A):
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        reference = si.fsai0(A, repair=True)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        M = build(si.fsai0, A, device, repair=True)
    assert [str(w.message) for w in seen] == [str(w.message) for w in expected]
    assert all(w.filename == __file__ for w in seen)
    compare(M, sip.prepare(reference).solve, A.shape[0], 1e-12)


# ILU(0)

@pytest.fixture(params=[0, 256], ids=["levels", "dense blocks"])
def dense_rows(request, monkeypatch):
    monkeypatch.setattr(_trisolve, "_DENSE_ROWS", request.param)


def problems(dtype):
    yield dominant(220, dtype)
    A = dominant(100, dtype)
    A.data[A.indices[:A.nnz] == np.repeat(np.arange(100), np.diff(A.indptr))] *= \
        np.arange(100) % 9 != 0
    A.eliminate_zeros()
    yield A    # every ninth row has no diagonal entry
    yield sparse.csr_matrix((6, 6), dtype=dtype)
    yield sparse.csr_matrix(np.array([[5]], dtype))
    yield sparse.csr_matrix((0, 0), dtype=dtype)


@pytest.mark.filterwarnings("ignore:ilu0. replaced")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("ordering", ["multicolor", "wavefront", "nd"])
@pytest.mark.parametrize("modified", [False, True])
def test_ilu0(device, dense_rows, dtype, ordering, modified):
    for A in problems(dtype):
        n = A.shape[0]
        G = GpuMatrix(A, device=device)
        for nB in {n, n // 2, 0}:
            options = dict(nB=nB, modified=modified, ordering=ordering, check_stability=False)
            reference = sip.ilu0(A, **options)
            M = sip.ilu0(G, **options)
            factor = reference.factor
            assert M.nB == nB and M.nnz == factor.nnz
            assert si.factor_nnz(M) == si.factor_nnz(factor)
            assert M.n_pivot_replaced == factor.n_pivot_replaced
            tol = 2e4 * eps(dtype)
            compare(M, reference.solve, n, tol, kinds=[dtype, np.complex128], widths=(None, 3))
            if nB == n:
                assert M.S is None
                continue
            S = M.S.to_dense().cpu().numpy()
            np.testing.assert_allclose(S, factor.S.toarray(), atol=tol * np.abs(S).max(initial=1e-30))


def test_ilu0_order_and_first_pivot(device):
    A = fd3d(8, 9).tolil()
    A[0, 0] = A[18, 18] = 0    # both have the first colour
    G = GpuMatrix(A.tocsr(), device=device)
    for ordering, levels, count in (("multicolor", 2, 2), ("wavefront", 16, 1)):
        with pytest.warns(RuntimeWarning, match=f"ilu0: replaced {count} .* first in row 0"):
            M = sip.ilu0(G, ordering=ordering)
        assert (M.n_pivot_replaced, M.first_pivot_replaced) == (count, 0)
        order, level_ptr = _ilu0.order_rows(G._matrix, 72, ordering)
        assert len(level_ptr) == levels + 1
        assert sorted(order) == list(range(72))
    with pytest.warns(RuntimeWarning) as seen:
        si.ilu0(G)
    assert seen[0].filename == __file__
    with pytest.raises(ValueError, match="ordering must be"):
        sip.ilu0(G, ordering="amd")


def test_ilu0_is_exact_without_fill(device):
    """A block diagonal matrix with dense blocks and a tridiagonal one have no fill."""
    rng = np.random.default_rng(0)
    blocks = sparse.block_diag([sparse.csr_matrix(rng.standard_normal((m, m)) + 5 * np.eye(m))
                                for m in (1, 7, 20, 3)])
    for A in (blocks.tocsr(), fd3d(500)):
        G = GpuMatrix(A, device=device)
        b = torch.from_numpy(rhs(A.shape[0], 2)).to(G.device)
        for ordering in ("wavefront", "nd", "multicolor"):
            if A is not blocks and ordering != "wavefront" and A.shape[0] == 500:
                continue    # other orders of a chain have fill
            x = sip.ilu0(G, ordering=ordering).solve(b)
            assert torch.linalg.norm(G @ x - b) <= 1e-10 * torch.linalg.norm(b)


@pytest.mark.parametrize("nB", [0, 1, 80, 159])
@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_ilu0_schur_steps(device, dtype, nB):
    A = dominant(160, dtype)
    M = build(sip.ilu0, A, device, nB=nB)
    reference = sip.ilu0(A, nB=nB, ordering="multicolor")
    S = reference.factor.S.toarray()
    np.testing.assert_allclose(M.S.to_dense().cpu(), S, atol=1e3 * eps(dtype))
    two_level = reference.with_schur_solver(np.linalg.inv(S).astype(dtype))
    for k in (None, 3):
        for kind in (dtype, np.complex128):
            b = rhs(160, k, kind)
            w, g = M.eliminate(torch.from_numpy(b).to(M.device))
            y = np.linalg.solve(S.astype(np.complex128), g.cpu().numpy())
            y = y if np.iscomplexobj(g.cpu().numpy()) else y.real
            x = M.back_substitute(w, torch.from_numpy(y).to(M.device).to(g.dtype))
            np.testing.assert_allclose(x.cpu(), si.preconditioners.TwoLevel.solve(two_level.factor, b),
                                       atol=1e4 * eps(dtype))
    with pytest.raises(ValueError, match="partial"):
        build(si.ilu0, A, device).eliminate(torch.ones(160, device=M.device))


def test_ilu0_dtype_and_finite(device):
    A = dominant(50)
    G = GpuMatrix(A, device=device)
    for dtype in (np.float32, torch.float32, torch.complex128):
        M = sip.ilu0(G, dtype=dtype)
        reference = sip.ilu0(A, dtype=dtype, ordering="multicolor")
        assert M.dtype == reference.dtype
        compare(M, reference.solve, 50, 1e3 * eps(M.dtype), widths=(None,))
    with pytest.raises(ValueError, match="complex but dtype"):
        build(si.ilu0, 1j * A, device, dtype=np.float64)
    B = A.copy()
    B.data[3] = 1e300
    with pytest.raises(ValueError, match="after conversion to float32"):
        build(si.ilu0, B, device, dtype=np.float32)


@pytest.mark.parametrize("scale", [1e-300, 1e-150, 1., 1e150, 1e300])
@pytest.mark.parametrize("phase", [1, 1j])
def test_ilu0_scaling(device, scale, phase):
    A = dominant(60) * (scale * phase)
    M = build(si.ilu0, A, device)
    reference = sip.ilu0(A, ordering="multicolor")
    assert M.n_pivot_replaced == 0
    b = rhs(60) * scale
    np.testing.assert_allclose(M(torch.from_numpy(b).to(M.device)).cpu(), reference(b), rtol=1e-11)


def growing(n, ratio, dtype=np.float64, scale=1.):
    """A lower bidiagonal matrix whose solves grow by ratio in every row."""
    return sparse.csr_matrix(sparse.diags([scale, -ratio * scale], [0, -1], shape=(n, n)), dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scale", [1., 1e-20, 1e20])
@pytest.mark.parametrize("ratio", [1., 1e3])
def test_ilu0_stability_check(device, dense_rows, dtype, scale, ratio):
    A = growing(200, ratio, dtype, scale)
    G = GpuMatrix(A, device=device)
    seen = []
    for matrix in (A, G):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            sip.ilu0(matrix, ordering="wavefront")
        seen.append(any("pivot growth" in str(w.message) for w in record))
    assert seen[0] == seen[1] == (ratio > 1)


def test_ilu0_updates_in_batches(device, monkeypatch):
    A = dominant(300)
    G = GpuMatrix(A, device=device)
    whole = [M.val for M in _parts(sip.ilu0(G, nB=200))]
    monkeypatch.setattr(_ilu0, "_BATCH_UPDATES", 50)
    for a, b in zip(whole, [M.val for M in _parts(sip.ilu0(G, nB=200))]):
        torch.testing.assert_close(a, b)


def _parts(M):
    return M._L._coupling, M._U._coupling, M._E, M._F, M._S


def test_levels():
    A = sparse.tril(random_matrix(300, density=.01), -1).tocsr()
    level = _trisolve.levels(A.indptr, A.indices)
    for i in range(300):
        needs = A.indices[A.indptr[i]:A.indptr[i + 1]]
        assert level[i] == (level[needs].max() + 1 if len(needs) else 0)
    assert _trisolve._merge([0, 5, 6, 7, 300, 301], 100) == [(0, 7, True), (7, 300, False),
                                                           (300, 301, False)]


@pytest.mark.parametrize("name", ["fsai0", "ilu0"])
def test_iteration_counts(device, name):
    """CG with the device solves takes as many steps as with the CPU ones."""
    A = fd3d(16, 15, 14)
    b = rhs(A.shape[0])
    G = GpuMatrix(A, device=device)
    M = getattr(si, name)(G)
    reference = sip.fsai0(A) if name == "fsai0" else sip.ilu0(A, ordering="multicolor")
    steps: list[float] = []
    si.pcg(A, b, M=reference, tol=1e-8, callback=steps.append)
    x, count = conjugate_gradients(G, M, torch.from_numpy(b).to(G.device), 1e-8)
    assert abs(count - len(steps)) <= 1
    assert np.linalg.norm(A @ x.cpu().numpy() - b) <= 1.1e-8 * np.linalg.norm(b)


def conjugate_gradients(A, M, b, tol):
    x = torch.zeros_like(b)
    r = b.clone()
    p = z = M(r)
    rho = r @ z
    for step in range(1, 500):
        q = A @ p
        alpha = rho / (p @ q)
        x += alpha * p
        r -= alpha * q
        if torch.linalg.norm(r) <= tol * torch.linalg.norm(b):
            break
        z = M(r)
        rho, previous = r @ z, rho
        p = z + rho / previous * p
    return x, step


@no_gpu
def test_nothing_returns_to_the_host():
    """Setup and solves on a GPU stay there, also under another stream."""
    A = fd3d(20, 20, 20)
    G = sip.SpMV(A, device="cuda")
    b = torch.ones(A.shape[0], dtype=torch.float64, device="cuda")
    for M in (si.fsai0(G), si.ilu0(G)):
        x = M(b)
        torch.cuda.set_sync_debug_mode("error")
        try:
            M(b)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            y = M(b)
        stream.synchronize()
        torch.testing.assert_close(x, y)
    assert _csr.torch_device("cuda").index is not None
