"""Products, preconditioners and triangular solves in schurilu.gpu against the CPU results.

Every test runs on CPU tensors, and once more on the first NVIDIA GPU or on the Apple GPU where
there is one. An Apple GPU has only single precision, so `real` is float32 there.
"""
import copy
import functools
import gc
import re
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from scipy import sparse
from scipy.linalg import LinAlgError

import schurilu as si
import schurilu.parallel as sip
from schurilu.gpu import GpuMatrix, _csr, _fsai, _ilu0, _metal, _prepare, _trisolve
from schurilu.utils import fd3d

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
no_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def usable_mps() -> bool:
    """Virtual machines can report an Apple GPU that has no memory."""
    if not torch.backends.mps.is_available():
        return False
    try:
        return bool(torch.ones(1, device="mps").cpu()[0])
    except RuntimeError:
        return False


no_mps = pytest.mark.skipif(not usable_mps(), reason="needs an Apple GPU")


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=no_gpu), pytest.param("mps", marks=no_mps)])
def device(request, monkeypatch):
    if request.param == "mps":
        dtype = request.node.callspec.params.get("dtype", np.float32)
        if dtype not in (np.float32, torch.float32):
            pytest.skip("an Apple GPU works in float32")

    def refuse(self, *args, **options):
        raise TypeError("a tensor on a GPU does not convert to an array")

    monkeypatch.setattr(torch.Tensor, "__array__", refuse)
    return request.param


@pytest.fixture
def real(device):
    return np.float32 if device == "mps" else np.float64


@pytest.fixture
def double(device):
    if device == "mps":
        pytest.skip("an Apple GPU has no double precision")


def test_tensors_do_not_convert(device):
    with pytest.raises(TypeError, match="convert"):
        np.asarray(torch.ones(3))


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
        if M.device.type == "mps" and eps(kind) < 1e-10:
            continue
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


def test_matrix_inputs(device, double):
    A = sparse.coo_matrix(([1, 2, 3], ([0, 0, 1], [1, 1, 0])), shape=(2, 2))
    expected = [6., 3.]
    dense = torch.tensor(A.toarray())
    for B in (A, A.toarray(), A.tocsc(), dense, dense.to_sparse_csr(), dense.to_sparse_coo(),
              dense.double().to(device).to_sparse_csr(), GpuMatrix(A, device=device)):
        G = GpuMatrix(B, device=device)
        assert G.dtype == np.float64
        b = torch.tensor([1, 2], device=G.device)
        np.testing.assert_array_equal((G @ b).cpu().numpy(), expected)
    H = type(G)(G._matrix, device=G.device)
    assert isinstance(H, GpuMatrix) and H.device == G.device and H.tensors is True


@pytest.mark.parametrize("dtype, values, total", [
    (torch.int8, [100, 100], 200), (torch.float32, [1e8, 1, -1e8], 1)])
def test_duplicates_are_added_in_double(device, dtype, values, total):
    where = torch.zeros((2, len(values)), dtype=torch.int64)
    A = torch.sparse_coo_tensor(where, torch.tensor(values, dtype=dtype), (1, 1), check_invariants=True)
    assert GpuMatrix(A.to(device), device=device)._matrix[0, 0] == total
    with pytest.raises(ValueError, match="dense dimensions"):
        GpuMatrix(torch.ones(2, 2).to_sparse(1), device=device)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", [torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64])
def test_integer_vectors(device, dtype, kind):
    """The results have the dtype that the CPU gives."""
    A = fd3d(4).astype(dtype)
    b = torch.tensor([1, 0, 1, 1], dtype=kind)
    G: Any = GpuMatrix(A, device=device)
    for M, N in ((G, sip.SpMV(A)), (sip.ilu0(G), sip.ilu0(A))):
        if device == "mps" and kind in (torch.int32, torch.int64):
            with pytest.raises(TypeError, match="takes double precision"):
                M(b.to(G.device))
            continue
        x, y = M(b.to(G.device)), N(b)
        assert x.dtype == y.dtype
        torch.testing.assert_close(x.cpu(), y)


def test_matrix_is_a_copy(device, real):
    A = fd3d(4, 4, dtype=real)
    G = GpuMatrix(A, device=device)
    A.data[:] = 0
    b = torch.ones(16, device=G.device)
    assert G._matrix.data.any() and (G @ b).any()


def test_wrong_vectors(device, real):
    G = GpuMatrix(fd3d(4, 3, dtype=real), device=device)
    good = torch.ones(12, device=G.device)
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
            op(torch.eye(12, device=G.device).to_sparse_coo())


def test_wrong_matrices(device, real):
    with pytest.raises(ValueError, match="NaN"):
        GpuMatrix(np.array([[1., np.nan]]), device=device)
    with pytest.raises(ValueError, match="autograd"):
        GpuMatrix(torch.eye(2, requires_grad=True), device=device)
    with pytest.raises(ValueError, match="2-D"):
        GpuMatrix(torch.ones(2), device=device)
    G = GpuMatrix(random_matrix(4, 3, real), device=device)
    for method in (si.ilu0, si.fsai0):
        with pytest.raises(ValueError, match="square"):
            method(G)
        with pytest.raises(TypeError, match="backend="):
            method(GpuMatrix(fd3d(3, dtype=real), device=device), backend="cpp")


@pytest.mark.filterwarnings("ignore:ILU factors", "ignore:ilu0")
def test_finite_check_after_an_unchecked_matrix(device, real):
    G: Any = GpuMatrix(np.array([[1., np.inf], [0, 1]], real), device=device, check_finite=False)
    for method in (si.ilu0, si.fsai0, si.ilut):
        with pytest.raises(ValueError, match="infs or NaNs"):
            method(G)
    assert sip.ilu0(G, check_finite=False, check_stability=False).n == 2
    G = GpuMatrix(np.eye(2, dtype=real), device=device, check_finite=False)
    assert sip.ilu0(G).n == sip.ilu0(G).n == 2


def test_device_argument():
    A = fd3d(4, 4)
    assert isinstance(sip.SpMV(A), sip.SpMV) and isinstance(sip.SpMV(A, device="cpu"), sip.SpMV)
    with pytest.raises(ValueError, match="'cpu', 'cuda' or 'mps'"):
        sip.SpMV(A, device="meta")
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


class NamedProduct(sip.SpMV):
    def __init__(self, name, A, shift=0., backend=None, **options):
        super().__init__(A + shift * sparse.eye(A.shape[0], format="csr"), **options)
        self.name = name, backend


def test_classes_derived_from_spmv():
    """Their constructors can take other arguments, and they stay on the CPU."""
    A = fd3d(4, 4)
    x = np.arange(16.)
    for M in (NamedProduct("a", A), NamedProduct("a", A, shift=2., backend="b"),
              NamedProduct(name="a", A=A, device="cpu"), copy.copy(NamedProduct("a", A))):
        assert type(M) is NamedProduct and M.name[0] == "a"
    np.testing.assert_allclose(NamedProduct("a", A, shift=2.) @ x, A @ x + 2 * x, rtol=1e-14)
    with pytest.raises(TypeError, match="NamedProduct runs on the CPU"):
        NamedProduct("a", A, device="cuda")

    class Plain(sip.SpMV):
        pass

    G: Any = SimpleNamespace(tensors=True, device="cuda:0", _matrix=A)
    with pytest.raises(TypeError, match="Plain runs on the CPU"):
        Plain(G)
    wrong: Any = sip.SpMV
    for device in (None, "cuda"):
        with pytest.raises(TypeError, match="positional"):
            wrong(A, 3, device=device)
        with pytest.raises(TypeError, match="unexpected keyword"):
            wrong(A, name=3, device=device)


@pytest.mark.parametrize("device", [None, 0, 1, "cuda:0", torch.device("cuda", 0)])
def test_spmv_passes_the_device_on(monkeypatch, device):
    G: Any = SimpleNamespace(device="cuda:3")
    monkeypatch.setattr(sip, "_matrix_device", lambda *args, **options: torch.device("cuda", 0))
    monkeypatch.setattr("schurilu.gpu.GpuMatrix", lambda A, device: (A, device))
    if device is None:
        assert sip.SpMV(G) == (G, "cuda:3")
    else:
        A = fd3d(4, 4)
        assert sip.SpMV(A, device=device) == (A, device)


def test_default_device_does_not_matter(device, real):
    A = fd3d(9, 9, dtype=real)
    G = GpuMatrix(A, device=device)
    b = torch.ones(81, device=G.device)
    try:
        for default in ("cpu", "meta"):
            torch.set_default_device(default)
            H = GpuMatrix(A, device=device)
            for op in (H, si.fsai0(H), si.ilu0(H)):
                assert op(b).device == G.device
    finally:
        torch.set_default_device(None)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two NVIDIA GPUs")
@pytest.mark.parametrize("method", [si.fsai0, si.ilu0])
def test_setup_on_another_device(method):
    A = fd3d(9, 9)
    b = rhs(81)
    with torch.cuda.device(0):
        G = GpuMatrix(A, device="cuda:1")
        M = method(G)
        assert torch.cuda.current_device() == 0
        x = M.solve(torch.from_numpy(b).to(G.device))
        assert torch.cuda.current_device() == 0 and x.device == G.device
        np.testing.assert_allclose(x.cpu().numpy(), method(A).solve(b), rtol=1e-11, atol=1e-12)
        y = si.mixed(M)(torch.from_numpy(b).to(G.device))
        assert torch.cuda.current_device() == 0 and y.device == G.device
        np.testing.assert_allclose(y.cpu().numpy(), x.cpu().numpy(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_default_dtype_does_not_matter(device, dtype):
    A = fd3d(9, 9)
    b = torch.from_numpy(rhs(81)).to(device)
    methods: list[Any] = [si.fsai0, si.ilu0]
    expected = [f(GpuMatrix(A, device=device))(b) for f in methods]
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        for f, x in zip(methods, expected):
            for size in (1., 1e307):
                y = f(GpuMatrix(A, device=device))(b * size) / size
                torch.testing.assert_close(y, x)
        assert not _fsai._is_definite(GpuMatrix(star(150, 1 / 3), device=device))
    finally:
        torch.set_default_dtype(before)


def test_inference_mode(device, real):
    A = fd3d(9, 9, dtype=real)
    b = torch.from_numpy(rhs(81, dtype=real)).to(device)
    methods: list[Any] = [si.fsai0, si.ilu0]
    for f in methods:
        with torch.inference_mode():
            M = f(GpuMatrix(A, device=device))
        torch.testing.assert_close(M(b), f(GpuMatrix(A, device=device))(b))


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


def test_fsai0_batches(device, double, monkeypatch):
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
def test_fsai0_definite(device, real, name, A, ok):
    A = A.astype(real)
    G = GpuMatrix(A, device=device)
    if device != "mps":
        assert _fsai._is_definite(G) is ok
    if ok:
        si.fsai0(G)
        return
    with pytest.raises(LinAlgError) as expected:
        si.fsai0(A)
    with pytest.raises(LinAlgError, match=re.escape(str(expected.value))):
        si.fsai0(G)


def test_fsai0_sums_small_terms(device):
    """Many small off-diagonal entries make a single precision matrix indefinite."""
    m, t = 2**18, 2.**-26
    n = m + 2
    row = sparse.coo_matrix((np.r_[-1., np.full(m, -t)], (np.zeros(m + 1, int), np.arange(1, n))), shape=(n, n))
    d = np.r_[1., 1 + 2.**-20, np.full(m, t)]
    A = sparse.csr_matrix(row + row.T + sparse.diags(d), dtype=np.float32)
    assert A.astype(np.float64).sum() < -3e-3
    for matrix in (A, GpuMatrix(A, device=device)):
        with pytest.raises(LinAlgError, match="positive definite"):
            si.fsai0(matrix)


def star(leaves, weight, total=None):
    """The Laplacian of a star, whose centre has the diagonal entry `total`."""
    n = leaves + 1
    total = np.cumsum(np.full(leaves, weight))[-1] if total is None else total
    row = sparse.coo_matrix((np.full(leaves, -weight), (np.zeros(leaves, int), np.arange(1, n))), shape=(n, n))
    return sparse.csr_matrix(row + row.T + sparse.diags(np.r_[total, np.full(leaves, weight)]))


@pytest.mark.parametrize("leaves, weight", [(64, .13), (90, .7), (150, 1 / 3)])
def test_fsai0_rejects_laplacians(device, double, leaves, weight):
    """A rounded sum of a row must not make a singular matrix diagonally dominant."""
    for total in (leaves * weight, None):
        assert not _fsai._is_definite(GpuMatrix(star(leaves, weight, total), device=device))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_fsai0_random(device, dtype):
    """Definite, singular, indefinite and unsymmetric matrices end as on the CPU."""
    n, eye = 150, sparse.eye(150)
    for seed in range(3):
        X = random_matrix(n, dtype=dtype, seed=seed)
        B = X @ X.conj().T
        d = sparse.diags(10. ** np.random.default_rng(seed).uniform(-3, 3, n))
        for A in (B + .01 * eye, d @ (B + .1 * eye) @ d, B, B - .3 * eye, X + 9 * eye):
            A = sparse.csr_matrix(A, dtype=dtype)
            results: list[Any] = []
            for matrix in (A, GpuMatrix(A, device=device)):
                try:
                    results.append(si.fsai0(matrix))
                except LinAlgError as error:
                    results.append(str(error))
            reference, M = results
            if isinstance(reference, str) or isinstance(M, str):
                assert reference == M
            else:
                np.testing.assert_allclose(M._L.to_scipy().data, reference.L.data, rtol=0,
                                           atol=1e6 * eps(dtype) * np.abs(reference.L.data).max())


def test_dominance_is_exact(device, double):
    values = np.array([.13] * 64 + [1., 2.**-60, 2.**-60])
    rows = np.repeat([0, 1], [64, 3])
    arrays = (rows, values, np.array([8.32, 1.]), np.array([64, 3]))
    gap = _fsai._dominance(*(torch.from_numpy(v).to(device) for v in arrays))
    np.testing.assert_array_equal(gap.cpu().numpy(), [0, -2.**-59])


def test_fsai0_marked_rows_far_away(device, double, monkeypatch):
    """A weakly dominant chain with one strict row needs no CG test, whatever its length."""
    monkeypatch.setattr(_fsai, "_positive_curvature", None)
    for ok in (True, False):
        A = laplacian(900).tolil()
        A[0, 0] += ok
        G = GpuMatrix(A.tocsr(), device=device)
        marked = (torch.arange(900, device=G.device) == 0) & ok
        assert bool(_fsai._every_component(G, marked)) is ok
        if ok:
            assert _fsai._is_definite(G)


@pytest.mark.parametrize("A", [fd3d(15, 15, shift=1.),
                               sparse.csr_matrix(fd3d(10, 10) + .1 * sparse.eye(100, k=7))])
def test_fsai0_repair(device, real, A):
    A = A.astype(real)
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        reference = si.fsai0(A, repair=True)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        M = build(si.fsai0, A, device, repair=True)
    assert [str(w.message) for w in seen] == [str(w.message) for w in expected]
    assert all(w.filename == __file__ for w in seen)
    compare(M, sip.prepare(reference).solve, A.shape[0], 1e4 * eps(real))


# ILU(0)

@pytest.fixture(params=[0, 256], ids=["levels", "dense blocks"])
def dense_rows(request, monkeypatch):
    monkeypatch.setattr(_trisolve, "_DENSE_ROWS", request.param)


NARROW = _ilu0._NARROW


@pytest.fixture(autouse=True)
def setup_on_device(monkeypatch):
    """The matrices here are small, so their factors would come from the CPU."""
    monkeypatch.setattr(_ilu0, "_NARROW", 0)


@pytest.fixture(params=[0, 10**9], ids=["device setup", "CPU setup"])
def both_setups(request, monkeypatch, setup_on_device):
    monkeypatch.setattr(_ilu0, "_NARROW", request.param)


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
def test_ilu0(device, both_setups, dense_rows, dtype, ordering, modified):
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


def test_ilu0_order_and_first_pivot(device, real, both_setups):
    A = fd3d(8, 9, dtype=real).tolil()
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


def test_ilu0_is_exact_without_fill(device, real, both_setups):
    """A block diagonal matrix with dense blocks and a tridiagonal one have no fill."""
    rng = np.random.default_rng(0)
    blocks = sparse.block_diag([sparse.csr_matrix(rng.standard_normal((m, m)) + 5 * np.eye(m))
                                for m in (1, 7, 20, 3)])
    for A in (blocks.tocsr(), fd3d(500)):
        G = GpuMatrix(A.astype(real), device=device)
        b = torch.from_numpy(rhs(A.shape[0], 2, real)).to(G.device)
        for ordering in ("wavefront", "nd", "multicolor"):
            if A is not blocks and ordering != "wavefront" and A.shape[0] == 500:
                continue    # other orders of a chain have fill
            x = sip.ilu0(G, ordering=ordering).solve(b)
            # The chain has a condition number of 1e5.
            size = torch.linalg.norm(x if device == "mps" else b)
            assert torch.linalg.norm(G @ x - b) <= max(1e-10, 10 * eps(real)) * size


@pytest.mark.parametrize("nB", [0, 1, 80, 159])
@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_ilu0_schur_steps(device, both_setups, dtype, nB):
    A = dominant(160, dtype)
    M = build(sip.ilu0, A, device, nB=nB)
    reference = sip.ilu0(A, nB=nB)
    S = reference.factor.S.toarray()
    np.testing.assert_allclose(M.S.to_dense().cpu().numpy(), S, atol=1e3 * eps(dtype))
    two_level = reference.with_schur_solver(np.linalg.inv(S).astype(dtype))
    for k in (None, 3):
        for kind in (dtype, np.complex64 if device == "mps" else np.complex128):
            b = rhs(160, k, kind)
            w, g = M.eliminate(torch.from_numpy(b).to(M.device))
            y = np.linalg.solve(S.astype(np.complex128), g.cpu().numpy())
            y = y.astype(np.result_type(kind, np.complex64))
            y = y if np.iscomplexobj(g.cpu().numpy()) else y.real
            x = M.back_substitute(w, torch.from_numpy(y).to(M.device).to(g.dtype))
            np.testing.assert_allclose(x.cpu().numpy(), si.preconditioners.TwoLevel.solve(two_level.factor, b),
                                       atol=1e4 * eps(dtype))
    with pytest.raises(ValueError, match="partial"):
        build(si.ilu0, A, device).eliminate(torch.ones(160, device=M.device))


def test_ilu0_schur_parts(device, real):
    M = build(si.ilu0, fd3d(3, 3, dtype=real), device, nB=5)
    w, g = M.eliminate(torch.ones(9, device=device))
    with pytest.raises(ValueError, match="w must have 5 rows"):
        M.back_substitute(g, w)


def test_ilu0_dtype_and_finite(device, double, both_setups):
    A = dominant(50)
    G = GpuMatrix(A, device=device)
    for dtype in (np.float32, torch.float32, torch.complex128):
        M = sip.ilu0(G, dtype=dtype)
        reference = sip.ilu0(A, dtype=dtype)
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
def test_ilu0_scaling(device, real, scale, phase):
    if device == "mps":
        if phase != 1:
            pytest.skip("an Apple GPU takes no complex matrices")
        scale **= .1
    A = (dominant(60) * (scale * phase)).astype(real if phase == 1 else np.complex128)
    M = build(si.ilu0, A, device)
    reference = sip.ilu0(A)
    assert M.n_pivot_replaced == 0
    b = (rhs(60) * scale).astype(real)
    np.testing.assert_allclose(M(torch.from_numpy(b).to(M.device)).cpu().numpy(), reference(b),
                               rtol=max(1e-11, 1e3 * eps(real)))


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


def test_ilu0_updates_in_batches(device, real, monkeypatch):
    A = dominant(300, real)
    G = GpuMatrix(A, device=device)
    b = torch.from_numpy(rhs(300, dtype=real)).to(G.device)
    for modified in (False, True):
        with monkeypatch.context() as patch:
            whole: Any = sip.ilu0(G, nB=200, modified=modified)
            patch.setattr(_ilu0, "_BATCH_UPDATES", 50)
            M: Any = sip.ilu0(G, nB=200, modified=modified)
        for x, y in zip((*whole.eliminate(b), whole.S.values()), (*M.eliminate(b), M.S.values())):
            torch.testing.assert_close(x, y)


@pytest.mark.parametrize("long_row", [0, 8])
@pytest.mark.parametrize("modified", [False, True])
@pytest.mark.parametrize("nB", [None, 70])
def test_ilu0_long_rows(device, real, monkeypatch, long_row, modified, nB):
    """Dense rows and columns are updated through the shorter of the two rows."""
    monkeypatch.setattr(_ilu0, "_LONG_ROW", long_row)
    monkeypatch.setattr(_ilu0, "_BATCH_UPDATES", 500)
    A = (fd3d(10, 10) + 6 * sparse.eye(100)).tolil()
    A[3, :], A[:, 3] = -.1, -.2
    A[60, 20:], A[20:, 60] = .1, -.1
    A[3, 3] = A[60, 60] = 30
    A = A.tocsr().astype(real)
    b = np.random.default_rng(0).standard_normal((100, 2)).astype(real)
    for ordering in ("multicolor", "wavefront", "nd"):
        options: Any = dict(nB=nB, modified=modified, ordering=ordering)
        M = sip.ilu0(GpuMatrix(A, device=device), **options)
        expected = sip.ilu0(A, **options).solve(b)
        x = M.solve(torch.tensor(b, device=device)).cpu().numpy()
        np.testing.assert_allclose(x, expected, rtol=1e4 * eps(real), atol=1e3 * eps(real))


def test_ilu0_work_of_an_arrow_matrix(device, real, monkeypatch):
    """A dense first row and column cost O(n) updates, not n^2."""
    n = 3000
    A = sparse.diags([4.], [0], shape=(n, n)).tolil()
    A[0, :], A[:, 0], A[0, 0] = 1., 1., n
    monkeypatch.setattr(_ilu0, "_BATCH_UPDATES", 10 * n)
    calls = []
    search = torch.searchsorted

    def counted(*args, **options):
        calls.append(args)
        return search(*args, **options)

    monkeypatch.setattr(torch, "searchsorted", counted)
    sip.ilu0(GpuMatrix(A.tocsr().astype(real), device=device))
    assert len(calls) < 10


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_ilu0_magnitude_overflows(device, dtype):
    """The parts are finite, though the magnitude of the entry is not."""
    A = np.array([[.5, .9 + .9j, 0], [.1, .5, .1], [0, .1, .9]]) * float(np.finfo(dtype).max)
    G = GpuMatrix(sparse.csr_matrix(A.astype(dtype)), device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert si.ilu0(G, check_stability=False).n_pivot_replaced == 0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("long_row", [0, 8, 1000])
@pytest.mark.parametrize("nB", [16, 1])
def test_modified_sum_overflows(device, monkeypatch, dtype, long_row, nB):
    """The dropped entries of row 1 add up to a finite number, those of row 0 do not."""
    if device == "mps" and nB == 16:
        pytest.skip("reciprocals of the pivots are subnormal, which an Apple GPU takes as zero")
    monkeypatch.setattr(_ilu0, "_LONG_ROW", long_row)
    monkeypatch.setattr(_trisolve, "_DENSE_ROWS", 0)
    h = float(np.finfo(dtype).max) / 8
    A = np.eye(16) * h
    A[0, 1:], A[1, 0] = h, h / 16
    A[2, 0], A[2, 3:10] = h, h     # overflows in the middle, but the sum is not much larger than h
    B = sparse.csr_matrix(A.astype(dtype))
    M = build(sip.ilu0, B, device, nB=nB, modified=True, check_stability=False)
    F = sip.ilu0(B, nB=nB, modified=True, check_stability=False)
    b = rhs(16, dtype=dtype)
    np.testing.assert_allclose(M(torch.from_numpy(b).to(M.device)).cpu().numpy(), F(b), rtol=10 * eps(dtype))
    if nB == 1:
        np.testing.assert_allclose(M.S.to_dense().cpu().numpy() / h, F.factor.S.toarray() / h, rtol=10 * eps(dtype))


@pytest.mark.filterwarnings("ignore:ilu0. replaced")
@pytest.mark.parametrize("modified", [False, True])
def test_ilu0_badly_scaled(device, real, both_setups, dense_rows, modified):
    A = dominant(300, real)
    d = sparse.diags(2. ** np.random.default_rng(0).integers(-25, 26, 300))
    Z = dominant(300, real).tolil()
    Z[5, 5] = Z[200, 200] = 0
    Z[77] = 0
    tol = 1e-10 if real == np.float64 else 1e-3
    for B in (d @ A, A @ d, d @ A @ d, Z):
        B = sparse.csr_matrix(B, dtype=real)
        b = (B @ rhs(300)).astype(real)
        F = si.ilu0(B, modified=modified, check_stability=False)
        M = build(si.ilu0, B, device, modified=modified, check_stability=False)
        assert (M.n_pivot_replaced, M.first_pivot_replaced) == (F.n_pivot_replaced, F.first_pivot_replaced)
        expected = F.solve(b)
        x = M(torch.from_numpy(b).to(device)).cpu().numpy()
        np.testing.assert_allclose(x, expected, rtol=0, atol=tol * np.abs(expected).max())


@pytest.mark.filterwarnings("ignore:ilu0. replaced")
def test_first_replaced_pivot(device, real, both_setups):
    """The smallest row, not the first one by level."""
    n = 130
    rng = np.random.default_rng(1)
    A = sparse.csr_matrix(sparse.bmat([[fd3d(10, 10), sparse.random(100, 30, .1, random_state=rng)],
                                       [sparse.random(30, 100, .1, random_state=rng), None]]), dtype=real)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F, M = si.ilu0(A), build(si.ilu0, A, device)
    assert F.n_pivot_replaced > 1 and A.shape == (n, n)
    assert (M.n_pivot_replaced, M.first_pivot_replaced) == (F.n_pivot_replaced, F.first_pivot_replaced)


@pytest.mark.parametrize("modified", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_smallest_number_is_not_a_zero_row(device, dtype, modified):
    if device == "mps":
        pytest.skip("an Apple GPU takes subnormal numbers as zero")
    v = np.nextafter(np.zeros(1, dtype).real, 1)[0]
    A = sparse.csr_matrix(np.array([[0, v], [0, 1]], dtype=dtype))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = build(sip.ilu0, A, device, modified=modified)
        D = si.ilu0(A, modified=modified).D
    np.testing.assert_array_equal(M._D.cpu().numpy(), D[M._last.cpu().numpy()])


@pytest.mark.filterwarnings("ignore:ilu0")
@pytest.mark.parametrize("modified", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scale", [2.**-30, 1., 2.**30])
def test_ilu0_zero_rows_follow_the_units(device, dtype, modified, scale, monkeypatch):
    monkeypatch.setattr(_ilu0, "_NARROW", 0)
    A = dominant(200, dtype=dtype).tolil()
    A[[3, 90, 150]] = 0
    A = scale * A.tocsr().astype(dtype)
    A = sparse.csr_matrix(A, dtype=dtype)
    M = build(sip.ilu0, A, device, modified=modified)
    D = si.ilu0(A, modified=modified).D[M._last.cpu().numpy()]
    np.testing.assert_allclose(M._D.cpu().numpy(), D, rtol=1e-4 if dtype in (np.float32, np.complex64) else 1e-11)
    assert M.n_pivot_replaced == 3


@pytest.mark.filterwarnings("ignore:ilu0")
@pytest.mark.parametrize("dtype", DTYPES)
def test_ilu0_replacement_pivots(device, dtype):
    """Zero pivots get the same size as on the CPU, for rows of 1 to 60 ones."""
    A = sparse.csr_matrix(np.triu(np.ones((60, 60)), 1), dtype=dtype)
    M = build(sip.ilu0, A, device, ordering="wavefront")
    D = sip.ilu0(A, ordering="wavefront").factor.D
    np.testing.assert_array_equal(M._D.cpu().numpy(), D[M._last.cpu().numpy()])


@pytest.mark.parametrize("dtype", DTYPES)
def test_merged_blocks_are_refined(device, dtype):
    """The inverse of U is large where the pivots suggest it is small, and terms of 1e11 cancel."""
    single = eps(dtype) > 1e-10
    k = 8 if single else 19
    c = 2.**k
    U = np.array([[1, c, .3], [0, 1, c], [0, 0, 1]])
    d = 2.**-np.array([4 * k - (10 if single else 24), 2 * k - (5 if single else 12), 0])
    x = np.array([1, 0, 1], dtype=dtype)
    A = sparse.csr_matrix((d[:, None] * U).astype(dtype))
    M = build(sip.ilu0, A, device, ordering="wavefront", check_stability=False)
    assert M.levels == (1, 1)
    y = M.solve(torch.from_numpy(A @ x).to(M.device)).cpu().numpy()
    np.testing.assert_allclose(y, x, atol=10 * eps(dtype))


def ilu(L, D, U, dtype) -> si.ILUResult:
    L, U = (sparse.csr_matrix(np.array(T, dtype=dtype)) for T in (L, U))
    return si.ILUResult(L, np.array(D, dtype=dtype), U)


@pytest.mark.parametrize("dtype", DTYPES)
def test_solves_near_the_ends_of_the_range(device, dense_rows, dtype):
    """Neither D b nor D U nor a product with an inverse overflows where the solution does not."""
    limit = np.finfo(dtype)
    h, c = 2.**(limit.maxexp - 1), 2.**(limit.maxexp // 2 + 10)
    zero = np.zeros((3, 3))
    chain = np.array([[0, 0, 0], [1, 0, 0], [0, 5, 0]])
    cases = [
        (zero, [4, 1, 1], [[0, 1, 0], [0, 0, 0], [0, 0, 0]], [h, h, 1], [0, h, 1]),
        (zero, [c, 1, 1], [[0, c, 0], [0, 0, 0], [0, 0, 0]], [1, 0, 0], [c, 0, 0]),
        (zero, [1, c, 1], [[0, c, 0], [0, 0, 0], [0, 0, 0]], [0, c**-2, 0], [-1, 1 / c, 0]),
        (zero, [1, 1 / c, 1], [[0, 1 / c, 0], [0, 0, 0], [0, 0, 0]], [1 / c, h, 0], [1 / c - h / c / c, h / c, 0]),
        (zero, [.95, 1, 1], zero, [.9 * float(limit.max), 0, 0], [.855 * float(limit.max), 0, 0]),
        (chain, [1, 1, 1], zero, [h, h, 0], [h, 0, 0]),
        (zero, [1, 1, 1], chain[::-1, ::-1], [0, h, h], [0, 0, h]),
    ]
    if device == "mps":
        del cases[2]    # b is subnormal, which an Apple GPU takes as zero
    for L, D, U, b, x in cases:
        F = ilu(L, D, U, dtype)
        M = _prepare.prepare(F, device)
        rhs = np.array(b, dtype=dtype)
        for r, expected in ((rhs, np.array(x)), (np.stack((rhs, rhs), 1), np.stack((x, x), 1))):
            np.testing.assert_allclose(F.solve(r), expected, rtol=10 * eps(dtype))
            y = M.solve(torch.from_numpy(r).to(M.device)).cpu().numpy()
            np.testing.assert_allclose(y, expected, rtol=10 * eps(dtype))


def test_columns_of_different_sizes(device, dense_rows):
    """A huge column takes no digits from a tiny one. CUDA products drop subnormal numbers."""
    A = fd3d(50).astype(np.float32)
    r = rhs(50)
    small = 1e-30 if device == "mps" else 1e-35    # smaller terms are zero on an Apple GPU
    b = np.stack((r * 1e37, r * small), 1).astype(np.float32)
    x = build(sip.ilu0, A, device).solve(torch.from_numpy(b).to(device)).cpu().numpy()
    np.testing.assert_allclose(x, si.ilu0(A).solve(b), rtol=1e-4)


def test_duplicate_entries_in_factors(device, real, dense_rows):
    L = sparse.csr_matrix((np.array([.25, .25], real), np.array([0, 0]), np.array([0, 0, 2])), shape=(2, 2))
    F = si.ILUResult(L, np.ones(2, real), sparse.csr_matrix((2, 2), dtype=real))
    M = _prepare.prepare(F, device)
    x = M.solve(torch.ones(2, device=M.device))
    np.testing.assert_array_equal(x.cpu().numpy(), [1, .5])
    assert L.nnz == 2


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_duplicates_in_single_factors(device, double, dense_rows, dtype):
    """The sum of the duplicates is not rounded before a solve in double precision."""
    L = sparse.csr_matrix((np.array([1e8, 1, -1e8, 1e8, 1], dtype), [0, 0, 0, 1, 1], [0, 0, 3, 5]), shape=(3, 3))
    F = si.ILUResult(L, np.ones(3, dtype), sparse.csr_matrix((3, 3), dtype=dtype))
    M = _prepare.prepare(F, device)
    assert M.dtype == dtype
    b = np.array([1., 3., 0.])
    np.testing.assert_array_equal(M.solve(torch.from_numpy(b).to(device)).cpu().numpy(), F.solve(b))
    single = torch.ones(3, dtype=torch.float32, device=device)
    assert M.solve(single).dtype == _csr.TORCH_DTYPES[np.dtype(dtype)]


def test_inverse_with_exact_zeros(device):
    """The entries of an inverse can cancel. Its products are then more accurate than substitution."""
    n = 21
    s = 8. ** np.arange(n)
    s[-1] = 3 * s[-2] / 1024
    L = sparse.csr_matrix(np.tril(s[:, None] / s, -1), dtype=np.float32)
    F = si.ILUResult(L, np.ones(n, np.float32), sparse.csr_matrix((n, n), dtype=np.float32))
    b = rhs(n, 3, np.float32)
    expected = b.copy()
    expected[1:] -= L.diagonal(-1)[:, None] * b[:-1]
    x = _prepare.prepare(F, device).solve(torch.from_numpy(b).to(device)).cpu().numpy()
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-5)


class Halved(si.ILUResult):
    def solve(self, b):
        return np.asarray(b) / 2


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_factors_of_both_backends_move(device, double, backend):
    A = fd3d(8, 8)
    schur = si.ilut(A, nB=40, backend=backend)
    factors: list[Any] = [
        si.GeMSLR(A, backend=backend), si.GeMSLR(A, backend=backend, rank_k=0),
        si.arms(A, 2, variant="armsc", backend=backend, last="ilut"),
        si.arms(A, 2, variant="armsc", backend=backend),
        schur.with_schur_solver(si.ilut(schur.S, backend=backend)),
        schur.with_schur_solver(si.GeMSLR(schur.S, backend=backend).solve),
    ]
    b = rhs(64, 2)
    for F in factors:
        x = _prepare.prepare(F, device).solve(torch.from_numpy(b).to(device)).cpu().numpy()
        np.testing.assert_allclose(x, F.solve(b), rtol=0, atol=1e-13 * np.abs(x).max())
    own = Halved(schur.S, np.ones(24), sparse.csr_matrix((24, 24)), backend="python")
    for solver in (lambda x: x, own, own.solve):
        with pytest.raises(TypeError, match="Python function"):
            _prepare.prepare(schur.with_schur_solver(solver), device)
    with pytest.raises(TypeError, match="Halved is a Python function"):
        _prepare.prepare(own, device)


def doubled(solve):
    """A decorated solve, which has the name and the module of the original."""
    @functools.wraps(solve)
    def wrapper(*args):
        return 2 * solve(*args)

    return wrapper


def derived(cls):
    return type("Doubled", (cls,), {"solve": doubled(cls.solve)})


@pytest.mark.parametrize("backend", ["cpp", "python"])
def test_solves_replaced_by_the_user_do_not_move(device, double, backend):
    """The copy on the device would silently go back to the solve of the package."""
    A = fd3d(8, 8)
    F = si.ilut(A, backend=backend)
    schur = si.ilut(A, nB=40, backend=backend)
    inner = si.ilut(schur.S, backend="cpp")
    inner.__class__ = derived(si.ILUResult)
    G: Any = si.GeMSLR(A, backend=backend)
    C: Any = si.arms(A, 2, backend=backend)
    D: Any = si.arms(dominant(64), 2, variant="armsc", backend=backend)
    replaced: list[Any] = [derived(sip.GeMSLR)(A), derived(sip.Prepared)(F), schur.with_schur_solver(inner)]
    cases: list[tuple[Any, Any, str]] = [(M, M, "solve") for M in (
        si.ilu0(A, backend=backend), si.ilutp(A, backend=backend), si.fsai0(A, backend=backend),
        si.GeMSLR(A, backend=backend), si.arms(A, 2, backend=backend), sip.ilu0(A),
        sip.prepare(F, readonly=False), schur.with_schur_solver(si.ilut(schur.S)))]
    cases += [(G, G.levels[0]["ilu_B"], "solve"), (G, G.levels[-1]["ilu_C"], "solve"),
              (C, C.levels[0]._fac, "usolve"), (C, C.last._fac, "lsolve"), (D, D.last, "solve"),
              (D, D.levels[0].upper, "solve"), (schur.with_schur_solver(np.eye(24)), schur, "_forward")]
    other = si.ilut(3 * A)
    for M, part, name in cases:
        solve = getattr(part, name)
        for new in (doubled(solve), functools.partial(solve), lambda b: 2 * solve(b),
                    getattr(copy.copy(part), name), other.solve):
            assert _prepare.prepare(M, device).n == 64
            setattr(part, name, new)
            with pytest.raises(TypeError, match="Python function|was replaced"):
                _prepare.prepare(M, device)
            delattr(part, name)
    for M in replaced:
        with pytest.raises(TypeError, match="Python function"):
            _prepare.prepare(M, device)


def test_plans_refuse_a_replaced_solve():
    F: Any = si.ilu0(fd3d(8, 8))
    plan = sip.prepare(F)
    x = plan.solve(np.ones(64))
    F.solve = doubled(F.solve)
    with pytest.raises(TypeError, match="was replaced"):
        sip.prepare(F)
    # The plan was made before and does not use F.solve.
    y = _prepare.prepare(plan, "cpu").solve(torch.ones(64, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(y, x, rtol=1e-13)


class Twice(sip.SpMV):
    def __matmul__(self, x):
        return 2 * super().__matmul__(x)


class TwiceCalled(sip.SpMV):
    @functools.wraps(sip.SpMV.__call__)
    def __call__(self, x):
        return 2 * super().__call__(x)


@pytest.mark.parametrize("cls", [Twice, TwiceCalled])
def test_solvers_call_the_product_of_a_derived_class(cls):
    A = fd3d(8, 8)
    b = rhs(64, 2)
    for solver in (si.pcg, si.fgmres):
        for B in (b, b[:, 0]):
            x, info = solver(cls(A), B, tol=1e-10)
            assert not np.any(info)
            np.testing.assert_allclose(2 * (A @ x), B, atol=1e-7)
    np.testing.assert_allclose(si.planczos(cls(A), b[:, 0], m=5), 2 * si.planczos(A, b[:, 0], m=5), rtol=1e-10)
    np.testing.assert_allclose(si.planczos(A, b[:, 0], M=cls(A), m=5),
                               2 * si.planczos(A, b[:, 0], M=A, m=5), rtol=1e-10)


def test_factors_in_long_double(device):
    if np.dtype(np.longdouble) == np.float64:
        pytest.skip("long double is double here")
    A = sparse.csr_matrix(fd3d(6, 6), dtype=np.longdouble)
    schur = si.ilut(A, nB=20, backend="python")
    for F in (si.ilut(A, backend="python"), schur.with_schur_solver(si.ilut(schur.S, backend="python"))):
        with pytest.raises(TypeError, match="unsupported dtype"):
            _prepare.prepare(F, device)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_single_factors_solve_in_double(device, double, dense_rows, dtype):
    """A right-hand side in double precision gets the accuracy of the CPU."""
    A = dominant(300, dtype)
    b = rhs(300, 2)
    for F in (si.ilu0(A), si.ilut(A, 1e-3, 10), si.ilu0(A, nB=200)):
        x = _prepare.prepare(F, device).solve(torch.from_numpy(b).to(device)).cpu().numpy()
        np.testing.assert_allclose(x, F.solve(b), rtol=0, atol=1e-14 * np.abs(b).max())


def test_ilu0_narrow_levels(device, real, monkeypatch):
    """A chain has one row per level, which would take a round of kernels each."""
    monkeypatch.setattr(_ilu0, "_NARROW", NARROW)
    monkeypatch.setattr(_ilu0, "factor", None)
    n = 50000
    A = sparse.csr_matrix(fd3d(n) + sparse.eye(n), dtype=real)
    M = si.ilu0(GpuMatrix(A, device=device))
    assert isinstance(M, _ilu0.ILU0) and max(M.levels) < n / 10
    b = torch.ones(n, dtype=_csr.TORCH_DTYPES[np.dtype(real)], device=device)
    x = M.solve(b).cpu().numpy()
    np.testing.assert_allclose(A @ x, 1, rtol=max(1e-10, 100 * eps(real)))
    with pytest.raises(TypeError, match="not callable"):
        sip.ilu0(GpuMatrix(fd3d(50, 50, 4, dtype=real), device=device), ordering="multicolor")


@pytest.mark.parametrize("ordering", ["wavefront", "nd", "multicolor"])
@pytest.mark.parametrize("nB", [None, 7])
def test_first_replaced_row_of_any_order(device, real, both_setups, ordering, nB):
    d = np.ones(8)
    d[[1, 4]] = 0
    A = sparse.csr_matrix(sparse.diags([d, np.full(7, .5)], [0, 1]), dtype=real)
    with pytest.warns(RuntimeWarning, match="replaced 2 .* first in row 1"):
        M = sip.ilu0(GpuMatrix(A, device=device), nB, ordering=ordering)
    assert (M.n_pivot_replaced, M.first_pivot_replaced) == (2, 1)


@pytest.mark.parametrize("ordering", ["wavefront", "nd"])
def test_ilu0_default_order(device, real, ordering):
    """The default factors are those of the CPU, in the original order."""
    A = dominant(200, real)
    b = rhs(200, dtype=real)
    G: Any = GpuMatrix(A, device=device)
    x = sip.ilu0(G, ordering=ordering).solve(torch.from_numpy(b).to(device)).cpu().numpy()
    same = np.allclose(x, si.ilu0(A).solve(b), rtol=1e4 * eps(real))
    assert same == (ordering == "wavefront")
    if same:
        solves: Any = (si.ilu0(G), sip.ilu0(G))
        for M in solves:
            y = M.solve(torch.from_numpy(b).to(device)).cpu().numpy()
            np.testing.assert_allclose(y, x, rtol=1e4 * eps(real))


def test_levels():
    A = sparse.tril(random_matrix(300, density=.01), -1).tocsr()
    for B, lower in ((A, True), (A.T.tocsr(), False)):
        level = _trisolve.levels(B.indptr, B.indices, lower)
        for i in range(300):
            needs = B.indices[B.indptr[i]:B.indptr[i + 1]]
            assert level[i] == (level[needs].max() + 1 if len(needs) else 0)
    assert _trisolve._merge([0, 5, 6, 7, 300, 301], 100) == [(0, 7, True), (7, 300, False),
                                                           (300, 301, False)]


def test_inverse_with_large_entries(device, real):
    """Only blocks with moderate inverses are solved by a product with the inverse."""
    A = growing(60, 1e10).tolil()
    A[41:, 40] = 0
    for i in range(41, 60):
        A[i, i - 1] = -.5
    L = _csr.Csr.from_scipy(sparse.csr_matrix(sparse.tril(A, -1), dtype=real), _csr.torch_device(device))
    assert _trisolve._merge(list(range(61)), 40) == [(0, 40, True), (40, 60, True)]
    b = rhs(60, dtype=real)
    b[:40] = 0
    for rows in (256, 40):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_trisolve, "_DENSE_ROWS", rows)
            T = _trisolve.Triangle(L, np.arange(61))
        assert [b.last for b in T.blocks if b.dense] == ([60] if rows == 40 else [])
        assert len(T.blocks) == (41 if rows == 40 else 60)
        x = torch.from_numpy(b.copy()).to(L.val.device)
        T.solve_(x)
        F = si.ILUResult(L.to_scipy(), np.ones(60, real), sparse.csr_matrix((60, 60), dtype=real))
        np.testing.assert_allclose(x.cpu().numpy(), F.solve(b), rtol=500 * eps(real))


# Factors from the CPU

def two_level(M: Any, solver):
    return M.with_schur_solver(solver(M.S))


HOST = {
    "ilut": lambda A: si.ilut(A, 1e-2, 5),
    "ilut nd": lambda A: sip.ilut(A, 1e-2, 5, ordering="nd"),
    "ilut partial": lambda A: sip.ilut(A, 1e-2, 5, nB=60, ordering="multicolor"),
    "iluk": lambda A: sip.iluk(A, 1),
    "iluc": lambda A: si.iluc(A),
    "ilutp": lambda A: si.ilutp(A, permtol=1.),
    "arms": lambda A: si.arms(A, 3, bsize=10),
    "armsc": lambda A: sip.arms(A, 3, variant="armsc", tol_ind=.6, last="ilut"),
    "armsc superlu": lambda A: si.arms(A, 2, variant="armsc", tol_ind=.6),
    "gemslr": lambda A: si.GeMSLR(A, nlev=3, k=2, rank_k=4),
    "two level": lambda A: two_level(si.ilut(A, nB=70), si.ilut),
    "dense Schur solver": lambda A: two_level(si.iluk(A, 1, nB=100), lambda S: np.linalg.inv(S.toarray())),
}


@pytest.mark.parametrize("name", HOST)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_host_factors(device, dense_rows, name, dtype):
    A = dominant(160, dtype)
    M = HOST[name](A)
    if device == "mps" and (name.startswith("arms") or name == "gemslr"):
        with pytest.raises(TypeError, match="double precision|must be float32"):
            _prepare.prepare(M, device)
        return
    N: Any = _prepare.prepare(M, device)
    assert N.shape == A.shape and si.factor_nnz(N) == si.factor_nnz(M)
    reference = M if isinstance(M, sip.Prepared) else sip.prepare(M)
    assert N.dtype == reference.dtype
    compare(N, reference.solve, 160, 1e4 * eps(dtype), kinds=[dtype, np.complex128])


def test_host_fsai0(device, real):
    A = definite(80, real)
    N = _prepare.prepare(si.fsai0(A), device)
    compare(N, sip.fsai0(A).solve, 80, 1e4 * eps(real))


@pytest.mark.parametrize("A", [sparse.csr_matrix((0, 0)), sparse.csr_matrix([[4.]])])
def test_smallest_host_factors(device, real, A):
    A = A.astype(real)
    n = A.shape[0]
    for method in (si.ilut, si.iluk, si.iluc, si.ilutp, si.arms):
        if device == "mps" and method is si.arms:
            continue
        N = _prepare.prepare(method(A), device)
        for shape in ((n,), (n, 0), (n, 2)):
            b = torch.ones(shape, dtype=_csr.TORCH_DTYPES[np.dtype(real)], device=N.device)
            torch.testing.assert_close(N(b), b / 4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
def test_factor_on_the_cpu(device, dtype):
    """si.ilut and the others factor the CPU copy of a GPU matrix and return its solve."""
    A = dominant(120, dtype)
    G = GpuMatrix(A, device=device)
    block = SimpleNamespace(_matrix=A, device=G.device, tensors=True)
    b = torch.from_numpy(rhs(120, 2, dtype)).to(G.device)
    calls: list[Any] = [
        (si.ilut, dict(droptol=1e-3, lfil=6)), (si.iluk, dict(lfil=2)), (si.arms, dict(nlev=2)),
        (si.arms, dict(nlev=2, variant="armsc", tol_ind=.6, check_stability=False)),
        (sip.ilut, dict(ordering="nd")), (sip.iluk, dict(ordering="multicolor")), (sip.arms, {}),
    ]
    if device == "mps":
        calls = [call for call in calls if call[0] not in (si.arms, sip.arms)]
    for method, options in calls:
        expected = method(A, **options)(b.cpu().numpy())
        for matrix in (G, block):
            x: Any = method(matrix, **options)(b)
            assert x.device == G.device
            np.testing.assert_allclose(x.cpu().numpy(), expected, atol=1e3 * eps(dtype))
    M: Any = si.ilut(G, nB=50)
    w, g = M.eliminate(b)
    y = torch.linalg.solve(M.S.to_dense(), g)
    expected = two_level(si.ilut(A, nB=50), lambda S: np.linalg.inv(S.toarray())).solve(b.cpu().numpy())
    np.testing.assert_allclose(M.back_substitute(w, y).cpu().numpy(), expected, atol=1e4 * eps(dtype))
    with pytest.raises(TypeError, match="parallel.prepare"):
        si.iluc(G)
    with pytest.raises(TypeError, match="superlu: expected a matrix on the CPU, got one on"):
        si.superlu(G)
    with pytest.raises(TypeError, match="backend="):
        si.ilut(G, backend="cpp")
    for matrix in (A, G):
        for ordering in ("", False, "rcm"):
            with pytest.raises(ValueError, match="ordering must be"):
                sip.ilu0(matrix, ordering=ordering)


def test_full_fill_is_exact(device, real, dense_rows):
    A = dominant(150, real)
    G = GpuMatrix(A, device=device)
    b = torch.from_numpy(rhs(150, 3, real)).to(G.device)
    for M in (si.ilut(G, 0., 150), si.iluk(G, 150), sip.ilut(G, 0., 150, ordering="nd")):
        solve: Any = M.solve
        assert torch.linalg.norm(G @ solve(b) - b) <= 1e4 * eps(real) * torch.linalg.norm(b)


def test_deep_hierarchy(device, double):
    """More ARMS levels than Python allows nested calls."""
    n = 2500
    A = sparse.csr_matrix(sparse.eye(n) * 4 + sparse.eye(n, k=-1))
    M = si.arms(A, n, bsize=1, tol_dd=1.)
    assert M.nlev > 1000
    N = _prepare.prepare(M, device)
    b = rhs(n)
    np.testing.assert_allclose(N(torch.from_numpy(b).to(N.device)).cpu().numpy(), M(b), rtol=1e-12)


@pytest.mark.parametrize("method", [si.ilu0, si.ilut])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scaling_keeps_the_merged_blocks(device, method, dtype):
    """Scaling A symmetrically by powers of 2 changes neither the steps nor the accuracy."""
    n = 300
    A = fd3d(n)
    d = 2.**np.linspace(-20, 20, n).round()
    S = sparse.diags(d)
    F, G = (method(sparse.csr_matrix(B, dtype=dtype)) for B in (A, S @ A @ S))
    solves: Any = [_prepare.prepare(P, device) for P in (F, G)]
    M, N = solves
    assert N.levels == M.levels and max(N.levels) < 5
    b = rhs(n, dtype=dtype)
    b = (b * d).astype(dtype)
    x = N.solve(torch.from_numpy(b).to(N.device))
    expected = G.solve(b)
    np.testing.assert_allclose(x.cpu().numpy() * d, expected * d, rtol=0,
                               atol=1e2 * eps(dtype) * np.abs(expected * d).max())


def test_parts_of_different_dtypes(device, double):
    A = dominant(60, np.complex128)
    F = si.ilu0(A)
    L, D, U = F.L, np.abs(F._diagonal()), F.U
    b = rhs(60)
    for host in (si.ILUResult(L, D, U), si.ILUResult(L.real, D.astype(np.float32), U),
                 si.ILUResult(L.real, D.astype(np.float32), U.real)):
        M = _prepare.prepare(host, device)
        assert M.dtype == host.dtype
        x = M.solve(torch.from_numpy(b).to(M.device)).cpu().numpy()
        np.testing.assert_allclose(x, host.solve(b), rtol=1e-12)


def test_plan_keeps_its_snapshot(device, real):
    """Changes to the factors after sip.prepare(..., readonly=False) reach neither solve."""
    A = dominant(40, real)
    b = rhs(40, dtype=real)
    for F in (si.ilu0(A), si.ilutp(A), si.ilut(A, nB=20)):
        P = sip.prepare(F, readonly=False)
        x = P.solve(b)
        F.D[:] = 7
        F.L.data[:] = 7
        for M in (P, _prepare.prepare(P, device)):
            y: Any = M.solve(torch.from_numpy(b).to(M.device) if M is not P else b)
            np.testing.assert_allclose(y if M is P else y.cpu().numpy(), x, rtol=1e4 * eps(real))


def test_separate_coupling_blocks(device, real):
    """E and F given to an ILUResult are the ones that a Schur complement solve uses."""
    A = dominant(50, real)
    F = si.ilu0(A, nB=30)
    host = si.ILUResult(F.L, F.D, F.U, 2 * F.E, 3 * F.F, F.S, 50, 30)  # type: ignore[operator]
    b = rhs(50, dtype=real)
    M: Any = _prepare.prepare(host, device)
    w, g = M.eliminate(torch.from_numpy(b).to(M.device))
    x = M.back_substitute(w, g).cpu().numpy()
    expected = two_level(host, lambda S: np.eye(20, dtype=real)).solve(b)
    np.testing.assert_allclose(x, expected, rtol=1e4 * eps(real))


def test_autocast_changes_nothing(device, dense_rows):
    """Autocast would run products of float32 matrices in half precision."""
    A = definite(200, np.float32)
    G: Any = GpuMatrix(A, device=device)
    b = torch.from_numpy(rhs(200, dtype=np.float32)).to(G.device)
    host: list[Any] = [si.ilut(A), si.ilu0(A, nB=120)]
    if device != "mps":
        host = [si.arms(A, 2), si.GeMSLR(A, nlev=2, k=2, rank_k=4), *host]

    def results():
        solves: list[Any] = [G, si.fsai0(G), si.ilu0(G), *(_prepare.prepare(M, device) for M in host)]
        return [M(b) for M in solves] + list(solves[-1].eliminate(b))

    expected = results()
    with torch.autocast(G.device.type, dtype=torch.bfloat16):
        seen = results()
    for x, y in zip(expected, seen):
        torch.testing.assert_close(x, y)


def test_plans_are_stored_when_finished(device, double, monkeypatch):
    """Other threads can take a stored plan at once, so the device must be done with it."""
    M = build(si.ilu0, dominant(50, np.float32), device)
    seen = []
    monkeypatch.setattr(_trisolve, "settle", lambda _: seen.append(torch.float64 in M._L._plans))
    M._L._plan(torch.float64)
    assert seen == [False] and torch.float64 in M._L._plans


def test_prepare_inputs(device, real):
    A = dominant(30, real)
    M = si.ilut(A, nB=10)
    with pytest.raises(TypeError, match="Python function"):
        _prepare.prepare(M.with_schur_solver(lambda b: b), device)
    with pytest.raises(TypeError, match="native solve"):
        _prepare.prepare(A, device)
    assert isinstance(sip.prepare(M, device="cpu"), sip.Prepared)
    if device != "cpu":
        N: Any = sip.prepare(M, device=device)
        assert N.device.type == device


# Use in a solver

@pytest.mark.parametrize("name", ["fsai0", "ilu0"])
def test_iteration_counts(device, real, name):
    """CG with the device solves takes as many steps as with the CPU ones."""
    A = fd3d(16, 15, 14, dtype=real)
    b = rhs(A.shape[0], dtype=real)
    G = GpuMatrix(A, device=device)
    M = getattr(si, name)(G)
    reference = sip.fsai0(A) if name == "fsai0" else sip.ilu0(A)
    steps: list[float] = []
    tol = 1e-5 if device == "mps" else 1e-8
    si.pcg(A, b, M=reference, tol=tol, callback=steps.append)
    x, count = conjugate_gradients(G, M, torch.from_numpy(b).to(G.device), tol)
    assert abs(count - len(steps)) <= 1
    assert np.linalg.norm(A @ x.cpu().numpy() - b) <= 1.1 * tol * np.linalg.norm(b)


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


# Memory layouts, threads and streams

def assert_near(x, y):
    tol = 1e-3 if x.dtype in (torch.float32, torch.complex64) else 1e-9
    torch.testing.assert_close(x, y, rtol=0, atol=tol * float(y.abs().max()))


def operators(device) -> dict[str, Any]:
    """One operator of each kind in single precision, each built by a call."""
    A = fd3d(16, 16, 16, dtype=np.float32)
    G: Any = GpuMatrix(A, device=device)
    chain: Any = GpuMatrix(fd3d(3000, shift=-.1, dtype=np.float32), device=device)
    return {"product": lambda: GpuMatrix(A, device=device), "fsai0": lambda: si.fsai0(G),
            "ilu0": lambda: si.ilu0(G), "dense blocks": lambda: si.ilu0(chain),
            "partial": lambda: si.ilu0(G, nB=2048), "ilut": lambda: si.ilut(G, 1e-2, 5),
            "arms": lambda: si.arms(G, 2)}


OPERATORS = ["product", "fsai0", "ilu0", "dense blocks", "partial", "ilut", "arms"]


@pytest.mark.parametrize("name", OPERATORS)
def test_layouts_of_vectors(device, name):
    if device == "mps" and name == "arms":
        pytest.skip("ARMS solves in double precision")
    M = operators(device)[name]()
    n = M.shape[0]
    B = torch.from_numpy(rhs(n, 3, np.complex64 if device == "mps" else np.complex128)).to(device)
    R = B.real.clone()
    for x in (R.t().contiguous().t(), R[:, :1].expand(n, 3), R[:, 1], B.real, B.conj(), B.conj().imag):
        plain = x.resolve_conj().resolve_neg().contiguous().clone()
        assert_near(M(x), M(plain))
        assert torch.equal(x.resolve_conj().resolve_neg(), plain)


@pytest.mark.parametrize("name", OPERATORS)
def test_threads_share_an_operator(device, double, name):
    """The first solves in double precision build the same arrays, on a card each on its own stream."""
    make = operators(device)[name]
    b = torch.from_numpy(rhs(make().shape[0])).to(device)
    expected = make()(b)

    def work(M, start):
        with torch.cuda.stream(torch.cuda.Stream()) if device == "cuda" else nullcontext():
            start.wait(60)
            x = M(b)
            if device == "cuda":
                torch.cuda.current_stream().synchronize()
        return x

    with ThreadPoolExecutor(4) as pool:
        for _ in range(5):
            M, start = make(), threading.Barrier(4)
            for x in [pool.submit(work, M, start) for _ in range(4)]:
                assert_near(x.result(), expected)


def keep_busy():
    """Delay the later work of the current stream by some tens of milliseconds."""
    x = torch.ones(3000, 3000, device="cuda")
    for _ in range(20):
        x = x @ x / 3000


@no_gpu
@pytest.mark.parametrize("name", OPERATORS)
def test_streams(name):
    """An operator built, or first used in double precision, on one stream serves any other."""
    make = operators("cuda")[name]
    b = torch.from_numpy(rhs(make().shape[0])).to("cuda")
    expected = make()(b)
    for first_use in (False, True) * 3:
        M = make() if first_use else None
        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream()):
            keep_busy()
            if M is None:
                M = make()
            else:
                M(b)
        assert_near(M(b), expected)
        torch.cuda.synchronize()


@no_gpu
def test_streams_at_once():
    """Solves on three streams do not share work arrays, though memory is reused all the time."""
    solvers = [make() for make in operators("cuda").values()]
    streams = [torch.cuda.Stream() for _ in range(3)]
    inputs = [[torch.from_numpy(rhs(M.shape[0], 2, seed=i)).to("cuda") for i in range(3)] for M in solvers]
    expected = [[M(b) for b in row] for M, row in zip(solvers, inputs)]
    torch.cuda.synchronize()
    for _ in range(20):
        seen = []
        for M, row in zip(solvers, inputs):
            for stream, b in zip(streams, row):
                with torch.cuda.stream(stream):
                    seen.append(M(b))
                    torch.full_like(b, 1e9)
        torch.cuda.synchronize()
        for x, y in zip(seen, [y for row in expected for y in row]):
            assert_near(x, y)


@no_gpu
def test_memory_is_released():
    def use():
        for make in operators("cuda").values():
            M = make()
            M(torch.ones(M.shape[0], dtype=torch.complex128, device="cuda"))
        del M
        gc.collect()
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated()

    use()
    before = use()
    for _ in range(4):
        after = use()
    assert after <= before


@no_gpu
@pytest.mark.parametrize("name", OPERATORS)
def test_nothing_returns_to_the_host(name):
    M = operators("cuda")[name]()
    n = M.shape[0]
    for b in (rhs(n, dtype=np.float32), rhs(n), rhs(n, 3), rhs(n, 3, np.complex64)):
        b = torch.from_numpy(b).to("cuda")
        x = M(b)
        torch.cuda.set_sync_debug_mode("error")
        try:
            y = M(b)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert_near(x, y)
    assert _csr.torch_device("cuda").index is not None


# Single precision preconditioners in double precision solvers

@pytest.mark.parametrize("method", [si.ilu0, si.ilut, si.fsai0])
def test_mixed(device, method):
    """b can be an array, a tensor on the CPU or a tensor on the device of M."""
    A = definite(150, np.float32)
    F, M = method(A), method(GpuMatrix(A, device=device))
    P = si.mixed(M)
    assert P.dtype == np.float32 and P.shape == (150, 150) and P.device is None and not P.tensors
    plan = sip.prepare(F)
    for kind in (np.float32, np.float64, np.complex64, np.complex128):
        for k in (None, 0, 1, 3):
            b = rhs(150, k, kind)
            before = b.copy()
            x = P.solve(b)
            assert isinstance(x, np.ndarray) and x.dtype == b.dtype and x.shape == b.shape
            size = eps(np.float32) * np.abs(x).max(initial=0)
            np.testing.assert_allclose(x, plan.solve(b), rtol=0, atol=1e4 * size)
            tensors: list[Any] = [P(torch.from_numpy(b))]
            assert tensors[0].device.type == "cpu"
            if device != "mps" or eps(kind) > 1e-10:
                tensors.append(P(torch.from_numpy(b).to(M.device)))
                assert tensors[1].device == M.device
            for y in tensors:
                y = y.cpu().numpy()
                assert y.dtype == x.dtype and y.shape == x.shape
                np.testing.assert_allclose(y, x, rtol=0, atol=1e3 * size)
            np.testing.assert_array_equal(b, before)


def test_mixed_sizes_on_the_device(device):
    """Columns of very different sizes keep their accuracy, also where single precision ends."""
    A = dominant(100, np.float32)
    M = build(si.ilu0, A, device)
    P = si.mixed(M)
    b = rhs(100, 4)
    expected = si.ilu0(A).solve(b)
    for scale in ([1e30, 0, 1e-30, 1.], [2.**126, 1, 2.**-100, 0], [1e300, 0, 1e-300, 1.], [1e-310, 1, 1, 0]):
        v = b * scale
        inputs: list[Any] = [v, torch.from_numpy(v)]
        if device != "mps":
            inputs.append(torch.from_numpy(v).to(M.device))
        if all(c == 0 or 1e-37 < c < 1e38 for c in scale):
            inputs.append(torch.from_numpy(v.astype(np.float32)).to(M.device))
        for r in inputs:
            x: Any = P.solve(r)
            x = np.asarray(x if isinstance(x, np.ndarray) else x.cpu().numpy(), np.float64)
            for j, c in enumerate(scale):
                size = np.abs(expected[:, j]).max()
                np.testing.assert_allclose(x[:, j] / (c or 1), expected[:, j] * (c != 0), rtol=0,
                                           atol=1e2 * eps(np.float32) * size)


def test_mixed_tensors(device):
    A = dominant(80, np.float32)
    M = build(si.ilu0, A, device)
    P = si.mixed(M)
    b = torch.from_numpy(rhs(80, 6, np.float32)).to(M.device)
    x = P(b)
    torch.testing.assert_close(P(b[:, ::2]), x[:, ::2])
    torch.testing.assert_close(P(b.T.contiguous().T), x)
    z = torch.view_as_complex(b.reshape(80, 3, 2).contiguous())
    torch.testing.assert_close(P(z.conj()), P(z).conj().resolve_conj())
    half = b.to(torch.float16)
    assert P(half).dtype == torch.float16
    torch.testing.assert_close(P(half).to(torch.float32), P(half.to(torch.float32)), rtol=1e-2, atol=1e-3)
    assert P((10 * b).to(torch.int16)).dtype == torch.float32
    for bad, error in ((torch.ones(79, device=M.device), "b must have shape"),
                       (torch.ones(80, device="meta"), "b must be on the CPU"),
                       (b.clone().requires_grad_(), "autograd")):
        with pytest.raises(ValueError, match=error):
            P(bad)
    with pytest.raises(TypeError, match="dense"):
        P(torch.eye(80, device=M.device).to_sparse_coo())
    host = si.mixed(si.ilu0(A))
    torch.testing.assert_close(host(b.cpu()), x.cpu())
    if device != "cpu":
        with pytest.raises(ValueError, match="b must be on the CPU, got a tensor on"):
            host(b)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_mixed_complex_factors(device, dtype):
    A = dominant(90, dtype)
    M = build(si.ilu0, A, device)
    for b in (rhs(90, 2), rhs(90, 2, np.complex128), rhs(90, dtype=np.float32)):
        expected = si.ilu0(A).solve(b)
        P = si.mixed(M)
        for x in (P.solve(b), P.solve(torch.from_numpy(b).to(M.device)).cpu().numpy()):
            assert x.dtype == np.result_type(b.dtype, np.complex64)
            np.testing.assert_allclose(x, expected, rtol=0, atol=1e3 * eps(np.float32))


@pytest.mark.parametrize("solver,name,tol", [("fgmres", "ilu0", 1e-10), ("fgmres", "ilut", 1e-10),
                                             ("pcg", "fsai0", 1e-12)])
def test_mixed_step_counts(device, solver, name, tol):
    """With a backend given, the solver runs on the CPU, whatever the device of M."""
    A = fd3d(14, 13, 12)
    b = rhs(A.shape[0])
    method, solve = getattr(si, name), getattr(si, solver)
    counts = []
    for M in (method(A), si.mixed(method(GpuMatrix(A.astype(np.float32), device=device)))):
        steps: list[float] = []
        x, info = solve(A, b, M=M, tol=tol, callback=steps.append, backend="cpp")
        assert info == 0 and np.linalg.norm(A @ x - b) <= 1.01 * tol * np.linalg.norm(b)
        counts.append(len(steps))
    assert abs(counts[0] - counts[1]) <= 1


# Apple GPUs

@no_mps
def test_mps_takes_only_float32():
    A = dominant(40)
    for dtype in (np.float64, np.complex64, np.complex128, np.int64):
        with pytest.raises(TypeError, match="must be float32 on an Apple GPU"):
            sip.SpMV((10 * A).astype(dtype), device="mps")
    G = sip.SpMV(A.astype(np.float32), device="mps")
    with pytest.raises(TypeError, match="float32.*mixed"):
        si.ilu0(G, dtype=np.float64)
    two_level = si.ilut(A.astype(np.float32), nB=20).with_schur_solver(np.eye(20))
    for F in (si.ilut(A), si.fsai0(definite(40)), two_level):
        with pytest.raises(TypeError, match="must be float32"):
            sip.prepare(F, device="mps")
    with pytest.raises(TypeError, match="ARMS"):
        sip.prepare(si.arms(A.astype(np.float32)), device="mps")
    B = A.astype(np.float32)
    with pytest.raises(TypeError, match="rank_k=0"):
        sip.prepare(si.GeMSLR(B, k=2, rank_k=4), device="mps")
    assert sip.prepare(si.GeMSLR(B, k=2, rank_k=0), device="mps").dtype == np.float32
    M: Any = si.ilu0(G, nB=30)
    for op in (G, M, M.eliminate):
        for kind in (torch.float64, torch.complex128):
            with pytest.raises(TypeError, match="mixed"):
                op(torch.ones(40, dtype=kind))


@no_mps
def test_mps_device():
    A = fd3d(5, dtype=np.float32)
    G = sip.SpMV(A, device="mps")
    assert isinstance(G, GpuMatrix) and G.device == torch.ones(1, device="mps").device
    assert sip.SpMV(G).device == G.device
    with pytest.raises(ValueError, match="does not exist"):
        sip.SpMV(A, device="mps:1")


@pytest.mark.parametrize("built,reason", [(True, "no usable Apple GPU"), (False, "PyTorch for macOS")])
def test_mps_is_missing(monkeypatch, built, reason):
    monkeypatch.setattr(torch.backends.mps, "is_built", lambda: built)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    A = fd3d(5, dtype=np.float32)
    for move in (sip.SpMV, lambda A, device: sip.prepare(si.ilu0(A), device=device)):
        with pytest.raises(RuntimeError, match=reason):
            move(A, device="mps")


@no_mps
@pytest.mark.parametrize("limit", [2, 3, 1024])
def test_mps_long_rows(monkeypatch, limit):
    """Long rows are cut into parts, also repeatedly, and rows can be empty."""
    monkeypatch.setattr(_metal, "_LONG_ROW", limit)
    n = 4000 if limit == 1024 else 60
    A = (random_matrix(n, density=2 / n) + 4 * sparse.eye(n)).tolil()
    A[n // 2] = A[:, n // 3] = .01
    A[n // 2, n // 2] = 5
    A = sparse.csr_matrix(A, dtype=np.float32)
    P = sparse.vstack([sparse.csr_matrix((3, n)), A, sparse.csr_matrix((2, n))]).tocsr().astype(np.float32)
    kinds = [np.float32, np.complex64]
    compare(GpuMatrix(P, device="mps"), lambda b: P @ b, n, 40 * eps(np.float32), kinds)
    for rows in (0, 256):
        monkeypatch.setattr(_trisolve, "_DENSE_ROWS", rows)
        for nB in (n, n // 2 + 5):
            F = si.ilu0(A, nB=nB)
            compare(sip.prepare(F, device="mps"), sip.prepare(F).solve, n, 1e3 * eps(np.float32), kinds)
