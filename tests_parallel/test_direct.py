"""Direct solvers in schurilu.gpu, on CPU tensors. cuDSS is replaced by fake_cudss."""
import functools
import gc
import sys
import warnings
from typing import Any

import fake_cudss
import numpy as np
import pytest
import torch
from pivot_cases import NAMES, backward_error, pivot_case
from scipy import sparse
from scipy.optimize import linear_sum_assignment

import schurilu as si
import schurilu.parallel as sip
from schurilu import _core
from schurilu import backend as _backend
from schurilu.gpu import _cudss, _dense, _direct, _gemslr
from schurilu.utils import fd3d

CPU = torch.device("cpu")
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
exact_lu = functools.partial(si.superlu, droptol=0)


def matrix(n, dtype=np.float64, seed=0):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=min(1, 6 / max(n, 1)), random_state=rng, format="csr")
    if np.dtype(dtype).kind == "c":
        A = A + 1j * sparse.random(n, n, density=min(1, 3 / max(n, 1)), random_state=rng)
    return sparse.csr_matrix(A + sparse.diags(rng.uniform(3, 5, n), shape=(n, n)), dtype=dtype)


def rhs(n, k=None, dtype=np.float64, seed=1):
    rng = np.random.default_rng(seed)
    shape = n if k is None else (n, k)
    b = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        b = b + 1j * rng.standard_normal(shape)
    return b.astype(dtype)


def tolerance(dtype):
    return 2e4 * np.finfo(dtype).eps


def fake(A, nB=None, check_stability=True):
    A, _ = _direct.unwrap(A, None)
    A = _direct.csr_tensor(A, CPU)
    return _cudss.CuDSSResult(fake_cudss, A, A.shape[0] if nB is None else nB, check_stability)


@pytest.fixture
def cpu_as_gpu(monkeypatch):
    """Let device="cuda" name the CPU and replace cuDSS."""
    for module in (_direct, _dense, _cudss):
        monkeypatch.setattr(module, "torch_device", lambda device: CPU)
    monkeypatch.setattr(_gemslr, "cudss", fake)


SOLVERS = {"dense": lambda A: _dense.dense_lu(A), "cudss": fake}


@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [0, 1, 2, 30])
def test_exact_solve(name, dtype, n):
    A = matrix(n, dtype)
    M = SOLVERS[name](A)
    assert M.shape == A.shape and M.dtype == A.dtype and M.device == CPU
    for k in (None, 0, 1, 3):
        for kind in {np.dtype(dtype), np.dtype(np.float64), np.dtype(np.complex64)}:
            b = rhs(n, k, kind)
            x = M.solve(torch.from_numpy(b))
            assert isinstance(x, torch.Tensor) and x.shape == b.shape
            assert x.numpy().dtype == np.result_type(A.dtype, kind)
            np.testing.assert_allclose(A @ x.numpy(), b, atol=tolerance(np.result_type(
                np.complex64 if np.finfo(dtype).bits == 32 else dtype, 0)))
            y = M(b)
            assert isinstance(y, np.ndarray)
            np.testing.assert_array_equal(y, x.numpy())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nB", [0, 1, 17, 39, 40])
def test_partial_factorization(dtype, nB):
    n = 40
    A = matrix(n, dtype)
    D = A.toarray().astype(np.result_type(dtype, np.float64))
    B, F, E, C = D[:nB, :nB], D[:nB, nB:], D[nB:, :nB], D[nB:, nB:]
    M = fake(A, nB)
    tol = tolerance(dtype)
    b = rhs(n, 3, dtype)
    if nB == n:
        assert M.S is None
        with pytest.raises(ValueError, match="partial"):
            M.eliminate(b)
        return
    S = C - E @ np.linalg.solve(B, F)
    assert M.S.layout == torch.sparse_csr and M.S.shape == S.shape
    np.testing.assert_allclose(M.S.to_dense().numpy(), S, atol=tol)
    inner = np.linalg.solve(B, b[:nB])
    np.testing.assert_allclose(M.solve(b), np.vstack((inner, b[nB:])), atol=tol)
    for right in (b, b[:, 0], torch.from_numpy(b), b[:, :0]):
        w, g = M.eliminate(right)
        k = np.asarray(right)[0].size
        dense = np.asarray(right).reshape(n, k)
        np.testing.assert_allclose(np.asarray(g).reshape(n - nB, k),
                                   dense[nB:] - E @ np.linalg.solve(B, dense[:nB]), atol=tol)
        y = 2 * g
        x = M.back_substitute(w, y)
        assert type(x) is type(right) and x.shape == right.shape
        y = np.asarray(y).reshape(n - nB, k)
        expected = np.vstack((np.linalg.solve(B, dense[:nB] - F @ y), y))
        np.testing.assert_allclose(np.asarray(x).reshape(n, k), expected, atol=tol)
    exact = M.with_schur_solver(_dense.dense_lu(M.S))
    np.testing.assert_allclose(A @ exact.solve(b), b, atol=10 * tol)


def test_partial_factorization_with_complex_rhs():
    A, nB = matrix(30), 20
    M = fake(A, nB)
    b = rhs(30, 2, np.complex128)
    x = M.with_schur_solver(_dense.dense_lu(M.S)).solve(torch.from_numpy(b))
    np.testing.assert_allclose(A @ x.numpy(), b, atol=1e-11)
    w, g = M.eliminate(b)
    with pytest.raises(ValueError, match="real or complex"):
        M.back_substitute(w, g.real)
    with pytest.raises(ValueError, match="columns"):
        M.back_substitute(w, g[:, :1])


@pytest.mark.parametrize("scale", [1e-290, 1e-20, 1e20, 1e300])
def test_partial_factorization_ignores_the_scale(scale):
    """cuDSS compares pivots with an absolute threshold and does not scale in Schur mode."""
    A = matrix(40)
    rows = np.logspace(-12, 12, 40) if 1e-250 < scale < 1e250 else np.ones(40)
    A = sparse.csr_matrix(sparse.diags(rows) @ A * scale)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = fake(A, 25)
    b = A @ np.ones(40)
    x = M.with_schur_solver(exact_lu(sparse.csr_matrix(M.S.to_dense().numpy()))).solve(b)
    np.testing.assert_allclose(x, 1, atol=1e-10)


@pytest.mark.parametrize("index", [np.int32, np.int64])
def test_match_rows(index):
    def match(A):
        A = sparse.csr_matrix(A)
        return _core.match_rows(A.indptr.astype(index), A.indices.astype(index), abs(A.data), A.shape[0])

    rng = np.random.default_rng(0)
    singular = 0
    for trial in range(200):
        n = int(rng.integers(1, 30))
        A = sparse.random(n, n, min(1, rng.uniform(1, 6) / n), random_state=rng, format="csr")
        if trial % 2:
            A = sparse.csr_matrix(A + sparse.eye(n) * 10.0**rng.integers(-20, 1))[rng.permutation(n)]
        if trial % 5 == 0:
            A.data = np.ceil(3 * A.data)  # ties
        cost = np.full((n, n), 1e6)
        row = np.repeat(np.arange(n), np.diff(A.indptr))
        cost[row, A.indices] = -np.log(A.data)
        best = cost[linear_sum_assignment(cost)].sum()
        rows = match(A)
        assert rows.dtype == np.int64
        if best > 1e5:
            assert len(rows) == 0
            singular += 1
        else:
            np.testing.assert_array_equal(np.sort(rows), np.arange(n))
            np.testing.assert_allclose(cost[rows, np.arange(n)].sum(), best, atol=1e-10 * n)
    assert 20 < singular < 180
    assert len(match(sparse.csr_matrix((0, 0)))) == 0
    explicit = sparse.csr_matrix((np.array([0.0, 1, 1]), ([0, 0, 1], [0, 1, 0])), shape=(2, 2))
    np.testing.assert_array_equal(match(explicit), [1, 0])
    L = fd3d(24, 24, 24)  # many ties: SciPy's matching takes minutes here
    p = rng.permutation(L.shape[0])
    np.testing.assert_array_equal(p[match(L[p])], np.arange(L.shape[0]))
    for ptr, col in (([0, 1, 3], [0, 1]), ([0, 1, 2], [0, 2]), ([0, 2, 1], [0, 1])):
        with pytest.raises(ValueError):
            _core.match_rows(np.array(ptr, index), np.array(col, index), np.ones(2), 2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", NAMES)
def test_rows_of_the_leading_block_are_matched(monkeypatch, name, dtype):
    A, nB = pivot_case(name, dtype)
    D = A.toarray().astype(np.result_type(dtype, np.float64))
    double = np.finfo(dtype).bits == 64
    factor, held = _cudss._factor, []

    def record(*args, **options):
        held.append(sum(o["kind"] == "data" for o in fake_cudss.objects.values()))
        return factor(*args, **options)

    gc.collect()
    before = len(fake_cudss.objects)
    monkeypatch.setattr(_cudss, "_factor", record)
    with warnings.catch_warnings():
        warnings.simplefilter("error" if double else "ignore")
        M = fake(A, nB)
    assert held[0] == held[1] and len(held) == 2  # the first factors are gone by then
    assert M.n_pivot_replaced == 0
    S = D[nB:, nB:] - D[nB:, :nB] @ np.linalg.solve(D[:nB, :nB], D[:nB, nB:])
    np.testing.assert_allclose(M.S.to_dense().numpy(), S, atol=1e-10 if double else 1e-3)
    b = rhs(A.shape[0], 2, dtype)
    limit = 1e-13 if double else 1e-5
    inner = M.solve(b)
    assert backward_error(A[:nB, :nB], inner[:nB], b[:nB]) < limit
    np.testing.assert_array_equal(inner[nB:], b[nB:])
    x = M.with_schur_solver(_dense.dense_lu(M.S)).solve(torch.from_numpy(b))
    assert backward_error(A, x.numpy(), b) < limit
    del M
    gc.collect()
    assert len(fake_cudss.objects) == before


def test_when_rows_are_matched(monkeypatch):
    calls = []

    def match(A, nB):
        calls.append(nB)

    A, nB = pivot_case("cyclic", np.float64)
    monkeypatch.setattr(_cudss, "_match_rows", match)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fake(matrix(40), 25)
        fake(A)  # cuDSS matches the rows of a whole matrix itself
    assert calls == []
    with pytest.warns(RuntimeWarning, match="replaced"):
        fake(A, nB, check_stability=False)
    with pytest.warns(RuntimeWarning, match="inaccurate"):
        fake(A, nB)
    assert calls == [nB, nB]


def test_rows_that_cannot_be_matched(monkeypatch):
    match = _cudss._match_rows

    def order(A, nB):
        return match(_direct.csr_tensor(A, CPU), nB)

    A, nB = pivot_case("cyclic", np.float64)
    assert order(matrix(40), 25) is None  # the diagonal is the best already
    np.testing.assert_array_equal(order(A, nB)[nB:], np.arange(nB, A.shape[0]))
    empty = sparse.lil_matrix(A)
    empty[3, :nB] = 0
    assert order(empty.tocsr(), nB) is None
    with pytest.warns(RuntimeWarning, match="replaced"):
        fake(empty.tocsr(), nB)
    monkeypatch.setattr(_backend, "_core", None)
    assert order(A, nB) is None


def test_partial_factorization_of_subnormal_entries():
    A = matrix(20)
    tiny = fake(sparse.csr_matrix(A * 1e-310), 12, check_stability=False)
    np.testing.assert_allclose(tiny.S.to_dense() * 1e300 * 1e10, fake(A, 12).S.to_dense(),
                               rtol=1e-5, atol=1e-5)


def test_singular_matrices():
    A = matrix(12).tolil()
    A[3] = 0
    A = A.tocsr()
    with pytest.raises(RuntimeError, match="exactly singular"):
        _dense.dense_lu(A)
    for nB in (12, 8):
        with pytest.warns(RuntimeWarning) as caught:
            M = fake(A, nB)
        assert M.n_pivot_replaced == 1
        first, second = (str(w.message) for w in caught)
        assert "replaced 1 zero or tiny pivot" in first and "factors are inaccurate" in second


def test_inaccurate_factors_warn(monkeypatch):
    """Tiny pivots that cuDSS replaces, and a Schur complement in another order."""
    A = sparse.csr_matrix(np.array([[1, 1, 0], [1, 1 + 1e-15, 1], [0, 1, 3.0]]))
    with pytest.warns(RuntimeWarning) as caught:
        fake(A, 2)
    assert ["replaced 1" in str(w.message) for w in caught] == [True]
    A = matrix(30)
    original = _cudss._Handle.schur_complement

    def reversed_order(self):
        S = original(self).to_dense()
        return S.flip(0, 1).to_sparse_csr()

    monkeypatch.setattr(_cudss._Handle, "schur_complement", reversed_order)
    with pytest.warns(RuntimeWarning, match="trial solve has relative backward error"):
        fake(A, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fake(A, 20, check_stability=False)


def test_integer_types_of_the_schur_complement(monkeypatch):
    A = matrix(60)
    expected = fake(A, 20)
    for limit in (A.nnz - 1, A.nnz):  # A needs 64-bit integers, or only S does
        assert expected.S.values().numel() > A.nnz
        monkeypatch.setattr(_cudss, "_INT32_MAX", limit)
        M = fake(A, 20)
        assert M._handle._index == torch.int64
        np.testing.assert_array_equal(M.S.to_dense(), expected.S.to_dense())
        np.testing.assert_allclose(M.solve(np.ones(60)), expected.solve(np.ones(60)))


class Stream:
    def __init__(self, number, log):
        self.cuda_stream, self.log = number, log

    def wait_stream(self, other):
        self.log.append((self.cuda_stream, "waits for", other.cuda_stream))

    def synchronize(self):
        pass


def test_solve_on_another_stream(monkeypatch):
    log: list = []
    first, second = Stream(1, log), Stream(2, log)
    current = first
    monkeypatch.setattr(_cudss, "_current_stream", lambda device: current)
    monkeypatch.setattr(_cudss, "_record", lambda stream, *v: log.append((stream.cuda_stream, len(v))))
    A = matrix(20)
    whole, partial = fake(A), fake(A, 12)
    b = rhs(20)
    expected = whole.solve(b), partial.solve(b)
    assert not log
    fake_cudss.used_streams.clear()
    current = second
    np.testing.assert_array_equal(whole.solve(b), expected[0])
    visit = [(1, "waits for", 2), (2, "waits for", 1), (1, 2)]
    assert log == visit
    np.testing.assert_array_equal(partial.solve(b), expected[1])
    assert log == 3 * visit and set(fake_cudss.used_streams) == {1}
    fake(A)
    assert fake_cudss.used_streams[-1] == 2


def test_out_of_memory():
    gc.collect()
    before = set(fake_cudss.objects)
    A = matrix(20)
    fake_cudss.fail_next[:] = ["ALLOC_FAILED (2)"]
    M = fake(A, 12)
    np.testing.assert_allclose(M.S.to_dense(), fake(A, 12).S.to_dense())
    fake_cudss.fail_next[:] = ["ALLOC_FAILED (2)"] * 2
    with pytest.raises(torch.cuda.OutOfMemoryError, match="ALLOC_FAILED"):
        fake(A)
    fake_cudss.fail_next[:] = ["INTERNAL_ERROR (6)"]
    with pytest.raises(RuntimeError, match="phase 3: INTERNAL_ERROR"):
        fake(A)
    fake_cudss.fail_next[:] = ["ALLOC_FAILED (2)"]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        M.solve(np.ones(20))
    with pytest.raises(RuntimeError, match="factor the matrix again"):
        M.solve(np.ones(20))
    del M
    gc.collect()
    assert set(fake_cudss.objects) == before


def test_cudss_objects_are_destroyed():
    gc.collect()
    before = set(fake_cudss.objects)
    M = fake(matrix(20), 12)
    M.solve(rhs(20, 2))
    assert set(fake_cudss.objects) != before
    del M
    gc.collect()
    assert set(fake_cudss.objects) == before


def test_inputs():
    A = matrix(10)
    T = torch.from_numpy(A.toarray())
    x = _dense.dense_lu(A).solve(np.ones(10))
    coo = T.to_sparse_coo()
    doubled = torch.sparse_coo_tensor(torch.cat((coo.indices(),) * 2, 1),
                                      torch.cat((coo.values(),) * 2) / 2, T.shape,
                                      check_invariants=False)
    for other in (T, T.to_sparse_csr(), coo, doubled, A.toarray(), A.tocsc()):
        np.testing.assert_allclose(_dense.dense_lu(other).solve(np.ones(10)), x, rtol=1e-12)
        np.testing.assert_allclose(fake(other).solve(np.ones(10)), x, rtol=1e-10)
    z = rhs(10, dtype=np.complex128)
    lazy = torch.from_numpy(z).conj().imag
    assert lazy.is_neg()
    for M in (_dense.dense_lu(A), fake(A)):
        np.testing.assert_allclose(M.solve(lazy).numpy(), M.solve(-z.imag), rtol=1e-12)
        np.testing.assert_allclose(M.solve(torch.from_numpy(z).conj()).resolve_conj().numpy(),
                                   M.solve(z.conj()), rtol=1e-12)
    np.testing.assert_allclose(_dense.dense_lu(torch._neg_view(T)).solve(np.ones(10)), -x, rtol=1e-12)
    eye = _dense.dense_lu(sparse.identity(4, dtype=int, format="csr"))
    assert eye.dtype == np.float64
    np.testing.assert_array_equal(eye.solve([1, 2, 3, 4]), [1, 2, 3, 4])
    with pytest.raises(ValueError, match="square"):
        _dense.dense_lu(A[:, :5])
    bad = A.copy()
    bad.data[0] = np.nan
    for value in (bad, torch.from_numpy(bad.toarray())):
        with pytest.raises(ValueError, match="infs or NaNs"):
            _dense.dense_lu(value)
    M = _dense.dense_lu(A)
    with pytest.raises(ValueError, match=r"shape \(10,\) or \(10, k\)"):
        M.solve(np.ones(9))
    with pytest.raises(ValueError, match="must be on cpu"):
        M.solve(torch.ones(10, device="meta"))
    with pytest.raises(ValueError, match="autograd"):
        M.solve(torch.ones(10, requires_grad=True))


def test_host_matrices_go_to_the_requested_device(monkeypatch):
    """NumPy arrays have device == "cpu", like CPU tensors."""
    monkeypatch.setattr(_direct, "torch_device", torch.device)
    D = matrix(5).toarray()
    for A in (D, matrix(5), torch.from_numpy(D)):
        assert _direct.unwrap(A, "cuda")[1] == "cuda"
    assert _direct.unwrap(D, None)[1] is None and _direct.unwrap(torch.from_numpy(D), None)[1] == CPU
    with pytest.raises(ValueError, match="A is on cuda:1, not on cuda:0"):
        _direct.unwrap(_gemslr.Block(D, torch.device("cuda:1")), "cuda:0")
    assert si.GeMSLR(fd3d(8, 8), device="cpu:0").device is None


def test_device_errors(monkeypatch):
    A = matrix(5)
    with pytest.raises(ValueError, match="'cpu' or 'cuda'"):
        _dense.dense_lu(A, device="meta")
    with pytest.raises(ValueError, match="superlu"):
        _cudss.cudss(A, device="cpu")
    if not torch.cuda.is_available():
        for call in (_dense.dense_lu, _cudss.cudss, si.GeMSLR):
            with pytest.raises(RuntimeError, match="no CUDA support|no usable NVIDIA GPU"):
                call(A, device="cuda")
    monkeypatch.setitem(sys.modules, "nvmath.bindings", None)  # also if it is loaded
    if sys.version_info < (3, 11):
        with pytest.raises(ImportError, match="Python 3.11"):
            _cudss._load()
        return
    for cuda, extra in (("12.8", r"schurilu\[gpu-cu12\]"), ("13.2", r"schurilu\[gpu\]")):
        monkeypatch.setattr(torch.version, "cuda", cuda)
        with pytest.raises(ImportError, match=extra):
            _cudss._load()


def test_installed_cudss_bindings():
    """The names and settings that SchurILU uses exist in the real library. No GPU is needed."""
    pytest.importorskip("nvmath.bindings.cudss", exc_type=ImportError)
    try:
        lib = _cudss._load()
    except ImportError:
        pytest.skip("cuDSS is not installed")
    from nvmath.internal.typemaps import NAME_TO_DATA_TYPE

    for dtype, number in _cudss._CUDA_TYPES.items():
        assert int(NAME_TO_DATA_TYPE[str(dtype).split(".")[1]]) == number
    for group in ("ConfigParam", "DataParam", "MatchingAlg", "MatrixType", "MatrixViewType",
                  "IndexBase", "Layout"):
        for item in getattr(fake_cudss, group):
            assert hasattr(getattr(lib, group), item.name)
    for group in ("Phase", "MatchingAlg", "MatrixType", "MatrixViewType", "IndexBase", "Layout"):
        for item in getattr(fake_cudss, group):
            assert int(getattr(getattr(lib, group), item.name)) == item.value
    config = lib.config_create()
    value, written = np.zeros(1, np.int32), np.zeros(1, np.uint64)

    def read(name):
        lib.config_get(config, int(name), value.ctypes.data, 4, written.ctypes.data)
        return int(value.item())

    assert read(lib.ConfigParam.MATCHING_ALG) == lib.MatchingAlg.AUTO
    handle = _cudss._Handle.__new__(_cudss._Handle)
    handle.lib, handle.config = lib, config
    handle._configure(lib.ConfigParam.MATCHING_ALG, int(lib.MatchingAlg.NONE))
    handle._configure(lib.ConfigParam.SCHUR_MODE, 1)
    assert read(lib.ConfigParam.MATCHING_ALG) == 0 and read(lib.ConfigParam.SCHUR_MODE) == 1
    lib.config_destroy(config)


MATRICES = {
    "lap2d": lambda dtype: fd3d(12, 12, dtype=dtype),
    "lap3d": lambda dtype: fd3d(6, 6, 6, dtype=dtype),
    "nonsym": lambda dtype: matrix(150, dtype),
}


def options(nlev=3, k=2, **others):
    return dict(nlev=nlev, k=k, minsep=4, **others)


@pytest.mark.parametrize("name", MATRICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nlev", [1, 2, 3])
def test_gemslr_on_device_is_exact_with_full_rank(cpu_as_gpu, name, dtype, nlev):
    A = MATRICES[name](dtype)
    n = A.shape[0]
    M = si.GeMSLR(A, device="cuda", **options(nlev, rank_k=n))
    assert M.device == CPU and M.shape == A.shape and M.dtype == A.dtype
    for k in (None, 3):
        b = rhs(n, k, dtype)
        x = M.solve(torch.from_numpy(b))
        assert x.shape == b.shape and x.numpy().dtype == A.dtype
        r = np.linalg.norm(A @ x.numpy() - b) / np.linalg.norm(b)
        assert r < 5e2 * np.sqrt(n) * np.finfo(dtype).eps


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("theta", [0.0, 0.3])
@pytest.mark.parametrize("rank_k", [0, 4])
def test_gemslr_on_device_matches_the_cpu(cpu_as_gpu, dtype, theta, rank_k):
    A = fd3d(14, 14, dtype=dtype)
    b = rhs(A.shape[0], 2, dtype)
    settings = options(rank_k=rank_k, theta=theta)
    host = si.GeMSLR(A, block_method=exact_lu, last_method=exact_lu, **settings)
    device = si.GeMSLR(A, device="cuda", **settings)
    np.testing.assert_allclose(device.solve(b), host.solve(b), rtol=1e-6)
    given = si.GeMSLR(_gemslr.Block(A, CPU), **settings)
    np.testing.assert_array_equal(given.solve(b), device.solve(b))
    assert "device=cpu" in repr(device) and si.factor_nnz(device) > 0
    with pytest.raises(TypeError, match="takes tensors only"):
        si.fgmres(A, b[:, 0], M=device)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_parallel_gemslr_with_exact_blocks(two_threads, dtype):
    def exact(B):
        return sip.ilut(B, 0, B.shape[0], ordering="nd")

    A = fd3d(8, 8, 8, dtype=dtype)
    M = sip.GeMSLR(A, rank_k=512, block_method=exact, last_method=exact, **options())
    b = rhs(512, 3, dtype)
    np.testing.assert_allclose(A @ M.solve(b), b, atol=1e-11)
    assert si.factor_nnz(M) > A.nnz
    with pytest.raises(TypeError, match="require native operators"):
        sip.GeMSLR(A, block_method=exact_lu, **options())


def test_parallel_gemslr_rejects_a_gpu(monkeypatch):
    A = fd3d(5, 5)
    b = np.ones(25)
    assert np.array_equal(sip.GeMSLR(A, device="cpu").solve(b), sip.GeMSLR(A).solve(b))

    class OnGPU:
        tensors = True
        device = torch.device("cuda", 0)

    def build(*args, **options):
        raise AssertionError("the setup ran")

    monkeypatch.setattr(si, "GeMSLR", build)
    for args, options in ((A, {"device": "cuda"}), (A, {"device": torch.device("cuda", 1)}),
                          (OnGPU(), {})):
        with pytest.raises(ValueError, match="use schurilu.GeMSLR for cuda"):
            sip.GeMSLR(args, **options)


def test_gemslr_with_empty_levels(cpu_as_gpu):
    A = fd3d(6, 6)
    p = np.arange(36)
    for lev_ptr in ([0, 36, 36], [0, 0, 36], [0, 20, 20, 36], [0, 0, 0]):
        n = lev_ptr[-1]
        A_n = A[:n, :n]
        for place in (dict(device="cuda"), dict(block_method=exact_lu, last_method=exact_lu)):
            M = si.GeMSLR(A_n, p[:n], lev_ptr, rank_k=40, **place)
            b = rhs(n, 2)
            np.testing.assert_allclose(A_n @ M.solve(b), b, atol=1e-10)
            repr(M)


def test_gemslr_checks_the_methods(cpu_as_gpu):
    A = fd3d(8, 8)
    name: Any = "superlu"
    with pytest.raises(TypeError, match="block_method must be a function"):
        si.GeMSLR(A, block_method=name)
    with pytest.raises(TypeError, match="last_method must return an object with a solve"):
        si.GeMSLR(A, last_method=lambda C: C)
    with pytest.raises(ValueError, match="block_method must return a solver of shape"):
        si.GeMSLR(A, block_method=lambda B: exact_lu(sparse.identity(3, format="csr")))
    with pytest.raises(ValueError, match="last_method must return a solver on cpu"):
        si.GeMSLR(A, device="cuda", last_method=lambda C: exact_lu(C._matrix))
    M = si.GeMSLR(A, device="cuda", block_method=_dense.dense_lu, last_method=fake)
    assert isinstance(M.levels[0]["ilu_B"], _dense.DenseLU)
