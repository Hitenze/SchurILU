"""Direct solvers in schurilu.gpu, on CPU tensors. cuDSS is replaced by fake_cudss."""
import contextlib
import copy
import functools
import gc
import pickle
import subprocess
import sys
import warnings
from typing import Any

import fake_cudss
import numpy as np
import pytest
import torch
from pivot_cases import (NAMES, SCALED, backward_error, componentwise_error, far_apart,
                         pivot_case, scaled_case)
from scipy import sparse
from scipy.optimize import linear_sum_assignment

import schurilu as si
import schurilu.parallel as sip
from schurilu import _core
from schurilu import backend as _backend
from schurilu.gpu import GpuMatrix, _cudss, _dense, _direct, _gemslr
from schurilu.preconditioners._storage import factor_nnz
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
    for unit in (1, 2.0**-40, 2.0**40):
        rows, cols = np.ones((2, 30))
        rows[3], cols[25] = unit, 1 / unit
        with pytest.warns(RuntimeWarning, match="trial solve has relative backward error"):
            fake(sparse.csr_matrix(sparse.diags(rows) @ A @ sparse.diags(cols)), 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fake(A, 20, check_stability=False)


@pytest.mark.parametrize("dtype, unit", [(np.float32, 2.0**24), (np.float64, 2.0**50)])
def test_partial_factorization_with_two_units(dtype, unit):
    """The second field has its own unit and enters the equations of half of the first one."""
    K = fd3d(4, 4, 4) + sparse.identity(64)
    G = sparse.diags((np.arange(64) < 32).astype(float))
    A = sparse.csr_matrix(sparse.bmat([[K, G], [-G, K]]))
    size = np.repeat([1, unit], 64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = fake(sparse.csr_matrix(A @ sparse.diags(size), dtype=dtype), 118)
    S = M.S.to_dense().numpy() / size[118:]
    D = A.toarray()
    expected = D[118:, 118:] - D[118:, :118] @ np.linalg.solve(D[:118, :118], D[:118, 118:])
    np.testing.assert_allclose(S, expected, atol=1e3 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", DTYPES)
def test_dense_factors_with_uneven_rows(cpu_as_gpu, dtype):
    """Partial pivoting alone would take a row in small units for a small pivot."""
    big = 0.1 / np.finfo(dtype).eps**1.1
    A = np.array([[1, big], [1, 1]], dtype=dtype)
    for M in (_dense.dense_lu(A), si.GeMSLR(sparse.csr_matrix(A), nlev=1, device="cuda")):
        np.testing.assert_allclose(M.solve(np.array([1 + big, 2], dtype=dtype)), 1, rtol=1e-6)
    tiny = np.finfo(dtype).tiny
    A = np.array([[1, 1], [tiny / 8, tiny / 4]], dtype=dtype)
    np.testing.assert_allclose(_dense.dense_lu(A).solve(A @ np.ones(2)), 1, rtol=1e-5)
    A = np.array([[1, 1], [1000, 2000]], dtype=dtype)
    for given in (torch.from_numpy(A), torch.from_numpy(A).to_sparse_csr()):
        M = _dense.dense_lu(given)
        assert M._scales is not None and M.nnz == 4
        np.testing.assert_allclose(M.solve(A @ np.ones(2)), 1, rtol=1e-4)
        np.testing.assert_array_equal(given.to_dense(), A)
    assert _dense.dense_lu(matrix(20, dtype).toarray())._scales is None


def test_inaccurate_dense_factors_warn():
    n = 32
    A = np.eye(n, dtype=np.float32) - np.tri(n, k=-1, dtype=np.float32)
    A[:, -1] = 1
    A[-1] /= 32
    with pytest.warns(RuntimeWarning, match="inaccurate"):
        _dense.dense_lu(A)


@pytest.mark.parametrize("dtype,n", [(np.float32, 32), (np.complex64, 32), (np.float64, 64), (np.complex128, 64)])
def test_dense_factors_take_the_better_pivots(dtype, n):
    """Without the small first row, every pivot is on the diagonal and U doubles in each step."""
    A = np.eye(n, dtype=dtype) - np.tri(n, k=-1, dtype=dtype)
    A[:, -1] = 1
    A[0] /= 16
    for given in (A, torch.from_numpy(A).to_sparse_csr()):
        M = _dense.dense_lu(given)
        np.testing.assert_allclose(M.solve(A @ np.ones(n)), 1, rtol=1e-5)
    # Rows of similar size do not promise good pivots.
    A[0] *= 16
    A[0, -1] = 4
    A[:, 0] /= 16
    for units in (1, 2.**np.arange(n)):
        M = _dense.dense_lu((A * units).astype(dtype))
        np.testing.assert_allclose(M.solve(A @ np.ones(n)) * units, 1, rtol=1e-5)
    with pytest.raises(RuntimeError, match="singular"):
        _dense.dense_lu(np.array([[1, 1, 1], [3, 2, 0], [64, 48, 16]], dtype=dtype))
    A = np.array([[1, -1, 1], [1, -2.**-27, 0], [16, 0, 0]], dtype=dtype)
    np.testing.assert_allclose(_dense.dense_lu(A).solve(A), np.eye(3), atol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_dense_factors_without_the_scaling(dtype):
    """The pivot of the scaled rows is 1 / big here."""
    big = 2. / np.finfo(dtype).eps
    A = np.array([[2 / big, 1, 0], [1, 0, big], [0, 1, big]], dtype=dtype)
    b = np.array([1, 2, 2], dtype=dtype)
    np.testing.assert_allclose(A @ _dense.dense_lu(A).solve(b), b, rtol=1e-5)


def test_dense_factors_with_the_smallest_error_stay(monkeypatch):
    A = np.array([[1e-3, 0, 0], [1, 1, 0], [64, 0, 1.]])
    b, x = np.array([1e-3, 2, 65]), [1, 1, 1]
    scales = []
    # The second error decides only if the first one does not get worse.
    for errors in (((.5, .5), (.6, .1), (1, 1)), ((1, 1), (.5, .5), (1, .1)), ((1, 1), (1, 1), (.5, .5))):
        trials = iter(errors)
        monkeypatch.setattr(_dense.DenseLU, "_trial_errors", lambda *args: next(trials))
        M = _dense.dense_lu(A)
        np.testing.assert_allclose(M.solve(b), x)
        scales.append(M._scales[0].tolist())
    assert scales[2] == [1, 1, 1] and len({tuple(r) for r in scales}) == 3
    factor, calls = _dense.DenseLU._factor, []

    def full(self, A):
        calls.append(A)
        if len(calls) > 1:
            raise torch.cuda.OutOfMemoryError
        return factor(self, A)

    monkeypatch.setattr(_dense.DenseLU, "_trial_errors", lambda *args: [1., 1.])
    monkeypatch.setattr(_dense.DenseLU, "_factor", full)
    np.testing.assert_allclose(_dense.dense_lu(A).solve(b), x)
    assert len(calls) == 3


def test_scaling_for_the_schur_complement():
    """One scaling leaves a pivot of 2**-18 in B, and a common factor must not overflow F."""
    L = 2.**18
    A = np.array([[L, L, 0, 0], [0, 1 / L, 1 / L, 1 / L], [0, 0, 1 / L, 0], [0, 1, 0, 2]], dtype=np.float32)
    M = fake(sparse.csr_matrix(A), 3)
    assert M.n_pivot_replaced == 0
    np.testing.assert_allclose(M.S.to_dense(), 1)
    np.testing.assert_allclose(M.with_schur_solver(_dense.dense_lu(M.S)).solve(A.sum(axis=1)), 1)
    L = 2.**52
    A = np.array([[L, L, 0], [1 / L, -1 / L, L], [0, 0, 1]], dtype=np.float32)
    M = fake(sparse.csr_matrix(A), 2)
    np.testing.assert_allclose(M.S.to_dense(), 1)
    A = np.array([[4 + 21 * 2.**-18, .125, 1], [64, 2, 0], [1, 1, 2]], dtype=np.float32)
    S = fake(sparse.csr_matrix(A), 2, check_stability=False).S.to_dense()
    np.testing.assert_allclose(S, 386976.476, rtol=1e-6)
    A = np.array([[L, L, 0], [1 / L, -1 / L, 1], [0, 0, 1]], dtype=np.float32)
    M = fake(sparse.csr_matrix(A), 2)
    x = M.with_schur_solver(_dense.dense_lu(M.S)).solve(np.array([0, L, L], dtype=np.float32))
    np.testing.assert_array_equal(x, [0, 0, L])


@pytest.mark.parametrize("index", [np.int32, np.int64])
def test_match_rows(index):
    def match(A):
        A = sparse.csr_matrix(A)
        ptr, col = A.indptr.astype(index), A.indices.astype(index)
        rows, u, v = _core.match_rows(ptr, col, abs(A.data), A.shape[0])
        if len(rows):
            row = np.repeat(np.arange(A.shape[0]), np.diff(ptr))
            with np.errstate(divide="ignore"):
                scaled = sparse.csr_matrix((np.exp(np.log(abs(A.data)) + u[row] + v[col]), col, ptr))
            assert scaled.data.max() < 1 + 1e-9
            np.testing.assert_allclose(scaled[rows].diagonal(), 1, rtol=1e-9)
        return rows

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
def test_rows_of_the_leading_block_are_matched(name, dtype):
    A, nB = pivot_case(name, dtype)
    D = A.toarray().astype(np.result_type(dtype, np.float64))
    double = np.finfo(dtype).bits == 64
    gc.collect()
    before = len(fake_cudss.objects)
    with warnings.catch_warnings():
        warnings.simplefilter("error" if double else "ignore")
        M = fake(A, nB)
    assert M._order is not None and M.n_pivot_replaced == 0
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


@pytest.mark.parametrize("dtype, name, scale", SCALED)
def test_scales_of_the_matching(dtype, name, scale):
    """Row and column maxima leave small pivots here, the scales of the matching do not."""
    A, nB = scaled_case(name, dtype, scale)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = fake(A, nB)
    b = rhs(A.shape[0], 2, dtype)
    x = M.solve(b)[:nB]
    assert componentwise_error(A[:nB, :nB], x, b[:nB]) < 1e4 * np.finfo(dtype).eps


@pytest.mark.parametrize("dtype, decades", [(np.float64, 4), (np.float32, 2), (np.complex64, 2)])
def test_matched_rows_of_different_sizes(dtype, decades):
    rng = np.random.default_rng(0)
    for _ in range(60):
        A, nB, S = far_apart(rng, decades)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            M = fake(sparse.csr_matrix(A.astype(dtype)), nB)
        np.testing.assert_allclose(M.S.to_dense(), S, atol=1e3 * np.finfo(dtype).eps * abs(S).max())


@pytest.mark.parametrize("fault", ["worse", "memory", "host memory"])
def test_the_first_factors_stay_if_matching_does_not_help(monkeypatch, fault):
    made: Any = []
    factor = _cudss._factor

    def second(lib, A, *args, **options):
        if made and fault == "memory":
            raise torch.cuda.OutOfMemoryError("cuDSS failed in phase 3: ALLOC_FAILED (2)")
        if made:
            A = torch.sparse_csr_tensor(A.crow_indices(), A.col_indices(), 0 * A.values(), A.shape,
                                        check_invariants=False)
        made.append(factor(lib, A, *args, **options))
        return made[-1]

    def full(*args):
        raise MemoryError

    A, nB = pivot_case("cyclic", np.float64)
    monkeypatch.setattr(_cudss, "_factor", second)
    if fault == "host memory":
        monkeypatch.setattr(_core, "match_rows", full)
    with pytest.warns(RuntimeWarning, match="replaced"):
        M = fake(A, nB, check_stability=False)
    assert M._handle is made[0] and M._order is None
    assert M.n_pivot_replaced == made[0].perturbed
    assert [h.release.alive for h in made] == [True, False][:len(made)]


@pytest.mark.parametrize("check_stability", [True, False])
@pytest.mark.parametrize("first, second, kept", [
    ((11, 1.6e-4), (10, 1.0), 0), ((16, 1.3e-2), (4, 1.0), 0), ((11, 1.6e-4), (0, 1e-3), 1),
    ((11, 1e-14), (0, 1e-10), 1),
    ((5, 1e-6), (5, 1e-9), 1), ((5, 1e-9), (5, 1e-6), 0), ((5, 1e-3), (6, 1e-4), 0),
    ((5, 1e-3), (6, 1e-9), 1), ((5, 1e-3), (6, 1e-5), 1), ((5, 1e-8), (0, 2e-8), 1),
    ((5, 1e-3), (0, np.inf), 0), ((5, np.inf), (4, np.inf), 1), ((5, np.inf), (6, 1e-3), 1)])
def test_which_factors_stay(monkeypatch, first, second, kept, check_stability):
    """Each pair is the number of replaced pivots and the trial error."""
    made: Any = []
    factor = _cudss._factor

    def record(*args, **options):
        made.append(factor(*args, **options))
        made[-1].perturbed = (first, second)[len(made) - 1][0]
        return made[-1]

    A, nB = pivot_case("cyclic", np.float64)
    monkeypatch.setattr(_cudss, "_factor", record)
    monkeypatch.setattr(_cudss.CuDSSResult, "_trial_error",
                        lambda self, A: (first, second)[len(made) - 1][1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        M = fake(A, nB, check_stability=check_stability)
    assert M._handle is made[kept] and M.n_pivot_replaced == (first, second)[kept][0]
    inaccurate = check_stability and (first, second)[kept][1] > np.finfo(np.float64).eps ** 0.5
    assert any("inaccurate" in str(w.message) for w in caught) == inaccurate


def test_more_accurate_factors_stay():
    """Matching the rows replaces one more pivot of A and one less of B."""
    A = np.eye(18, dtype=np.float32)
    A[1:4, 1:4] = np.array([[2e-5, 0, 1], [1, 2e-5, 0], [0, 1, 2e-5]])
    A[7:10, 7:10] = np.array([[0.5, 0, 1], [1, 1, 0.75], [1, 1, 0]])
    rng = np.random.default_rng(2630)
    B = (rng.random((12, 12)) < 0.25).astype(np.float32)
    B += np.eye(12, dtype=np.float32)[rng.permutation(12)]
    for C, error, check in ((A, 1e-4, True), (B, 2e-3, True), (B, 2e-3, False)):
        nB = len(C) - 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            M = fake(C, nB, check_stability=check)
        x = M.solve(np.ones(len(C), np.float32))
        assert abs(C[:nB, :nB].astype(float) @ x[:nB] - 1).max() < error


def test_failed_trial_of_the_first_factors(monkeypatch):
    A, nB = pivot_case("cyclic", np.float64)
    factor = _cudss._factor

    def then_fail(*args, **options):
        handle = factor(*args, **options)
        fake_cudss.fail_next[:] = ["EXECUTION_FAILED (5)"]
        return handle

    monkeypatch.setattr(_cudss, "_factor", then_fail)
    for check_stability in (True, False):
        with pytest.raises(RuntimeError, match="EXECUTION_FAILED"):
            fake(A, nB, check_stability=check_stability)
    fake_cudss.fail_next.clear()


def test_when_rows_are_matched(monkeypatch):
    calls, match = [], _cudss._match_rows
    monkeypatch.setattr(_cudss, "_match_rows", lambda A, nB: calls.append(nB))
    A, nB = pivot_case("cyclic", np.float64)
    fake(matrix(40), 25)
    fake(A)  # cuDSS matches the rows of a whole matrix itself
    assert calls == []
    with pytest.warns(RuntimeWarning, match="replaced"):
        fake(A, nB)
    assert calls == [nB]
    monkeypatch.setattr(_cudss, "_match_rows", match)
    empty = sparse.lil_matrix(A)
    empty[3, :nB] = 0
    with pytest.warns(RuntimeWarning, match="replaced"):
        assert fake(empty.tocsr(), nB)._order is None
    monkeypatch.setattr(_backend, "_core", None)
    with pytest.warns(RuntimeWarning, match="replaced"):
        assert fake(A, nB)._order is None


def test_memory_for_matched_rows_leaves_the_first_factors_in_place(monkeypatch):
    """cuDSS has the addresses of their arrays, and may share the integers of A."""
    L = 2.**18
    A = torch.sparse_csr_tensor(
        torch.tensor([0, 2, 5, 6, 8], dtype=torch.int32),
        torch.tensor([0, 1, 1, 2, 3, 2, 1, 3], dtype=torch.int32),
        torch.tensor([L, L, 1 / L, 1 / L, 1 / L, 1 / L, 1, 2]), size=(4, 4))
    made: Any = []
    moved: Any = []
    factor = _cudss._factor

    def second_runs_out(*args, **kwargs):
        if len(made) == 1:
            fake_cudss.fail_next[:] = ["ALLOC_FAILED (2)"] * 2
        made.append(None)
        made[-1] = factor(*args, **kwargs)
        return made[-1]

    def empty_cache():
        moved.extend(store._cdata for store, _ in sys._getframe(1).f_locals["copies"])

    monkeypatch.setattr(_cudss, "_factor", second_runs_out)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    with pytest.warns(RuntimeWarning, match="replaced"):
        M = fake(A, 3, check_stability=False)
    assert len(made) == 2 and M._handle is made[0] and moved
    assert not {part.untyped_storage()._cdata for part in M._handle._arrays} & set(moved)


def test_back_substitution_with_another_default_device():
    M = fake(sparse.identity(3, format="csr", dtype=np.float32), 1)
    b = torch.arange(1., 4., dtype=torch.float64)
    w, g = M.eliminate(b)
    with torch.device("meta"):
        x = M.back_substitute(w, g)
    torch.testing.assert_close(x, b)


@pytest.mark.parametrize("A", [[[1, 1, 0], [1, 1, 1], [0, 3, 3.000005]],
                               [[1, 0, 4], [0, 1, 1], [4, 1, 1.00001]]])
def test_single_precision_gemslr_with_a_nearly_singular_inner_level(cpu_as_gpu, A):
    """A is well conditioned. A solve with its trailing block amplifies rounding errors by 1e5."""
    A = np.array(A, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "GeMSLR: dropped", RuntimeWarning)
        M = si.GeMSLR(sparse.csr_matrix(A), device="cuda", p=np.arange(3), lev_ptr=[0, 1, 2, 3], rank_k=2,
                      block_method=_dense.dense_lu)
    np.testing.assert_allclose(M.solve(A[:, 1]), [0, 1, 0], atol=1e-5)


def test_single_precision_gemslr_hands_inner_directions_to_the_level_above(cpu_as_gpu):
    """The level above needs a direction of its own as well."""
    A = np.array([[1, 2, 0, 0], [2, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1 + 2**-13]], dtype=np.float32)
    M = si.GeMSLR(sparse.csr_matrix(A), device="cuda", p=np.arange(4), lev_ptr=[0, 1, 3, 4], rank_k=1,
                  block_method=_dense.dense_lu, arnoldi_seed=0)
    b = np.array([1., 0, 0, 1])
    x, info = si.fgmres(A, b, M=M.solve, restart=1, maxiter=5, tol=1e-5)
    assert info == 0 and np.linalg.norm(A @ x - b) <= 1e-5 * np.linalg.norm(b)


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
    monkeypatch.setattr(_cudss, "current_stream", lambda device: current)
    monkeypatch.setattr(_cudss, "record", lambda stream, *v: log.append((stream.cuda_stream, len(v))))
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


def test_factors_outlive_a_solve_on_another_stream(cpu_as_gpu, monkeypatch):
    """PyTorch can reuse the memory of deleted factors while another stream still reads them."""
    log: list = []
    first, second = Stream(1, log), Stream(2, log)
    current = first
    recorded = []
    monkeypatch.setattr(_direct, "current_stream", lambda device: current)
    monkeypatch.setattr(_direct, "record", lambda stream, *v: recorded.extend(v))
    A = fd3d(8, 8)
    partial = fake(A, 40)
    dense = _dense.dense_lu(A)
    M = si.GeMSLR(A, device="cuda", block_method=_dense.dense_lu)
    b = torch.ones(64, dtype=torch.float64)
    for solve in (partial.solve, dense.solve, M.solve):
        solve(b)
    assert not log and not recorded
    current = second

    def held(solve):
        log.clear()
        recorded.clear()
        solve(b)
        assert set(log) == {(2, "waits for", 1)}
        return {id(v) for v in recorded}

    assert held(dense.solve) == {id(dense._lu), id(dense._pivots)}
    scales = {id(v) for v in partial._scales}
    assert held(partial.solve) == held(partial.eliminate) == scales
    with monkeypatch.context() as m:
        m.setattr(_direct, "current_stream", lambda device: first)
        matched = fake(sparse.csr_matrix(np.roll(A.toarray(), 1, axis=0)), 63)
    assert matched._order is not None
    assert held(matched.solve) == {id(v) for v in (*matched._scales, matched._order)}
    kept = held(M.solve)
    assert M._hierarchy is not None
    level = M._hierarchy._levels[0]
    assert {id(M._hierarchy._p), *(id(level[name]) for name in "EFZG")} <= kept
    assert {id(M.levels[0]["ilu_B"]._lu), id(M.levels[1]["ilu_C"]._pivots)} <= kept


@pytest.fixture
def fake_streams(monkeypatch):
    """The stack of streams, the waits, and the tensors recorded on each stream."""
    log: list = []
    streams = [Stream(1, log)]
    recorded: list = []

    @contextlib.contextmanager
    def use(stream):
        streams.append(stream)
        try:
            yield
        finally:
            streams.pop()

    monkeypatch.setattr(torch.cuda, "stream", use)
    for module in (_direct, _cudss):
        monkeypatch.setattr(module, "current_stream", lambda device: streams[-1])
        monkeypatch.setattr(module, "record", lambda stream, *v: recorded.append((stream.cuda_stream, v)))
    return streams, log, recorded


def test_users_solvers_run_on_the_stream_of_the_setup(cpu_as_gpu, fake_streams):
    """Their memory is unknown, and safe to reuse only after work on that stream."""
    streams, log, recorded = fake_streams
    first, second = streams[0], Stream(2, log)
    seen = []

    class Solver:
        device = "cuda"

        def __init__(self, block):
            self.inverse = torch.linalg.inv(getattr(block, "tensor", block).to_dense())

        def solve(self, b):
            seen.append((streams[-1].cuda_stream, b, list(log)))
            if fail:
                raise ArithmeticError
            return self.inverse @ b

    A = fd3d(8, 8)
    fail = False
    partial = fake(A, 40)
    b = torch.ones(64, 2, dtype=torch.float64)
    for M in (si.GeMSLR(A, device="cuda", rank_k=64, block_method=Solver, last_method=Solver),
              partial.with_schur_solver(Solver(partial.S))):
        expected = M.solve(b)
        assert not log and not recorded
        streams[:] = [second]
        seen.clear()
        x = M.solve(b)
        np.testing.assert_array_equal(x, expected)
        np.testing.assert_allclose(A @ x, 1, atol=1e-10)
        for stream, right, before in seen:
            assert stream == 1 and before[-1] == (1, "waits for", 2)
            assert any(s == 1 and any(v is right for v in kept) for s, kept in recorded)
        assert seen and log[-1] == (2, "waits for", 1)
        fail = True
        with pytest.raises(ArithmeticError):
            M.solve(b)
        assert streams == [second] and log[-1] == (2, "waits for", 1)
        fail = False
        streams[:] = [first]
        log.clear()
        recorded.clear()


def test_schur_solvers_on_two_streams(fake_streams):
    streams, log, recorded = fake_streams
    first, second, third = streams[0], Stream(2, log), Stream(3, log)
    partial = fake(2 * np.eye(3), 0)
    b = torch.ones(3, dtype=torch.float64)
    buffer = torch.empty(3, dtype=torch.float64)
    streams[:] = [second]  # where the user makes the solver
    M = partial.with_schur_solver(lambda g: buffer.copy_(g / 2))
    streams[:] = [third]
    x = M.solve(b)
    assert (2, "waits for", 3) in log and (3, "waits for", 2) in log
    assert (1, "waits for", 3) not in log
    y = M.solve(0 * b)
    assert x.tolist() == [0.5] * 3 and y.tolist() == [0] * 3
    own = partial.with_schur_solver(_dense.dense_lu(partial.S))
    streams[:] = [first]
    log.clear()
    assert own.solve(b).tolist() == [0.5] * 3
    assert all(waiting != 2 for waiting, _, _ in log)  # its own solvers make no other stream wait
    solve = own.schur_solver.solve
    own.schur_solver.solve = lambda g: buffer.copy_(solve(g))  # not ours any more
    replaced = partial.with_schur_solver(own.schur_solver)
    x = replaced.solve(b)
    replaced.solve(0 * b)
    assert x.tolist() == [0.5] * 3


@pytest.mark.parametrize("dtype, size", [(np.float64, 1), (np.float32, 1e200)])
def test_eliminate_and_back_substitute_on_different_streams(monkeypatch, dtype, size):
    """The user cannot keep the vectors in w until the second stream has read them."""
    log: list = []
    first, second, third = (Stream(i, log) for i in (1, 2, 3))
    current = first
    recorded = []
    for module in (_direct, _cudss):
        monkeypatch.setattr(module, "current_stream", lambda device: current)
        monkeypatch.setattr(module, "record", lambda stream, *v: recorded.append((stream.cuda_stream, v)))
    A = matrix(20, dtype)
    M = fake(A, 12)
    S = _dense.dense_lu(M.S)
    current = second
    w, g = M.eliminate(torch.full((20,), size, dtype=torch.float64))
    y = S.solve(g)
    enter = M._enter

    def noted(*args):
        log.append("enter")
        return enter(*args)

    monkeypatch.setattr(M, "_enter", noted)
    held = [w.rows] if w.like.scale is None else [w.rows, w.like.scale]
    assert len(held) == (1 if size == 1 else 2)
    for current in (second, third):
        log.clear()
        recorded.clear()
        np.testing.assert_allclose(A @ M.back_substitute(w, y).numpy() / size, 1, rtol=1e-5)
        for item in held:
            kept = any(stream == 3 and v is item for stream, group in recorded for v in group)
            assert kept == (current is third)
        assert (log[0] == (3, "waits for", 2)) == (current is third)


def test_schur_complement_of_nothing_is_finished(monkeypatch):
    """S is A, which PyTorch may still copy to the device. The user can read S on any stream."""
    log = []
    stream = Stream(1, [])
    monkeypatch.setattr(stream, "synchronize", lambda: log.append("done"), raising=False)
    monkeypatch.setattr(_direct, "current_stream", lambda device: stream)
    fake(matrix(20), 0, check_stability=False)
    assert log


def test_schur_solvers_can_return_the_same_storage_again(monkeypatch):
    A = matrix(20)
    M = fake(A, 12)
    inverse = torch.linalg.inv(M.S.to_dense())
    out = torch.empty(8, dtype=torch.float64)
    seen = []

    def solve(g):
        torch.mv(inverse, g, out=out)
        seen.append(out)
        return out

    enter = M._enter

    def noted(b, *args):
        if args:
            seen.append(b)
        return enter(b, *args)

    monkeypatch.setattr(M, "_enter", noted)
    np.testing.assert_allclose(A @ M.with_schur_solver(solve).solve(torch.ones(20, dtype=torch.float64)), 1)
    assert seen[1] is not seen[0] and seen[1].data_ptr() != seen[0].data_ptr()


def test_solvers_with_parameters_of_a_network(cpu_as_gpu):
    A = matrix(20)
    b = torch.ones(20, dtype=torch.float64)

    def method(block):
        dense = getattr(block, "tensor", block).to_dense()
        weight = torch.nn.Parameter(torch.linalg.inv(dense))

        class Solver:
            device = CPU

            def solve(self, b):
                return weight @ b

        return Solver()

    M = fake(A, 12)
    for solver in (M.with_schur_solver(method(M.S)),
                   si.GeMSLR(A, nlev=1, device="cuda", last_method=method)):
        x = solver.solve(b)
        assert not x.requires_grad
        np.testing.assert_allclose(A @ x.numpy(), 1)


def test_memory_goes_back_to_the_card_before_the_second_try(monkeypatch):
    """The matrix lives in a segment that PyTorch caches, so it moves out for a moment."""
    A = torch.from_numpy(matrix(40).toarray())
    expected = fake(A, 25)
    emptied = []

    def empty_cache():
        frame: Any = sys._getframe(1)
        emptied.append([store.nbytes() for store, _ in frame.f_locals["copies"]])

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    keep = A.clone()
    for nB in (25, None):
        fake_cudss.fail_next[:] = ["ALLOC_FAILED (2)"]
        M = fake(A, nB)
        b = np.ones(40)
        np.testing.assert_array_equal(M.solve(b), (fake(A) if nB is None else expected).solve(b))
        if nB:
            np.testing.assert_array_equal(M.S.to_dense(), expected.S.to_dense())
        torch.testing.assert_close(A, keep, rtol=0, atol=0)
    # With nB, both A and the scaled matrix move. They share the integers.
    assert [len(sizes) for sizes in emptied] == [4, 3] and not any(sum(emptied, []))


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_autocast_changes_nothing(cpu_as_gpu, dtype):
    A = fd3d(5, 5, 5, dtype=dtype)
    b = torch.from_numpy(rhs(125, 3, dtype))
    kinds = []

    class Inverse:
        device = "cuda"

        def __init__(self, block):
            self.inverse = torch.linalg.inv(getattr(block, "tensor", block).to_dense())

        def solve(self, b):
            x = self.inverse @ b
            kinds.append(x.dtype)
            return x

    def results():
        partial = fake(A, 80)
        yield partial.S.values()
        w, g = partial.eliminate(b)
        yield partial.back_substitute(w, g)
        for M in (fake(A), _dense.dense_lu(A), partial.with_schur_solver(Inverse(partial.S)),
                  si.GeMSLR(A, device="cuda", rank_k=5, **options(2)),
                  si.GeMSLR(A, device="cuda", block_method=Inverse, last_method=Inverse, **options(2))):
            yield M.solve(b)

    expected = list(results())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        found = list(results())
    for x, y in zip(found, expected):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)
    assert set(kinds) == {b.dtype}


def test_copies_of_solvers_on_the_cpu():
    A = fd3d(8, 8)
    b = np.ones(64)
    for M in (_dense.dense_lu(A), si.GeMSLR(A, last_method=_dense.dense_lu)):
        for other in (copy.deepcopy(M), pickle.loads(pickle.dumps(M)), copy.copy(M)):
            np.testing.assert_array_equal(other.solve(b), M.solve(b))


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


@pytest.mark.parametrize("name", ["create", "config_create", "data_create", "set_stream",
                                  "config_set", "matrix_create_csr", "matrix_create_dn"])
def test_out_of_memory_while_creating_objects(monkeypatch, name):
    gc.collect()
    before = set(fake_cudss.objects)
    original = getattr(fake_cudss, name)
    left = 1

    def fails(*args):
        nonlocal left
        left -= 1
        if left >= 0:
            raise fake_cudss.cuDSSError("ALLOC_FAILED (2)")
        return original(*args)

    monkeypatch.setattr(fake_cudss, name, fails)
    A = matrix(20)
    M = fake(A, 12)  # the second try works
    np.testing.assert_allclose(A @ M.with_schur_solver(_dense.dense_lu(M.S)).solve(np.ones(20)), 1)
    del M
    left = 2
    with pytest.raises(torch.cuda.OutOfMemoryError, match="to set up the matrix|in phase 3"):
        fake(A, 12)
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


def test_an_error_while_destroying_hides_nothing(monkeypatch):
    """After an error cuDSS can refuse the first call, but the other objects must go."""
    gc.collect()
    before = len(fake_cudss.objects)

    def refuse(handle, data):
        raise fake_cudss.cuDSSError("INVALID_VALUE (3)")

    monkeypatch.setattr(fake_cudss, "data_destroy", refuse)
    fake_cudss.fail_next[:] = ["EXECUTION_FAILED (5)"]
    with pytest.raises(RuntimeError, match="EXECUTION_FAILED"):
        fake(matrix(20))
    gc.collect()
    assert len(fake_cudss.objects) == before + 1


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_wide_right_hand_sides_stay_in_range(dtype):
    """Single precision factors solve for double precision vectors of any size."""
    A = matrix(30, dtype)
    b = rhs(30, 3, np.complex128 if np.dtype(dtype).kind == "c" else np.float64)
    size = np.array([1e200, 1e-200, 1])
    close = functools.partial(np.testing.assert_allclose, rtol=0, atol=1e-4)
    partial = fake(A, 18)
    for M in (_dense.dense_lu(A), fake(A), partial.with_schur_solver(_dense.dense_lu(partial.S))):
        x = M.solve(b)
        assert x.dtype == b.dtype
        close(A @ x, b)
        close(M.solve(b * size) / size, x)
        close(M.solve(b * 1e-310) * 1e300 * 1e10, x)
        assert not M.solve(np.zeros(30)).any()
    M = fake(A)
    z, x = b * (1e200 + 1e200j), M.solve(b * (1 + 1j))
    close(M.solve(z) / 1e200, x)
    x = M.solve((b * (1 + 1j)).conj())
    close(M.solve(torch.from_numpy(z).conj()).numpy() / 1e200, x)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_interface_values_of_another_size(dtype):
    """back_substitute takes any y, also one far larger or smaller than b."""
    A = matrix(20, dtype)
    M = fake(A, 12)
    D = A.toarray().astype(np.result_type(dtype, np.float64))
    b, y = rhs(20, 3, D.dtype), rhs(8, 3, D.dtype)
    sizes = np.array([[1, 1e60, 0], [1, 1e-60, 0], [1e60, 1, 0], [1e-60, 1, 1], [0, 1e60, 1],
                      [1e60, 1e-60, 1e200]]).reshape(-1, 1, 3)
    for p in sizes:
        for q in sizes:
            w, _ = M.eliminate(b * p)
            x = M.back_substitute(w, y * q)
            expected = np.linalg.solve(D[:12, :12], (b * p)[:12] - D[:12, 12:] @ (y * q))
            size = np.maximum(p, q)[0]
            size[size == 0] = 1
            np.testing.assert_allclose(x[:12] / size, expected / size, atol=1e-5)
            np.testing.assert_array_equal(x[12:], y * q)


@pytest.mark.filterwarnings("ignore:cudss")  # the stand-in does not match rows
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_substitution_with_wide_right_hand_sides_stays_in_range(dtype):
    """The entries of b fit into the type of the factors, but not those in between, or x."""
    wide = np.result_type(dtype, np.float64)
    t = 2.0**-51
    n = 124
    growth = np.eye(n) - np.tri(n, k=-1)
    growth[:, -1] = 1
    last = np.zeros(n)
    last[-1] = 32
    for A, b, x in (([[1, 0, 1], [-t, 1, 0], [0, -t, 0]], [t, 0, 0], [0, 0, t]),
                    (growth, np.full(n, 32), last),
                    ([[0.01]], [1e37], [1e39])):
        A = np.array(A, dtype=dtype)
        for M in (_dense.dense_lu(A), fake(A)):
            found = M.solve(np.array(b, dtype=wide))
            assert found.dtype == wide and np.isfinite(found).all()
            # The growth leaves rounding errors of numbers up to 2**128 above the last entry.
            rows = np.s_[-1:] if len(x) == n else np.s_[:]
            np.testing.assert_allclose(found[rows], x[rows], rtol=1e-6)


@pytest.mark.filterwarnings("ignore:cudss")
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_scaling_a_right_hand_side_does_not_spoil_a_solve(dtype):
    """These solves come close to the limits of the type, and need no scaling."""
    wide = np.result_type(dtype, np.float64)
    n = 130
    growth = np.eye(n) - np.tri(n, k=-1)
    growth[:, -1] = 3 / 16
    t = 2.**-51
    small = np.array([[1, 0, 0, 1, 0], [-t, 1, 0, 0, 0], [0, -t, 1, 0, 0], [0, 0, -1, 0, 0], [0, 0, 0, 0, 1 / t]])
    for A, b in ((growth, growth[:, -1]), (small, np.array([1, 0, 0, 0, 1 / t]))):
        b, A = b.astype(wide), A.astype(dtype)
        partial = fake(A, len(A) // 2)
        for M in (_dense.dense_lu(A), fake(A), partial.with_schur_solver(_dense.dense_lu(partial.S))):
            x = M.solve(b)
            assert np.isfinite(x).all()
            # The others are rounding errors of numbers up to 2**127.
            np.testing.assert_allclose(x[-1], 1, rtol=1e-6)
            if len(A) == 5:
                np.testing.assert_allclose(x, [0, 0, 0, 1, 1], atol=1e-6)


@pytest.mark.filterwarnings("ignore:cudss")
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_overflow_in_one_part_keeps_the_others(dtype):
    n = 80
    growth = np.eye(n) - np.tri(n, k=-1)
    growth[:, -1] = 1
    A = sparse.block_diag(([[2.**-45]], 2.**45 * growth), format="csr", dtype=dtype)
    b = np.r_[2.**-45, np.full(n, 2.**50)].astype(np.result_type(dtype, np.float64))
    for M in (_dense.dense_lu(A), fake(A)):
        np.testing.assert_allclose(M.solve(b)[[0, -1]], [1, 32], rtol=1e-6)


def test_tensors_with_strides_and_duplicates():
    A = matrix(20)
    twice = torch.from_numpy(np.repeat(A.data, 2))
    ptr, col = torch.from_numpy(A.indptr), torch.from_numpy(A.indices)
    row = torch.from_numpy(np.repeat(np.arange(20), np.diff(A.indptr)))
    strided = (torch.sparse_csr_tensor(ptr, col, twice[::2], size=(20, 20), check_invariants=True),
               torch.sparse_coo_tensor(torch.stack((row, col)), twice[::2], size=(20, 20),
                                       check_invariants=True).coalesce())
    x = fake(A).solve(np.ones(20))
    for T in strided:
        np.testing.assert_allclose(fake(T).solve(np.ones(20)), x, rtol=1e-12)
        np.testing.assert_allclose(_dense.dense_lu(T).solve(np.ones(20)), x, rtol=1e-12)

    index = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]])
    values = torch.tensor([1e8, 2, -1e8, 1], dtype=torch.float32)
    T = torch.sparse_coo_tensor(index, values, (2, 2), check_invariants=True)  # 1e8 + 2 is not a single precision number
    for solver in (fake, _dense.dense_lu):
        M = solver(T)
        assert M.dtype == np.float32
        np.testing.assert_array_equal(M.solve(np.ones(2)), [0.5, 1])


@pytest.mark.parametrize("dtype", DTYPES)
def test_sorted_csr_tensors_are_not_sorted_again(monkeypatch, dtype):
    """Sorting takes several times the memory of the matrix, too much for a dense S on a GPU."""
    A = matrix(30, dtype)
    T = torch.from_numpy(A.toarray()).to_sparse_csr()
    expected = fake(A, 12).S

    def sort(*args, **kwargs):
        raise AssertionError("sorted the entries")

    monkeypatch.setattr(torch, "sparse_coo_tensor", sort)
    M = fake(T, 12)
    assert expected is not None and M.S is not None
    np.testing.assert_allclose(M.S.to_dense(), expected.to_dense(), rtol=tolerance(dtype))
    x = M.with_schur_solver(_dense.dense_lu(M.S)).solve(np.ones(30))
    whole = fake(T)
    T.values().zero_()  # the factors keep their own copy
    assert whole._handle is not None and whole._handle._arrays[2].all()
    np.testing.assert_allclose(whole.solve(np.ones(30)), x, atol=tolerance(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_finite_entries_are_checked_in_parts(monkeypatch, dtype):
    sizes = []
    isfinite = torch.isfinite

    def count(part):
        sizes.append(part.numel())
        return isfinite(part)

    for module in (_direct, _dense):
        monkeypatch.setattr(module, "_CHUNK", 1000)
    monkeypatch.setattr(torch, "isfinite", count)
    D = torch.from_numpy(rhs(90, 90, dtype)) + 20 * torch.eye(90)
    for A in (D, D.T, D.to_sparse_csr()):
        _dense.dense_lu(A)
        _direct.csr_tensor(A, CPU)
        assert sizes and max(sizes) <= 1000
    for place in ((0, 0), (45, 7), (89, 89)):
        for bad in (np.nan, np.inf):
            broken = D.clone()
            broken[place] = bad
            for A in (broken, broken.T, broken.to_sparse_csr()):
                for solver in (_dense.dense_lu, lambda A: _direct.csr_tensor(A, CPU)):
                    with pytest.raises(ValueError, match="NaN"):
                        solver(A)
    assert _direct._all_finite(torch.zeros(0, 3)) and _direct._all_finite(torch.zeros(3, 0))


@pytest.mark.parametrize("dtype", DTYPES)
def test_dense_matrix_in_parts(monkeypatch, dtype):
    """Row by row or at once, without the copies of Tensor.to_dense."""
    for n in (0, 1, 2, 30):
        A = matrix(n, dtype).tolil()
        A[n // 2:n // 2 + 2] = 0
        T = _direct.csr_tensor(sparse.csr_matrix(A), CPU)
        for size in (1, 100, 2**20):
            monkeypatch.setattr(_dense, "_CHUNK", size)
            np.testing.assert_array_equal(_dense._to_dense(T), A.toarray())
    monkeypatch.setattr(torch.Tensor, "to_dense", None)
    A = matrix(30, dtype)
    b = rhs(30, 2, dtype)
    for value in (A, torch.from_numpy(A.toarray()).to_sparse_csr()):
        np.testing.assert_allclose(A @ _dense.dense_lu(value).solve(b), b, atol=tolerance(dtype))
    A.data[-1] = np.inf
    for value in (A, torch.from_numpy(A.toarray()).to_sparse_csr()):
        with pytest.raises(ValueError, match="infs or NaNs"):
            _dense.dense_lu(value)
        with contextlib.suppress(RuntimeError):
            _dense.dense_lu(value, check_finite=False)


@pytest.mark.parametrize("dtype", DTYPES)
def test_dense_tensors_stay_dense(monkeypatch, dtype):
    A = matrix(30, dtype).toarray()
    T = torch.from_numpy(A.copy())
    monkeypatch.setattr(torch.Tensor, "to_sparse_csr", None)
    b = rhs(30, 2, dtype)
    for value, D in ((T, A), (T.T, A.T), (T.conj().T, A.conj().T)):
        np.testing.assert_allclose(D @ _dense.dense_lu(value).solve(b), b, atol=tolerance(dtype))
    np.testing.assert_array_equal(T, A)
    assert _dense.dense_lu(torch.eye(3, dtype=torch.int32)).dtype == np.float64
    for wrong, text in ((T[:, :20], "square"), (T[0], "2-D"), (T / 0, "infs or NaNs"),
                        (T.clone().requires_grad_(), "autograd")):
        with pytest.raises(ValueError, match=text):
            _dense.dense_lu(wrong)


def test_csr_tensors_in_any_order():
    ptr, col = torch.tensor([0, 0, 2, 4, 5, 8]), torch.tensor([3, 1, 2, 2, 0, 0, 2, 4])
    values = torch.tensor([1.0, 2, 3, 4, 5, 6, 7, 8])
    T = _direct.csr_tensor(torch.sparse_csr_tensor(ptr, col, values, (5, 5), check_invariants=False), CPU)
    assert T.crow_indices().tolist() == [0, 0, 2, 3, 4, 7]
    assert T.col_indices().tolist() == [1, 3, 2, 0, 0, 2, 4]
    assert T.values().tolist() == [2, 1, 7, 5, 6, 7, 8]
    for columns, increasing in (([1, 3, 0, 2, 4, 0, 2, 4], True), ([1, 1, 0, 2, 4, 0, 2, 4], False),
                                ([1, 3, 0, 2, 4, 0, 4, 2], False)):
        assert _direct._increasing(ptr, torch.tensor(columns)) == increasing
    assert _direct._increasing(torch.zeros(4, dtype=torch.int32), torch.zeros(0, dtype=torch.int32))


@pytest.mark.filterwarnings("ignore:ComplexHalf")
def test_half_precision_matrices():
    values = torch.tensor([[2, 1j], [0, 4]], dtype=torch.complex64)
    for T in (values.to(torch.complex32), values.to(torch.complex32).to_sparse_coo()):
        M = _dense.dense_lu(T)
        assert M.dtype == np.complex128
        np.testing.assert_allclose(values.numpy() @ M.solve(np.ones(2)), 1)
    assert _dense.dense_lu(torch.eye(2, dtype=torch.float16)).dtype == np.float64


def test_a_default_device_does_not_matter():
    A = matrix(20)
    torch.set_default_device("meta")
    try:
        M = fake(A, 12)
        x = M.with_schur_solver(_dense.dense_lu(M.S)).solve(np.ones(20))
        T = fake(torch.from_numpy(A.toarray())).solve(np.ones(20))
    finally:
        torch.set_default_device(None)
    np.testing.assert_allclose(A @ x, 1)
    np.testing.assert_allclose(T, x)


def test_import_with_another_default_device():
    code = ("import torch; torch.set_default_device('meta'); from schurilu.gpu import dense_lu; "
            "import numpy; print(dense_lu(2 * numpy.eye(2)).solve(numpy.ones(2)))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["[0.5", "0.5]"]


def test_storage_of_prepared_factors():
    A = fd3d(8, 8)
    M = sip.GeMSLR(A, block_method=lambda B: sip.ilut(B), last_method=lambda B: sip.ilut(B))
    assert M.factor.nnz_ilu == sum(s.factor.nnz for s in M.factor._solvers) > 0
    assert M.factor.nnz == M.factor.nnz_ilu + M.factor.nnz_lowrank
    assert "nnz_ilu" in repr(M.factor)

    def two_level(B):
        P = sip.ilut(B, nB=1)
        return P.with_schur_solver(sip.ilut(P.factor.S))

    class Diagonal:
        backend = "parallel"

        def __init__(self, B):
            self.factor = B.diagonal()
            self.nnz = len(self.factor)

        def solve(self, b):
            return b / self.factor

    small = np.array([[2.0, -1], [-1, 2]])
    M = sip.GeMSLR(small, [0, 1], [0, 2], last_method=two_level)
    assert M.factor.nnz_ilu == 2 and factor_nnz(M) == 4
    M = si.GeMSLR(np.diag([2.0, 4]), [0, 1], [0, 2], last_method=Diagonal, backend="python")
    assert M.nnz_ilu == M.nnz == 2


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_dense_lu_rejects_nan_before_it_takes_memory(monkeypatch, dtype):
    A = sparse.csr_matrix((np.array([np.nan], dtype), ([0], [0])), shape=(50000, 50000))
    monkeypatch.setattr(torch, "zeros", None)
    with pytest.raises(ValueError, match="NaN"):
        _dense.dense_lu(A)


@pytest.mark.parametrize("dtype", [np.float64, np.longdouble])
def test_unused_storage_can_hold_nan(dtype):
    A = sparse.csr_matrix(([2, 4, np.nan], [0, 1, 0], [0, 1, 3]), shape=(2, 2), dtype=dtype)
    A.indptr[-1] = 2
    for M in (_dense.dense_lu(A), fake(A)):
        np.testing.assert_array_equal(M.solve(np.ones(2)), [0.5, 0.25])


def test_eliminate_and_back_substitute_belong_together():
    A = matrix(20)
    M, other = fake(A, 12), fake(2 * A, 12)
    w, g = M.eliminate(np.ones(20))
    assert M.back_substitute(w, g).shape == (20,)
    wrong: Any
    for wrong in (other.eliminate(np.ones(20))[0], (w.rows, w.like), None):
        with pytest.raises(ValueError, match="w must come from eliminate of the same"):
            M.back_substitute(wrong, g)


def test_stored_entries():
    A = matrix(30)
    whole, partial, none = fake(A), fake(A, 18), fake(A, 0)
    S = partial.S.values().numel()
    assert partial.nnz == partial._handle.lu_nnz + S
    assert whole.nnz == whole._handle.lu_nnz and none.nnz == A.nnz
    dense = _dense.dense_lu(partial.S)
    assert factor_nnz(partial.with_schur_solver(dense)) == partial.nnz - S + 12 * 12
    with pytest.raises(TypeError, match="storage is unknown"):
        factor_nnz(partial.with_schur_solver(lambda g: g))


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
    for device in ("meta", "mps"):    # an Apple GPU has matrices and preconditioners, no direct solver
        for call in (_dense.dense_lu, _cudss.cudss, si.GeMSLR):
            with pytest.raises(ValueError, match="'cpu' or 'cuda'"):
                call(A, device=device)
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
    pytest.importorskip("nvmath")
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


def test_gemslr_takes_tensors(cpu_as_gpu):
    A = fd3d(8, 8)
    b = np.ones(64)
    T = torch.from_numpy(A.toarray())
    options: Any
    for options in (dict(), dict(device="cuda")):
        expected = si.GeMSLR(A, **options).solve(b)
        for tensor in (T, T.to_sparse_csr(), T.to_sparse_coo()):
            M = si.GeMSLR(tensor, **options)
            assert sparse.issparse(M.A_orig) and (M.device is None) == (not options)
            np.testing.assert_array_equal(M.solve(b), expected)
    with pytest.raises(TypeError, match="takes tensors only"):
        si.GeMSLR(A, device="cuda").to_linear_operator()


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_gemslr_with_a_users_solver_on_the_device(cpu_as_gpu, dtype):
    """It can overwrite its input, return the same storage again and compute in another type."""
    A = sparse.csr_matrix(fd3d(8, 8), dtype=dtype)

    class Solver:
        device = "cuda"

        def __init__(self, block):
            assert block.shape == block.tensor.shape and block.tensor.layout == torch.sparse_csr
            self.inverse = torch.linalg.inv(block.tensor.to_dense().to(torch.complex128))
            if not block.tensor.is_complex():
                self.inverse = self.inverse.real
            self.out = None

        def solve(self, b):
            x = self.inverse @ b.to(self.inverse.dtype)
            b.zero_()
            if self.out is None or self.out.shape != x.shape:
                self.out = torch.empty_like(x)
            return self.out.copy_(x)

    options: Any = dict(device="cuda", nlev=3, rank_k=64)
    M = si.GeMSLR(A, block_method=Solver, last_method=Solver, **options)
    b = rhs(64, 2, dtype)
    for x in (M.solve(b), M.solve(torch.from_numpy(b)).numpy()):
        assert x.dtype == dtype
        np.testing.assert_allclose(A @ x, b, atol=100 * tolerance(dtype))
    bad: Any
    for bad, message in ((lambda b: b.numpy(), "must return a tensor"),
                         (lambda b: b[:, :0], "must return a tensor"),
                         (lambda b: b * 1j, "returned complex values")):
        if message.endswith("complex values") and np.dtype(dtype).kind == "c":
            continue
        with pytest.raises(TypeError, match=message):
            class Bad(Solver):
                solve = staticmethod(bad)
            si.GeMSLR(A, last_method=Bad, **options)


@pytest.mark.parametrize("where", ["solve", "_solve"])
@pytest.mark.parametrize("derived", [False, True])
def test_gemslr_with_a_replaced_solve(cpu_as_gpu, derived, where):
    """The solve that a user gives our solver can return the same storage again."""
    def method(block):
        M = _dense.dense_lu(block)
        solve, buffer = getattr(M, where), torch.empty(1, 1, dtype=torch.float64)

        def cached(b):
            return buffer.copy_(solve(b))

        if derived:
            M.__class__ = type("Derived", (type(M),), {where: staticmethod(cached)})
        else:
            setattr(M, where, cached)
        return M

    A = np.array([[2., -1], [0, 2]])
    M = si.GeMSLR(A, [0, 1], [0, 1, 2], rank_k=0, device="cuda", block_method=method)
    assert M.solve(torch.tensor([1., 2], dtype=torch.float64)).tolist() == [1, 1]


def test_gemslr_with_a_wrapper_around_our_solve(cpu_as_gpu):
    """It passes on the attributes of the method, but returns the same storage each time."""
    class Cached:
        def __init__(self, solve):
            self.solve, self.buffer = solve, torch.empty(1, 1, dtype=torch.float64)

        def __getattr__(self, name):
            return getattr(self.solve, name)

        def __call__(self, b):
            return self.buffer.copy_(self.solve(b))

    def method(block):
        M: Any = _dense.dense_lu(block)
        M.solve = Cached(M.solve)
        return M

    A = np.array([[2., -1], [0, 2]])
    M = si.GeMSLR(A, [0, 1], [0, 1, 2], rank_k=0, device="cuda", block_method=method)
    assert M.solve(torch.tensor([1., 2], dtype=torch.float64)).tolist() == [1, 1]


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_gemslr_with_direct_solvers_of_another_precision(cpu_as_gpu, dtype):
    A = sparse.csr_matrix(fd3d(6, 6), dtype=dtype)
    b = rhs(36, 2, dtype)

    def double(block):
        return _dense.dense_lu(block.tensor.to(torch.promote_types(block.tensor.dtype, torch.float64)))

    M = si.GeMSLR(A, device="cuda", rank_k=36, block_method=double, last_method=double, **options(2))
    x = M.solve(b)
    assert x.dtype == dtype
    np.testing.assert_allclose(A @ x, b, atol=1e-4)
    with pytest.raises(TypeError, match="returned complex values"):
        si.GeMSLR(fd3d(6, 6), device="cuda", last_method=lambda C: _dense.dense_lu(C.tensor * 1j))


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_single_precision_gemslr_keeps_large_corrections(cpu_as_gpu, dtype):
    """C is nearly singular but A is not. The largest eigenvalue sets the limit for dropping others."""
    rng = np.random.default_rng(0)
    B = sparse.diags([4.0, -1, -1], [0, 1, -1], shape=(60, 60))
    w = rng.uniform(0.2, 0.5, 39)
    C = sparse.diags([np.r_[w, 0] + np.r_[0, w] + 1e-3, -w, -w], [0, 1, -1])
    E = sparse.random(40, 60, 0.1, random_state=rng)
    A = sparse.csr_matrix(sparse.bmat([[B, -E.T], [E, C]]), dtype=dtype)
    x = np.ones(100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = si.GeMSLR(A, device="cuda", p=np.arange(100), lev_ptr=np.array([0, 60, 100]),
                      rank_k=40, arnoldi_maxiter=100)
    np.testing.assert_allclose(M.solve(A @ x), x, atol=0.02)


def test_gemslr_checks_the_methods(cpu_as_gpu):
    A = fd3d(8, 8)
    name: Any = "superlu"
    with pytest.raises(TypeError, match="block_method must be a function"):
        si.GeMSLR(A, block_method=name)
    with pytest.raises(TypeError, match="last_method must return an object with a solve"):
        si.GeMSLR(A, last_method=lambda C: C)
    with pytest.raises(ValueError, match="block_method must return a solver of shape"):
        si.GeMSLR(A, block_method=lambda B: exact_lu(sparse.identity(3, format="csr")))
    with pytest.raises(ValueError, match="last_method must return a solver whose device is cpu"):
        si.GeMSLR(A, device="cuda", last_method=lambda C: exact_lu(C._matrix))
    for method in (exact_lu, si.iluc, si.ilutp):
        with pytest.raises(TypeError, match="expected a matrix on the CPU, got one on cpu"):
            si.GeMSLR(A, device="cuda", last_method=method)
    with pytest.raises(TypeError) as caught:
        si.GeMSLR(A, device="cuda", block_method=np.asarray)
    assert "Factor it with a method for the GPU" in str(caught.value)
    M = si.GeMSLR(A, device="cuda", block_method=_dense.dense_lu, last_method=fake)
    assert isinstance(M.levels[0]["ilu_B"], _dense.DenseLU)


@pytest.mark.parametrize("dtype", DTYPES)
def test_with_gpu_matrices(cpu_as_gpu, dtype):
    """The solvers take the matrices of sip.SpMV, FGMRES takes the solvers, and ILU solves blocks."""
    A = fd3d(6, 6, 6, dtype=dtype)
    G: Any = GpuMatrix(A, device="cpu")
    b = torch.from_numpy(rhs(216, 3, dtype))
    tol = 10 * np.finfo(dtype).eps ** 0.8
    partial = fake(G, 150)
    methods = (si.ilu0, si.iluk, si.ilut, si.fsai0)
    for M in (fake(G), _dense.dense_lu(G), partial.with_schur_solver(_dense.dense_lu(partial.S)),
              si.GeMSLR(G, rank_k=5, **options(2)),
              *(si.GeMSLR(G, block_method=f, last_method=f, rank_k=5, **options(2)) for f in methods)):
        for right in (b, b[:, 0]):
            x, info = si.fgmres(G, right, M=M, tol=tol)
            assert not np.any(info) and x.shape == right.shape
            assert (G @ x - right).norm() < 20 * tol * right.norm()
