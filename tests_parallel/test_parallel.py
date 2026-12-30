import warnings
from typing import Any

import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
from schurilu import parallel
from schurilu.utils import fd3d


def poisson(m, dtype=np.float64):
    line = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(m, m))
    return sparse.kronsum(line, line, format="csr").astype(dtype)


def assert_csr(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    for name in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def assert_factor(f, ref):
    np.testing.assert_array_equal(f.D, ref.D)
    assert f.n_pivot_replaced == ref.n_pivot_replaced
    assert f.first_pivot_replaced == ref.first_pivot_replaced
    for name in ("L", "U", "S", "E", "F"):
        if getattr(ref, name) is None:
            assert getattr(f, name) is None
        else:
            assert_csr(getattr(f, name), getattr(ref, name))


@pytest.mark.parametrize("name", ["ilu0", "iluk", "ilut"])
@pytest.mark.parametrize("ordering", ["wavefront", "multicolor", "nd"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("partial", [False, True])
def test_factor_and_solve(name, ordering, dtype, partial):
    A = poisson(25, dtype)
    if np.issubdtype(dtype, np.complexfloating):
        A.data[::3] += .17j
    k = 496 if partial else A.shape[0]
    kw = {"nB": k, "modified": partial}
    if name != "ilu0":
        kw["lfil"] = [1, 2, 1] if name == "iluk" else [6, 3, 5]
    if name == "ilut":
        kw.update(droptol=[.01, .02, .03], drop_lower="coefficient", row_scale="l2")
    with warnings.catch_warnings(record=True) as actual:
        warnings.simplefilter("always")
        M = getattr(parallel, name)(A, **kw, ordering=ordering)
    p = M.p
    np.testing.assert_array_equal(np.sort(p), np.arange(len(p)))
    np.testing.assert_array_equal(p[k:], np.arange(k, len(p)))
    if ordering == "wavefront":
        np.testing.assert_array_equal(p, np.arange(len(p)))
    else:
        assert np.any(p != np.arange(len(p)))
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        ref = getattr(si, name)(A[p][:, p], **kw, backend="cpp")
    assert [(w.category, str(w.message)) for w in actual] == [
        (w.category, str(w.message)) for w in expected
    ]
    assert_factor(M.factor, ref)
    B = np.random.default_rng(5).normal(size=(len(p), 5)).astype(dtype)
    X = np.column_stack([ref.solve(b) for b in B[p].T])
    np.testing.assert_array_equal(M.solve(B)[p], X)
    np.testing.assert_array_equal(M(B[:, 0])[p], X[:, 0])


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", ["ilu0", "iluk", "ilut"])
@pytest.mark.parametrize("ordering", ["wavefront", "nd"])
def test_factor_with_zero_rows(name, ordering):
    A = poisson(25, float).tolil()
    A[[3, 200, 480]] = 0
    A = A.tocsr()
    M = getattr(parallel, name)(1e6 * A, ordering=ordering)
    assert_factor(M.factor, getattr(si, name)(1e6 * A[M.p][:, M.p], backend="cpp"))
    assert M.factor.n_pivot_replaced == 3


@pytest.mark.usefixtures("two_threads")
@pytest.mark.parametrize("ordering", ["wavefront", "multicolor", "nd"])
@pytest.mark.parametrize("drop_lower", ["coefficient", "multiplier"])
def test_ilut_does_not_depend_on_units(ordering, drop_lower):
    A = poisson(60)
    M = parallel.ilut(A, ordering=ordering, drop_lower=drop_lower)
    for c in (2.**-20, 2.**20):
        N = parallel.ilut(c * A, ordering=ordering, drop_lower=drop_lower)
        assert_csr(N.factor.L, M.factor.L)
        assert_csr(N.factor.U, c * M.factor.U)
        np.testing.assert_array_equal(c * N.factor.D, M.factor.D)


@pytest.mark.usefixtures("two_threads")
@pytest.mark.parametrize("method", ["iluk", "ilut"])
def test_fill_creates_a_new_predecessor(method):
    block = sparse.csr_matrix([[4., 2., 0.], [1., 3., 1.], [2., 0., 4.]])
    A = sparse.block_diag([block] * 512, format="csr")
    kw = {"lfil": 2} if method == "iluk" else {"droptol": 0}
    M = getattr(parallel, method)(A, **kw)
    ref = getattr(si, method)(A, backend="cpp", **kw)
    assert ref.L[2, 1] != 0
    assert M.setup_widths[0].tolist() == [512] * 3
    assert_factor(M.factor, ref)
    b = np.linspace(0, 2, A.shape[0])
    np.testing.assert_allclose(A @ M(b), b, atol=1e-15, rtol=1e-15)


def test_torch_cpu():
    A = poisson(16)
    b = torch.arange(A.shape[0] * 6, dtype=torch.float64).reshape(-1, 6)[:, ::2]
    M = parallel.ilu0(torch.from_numpy(A.toarray()), ordering="multicolor")
    assert M.solve(b).dtype == b.dtype
    np.testing.assert_array_equal(M.solve(b).numpy(), M.solve(b.numpy()))
    torch.testing.assert_close(M.solve(b[:, 0]), M(b)[:, 0], rtol=0, atol=0)
    assert M.solve(b[:, :1]).shape == (len(b), 1)
    assert M.solve(b[:, :0]).shape == (len(b), 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_fsai(dtype):
    A = poisson(33, dtype)
    if np.issubdtype(dtype, np.complexfloating):
        A.data[A.indices > np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))] += .01j
        A = ((A + A.conj().T) / 2).tocsr()
    M = parallel.fsai0(A)
    ref = si.fsai0(A, backend="cpp")
    assert_csr(M.factor.L, ref.L)
    b = np.linspace(0, 2, A.shape[0]).astype(dtype)
    np.testing.assert_array_equal(M(b), ref.solve(b))


@pytest.mark.parametrize("name,kw", [
    ("GeMSLR", {"nlev": 3, "rank_k": 3, "theta": .5, "ilu_type": "iluk", "partition": "auto"}),
    ("arms", {"variant": "itsol", "nlev": 3, "bsize": 10}),
    ("arms", {"variant": "armsc", "nlev": 3, "last": "ilut", "tol_ind": .8}),
])
def test_multilevel(name, kw):
    A = poisson(25)
    ref = getattr(si, name)(A, backend="cpp", **kw)
    b = np.linspace(0, 2, A.shape[0])
    expected = ref.solve(b)
    before = torch.get_num_threads()
    try:
        for threads in (1, 2, 4):
            torch.set_num_threads(threads)
            M = getattr(parallel, name)(A, **kw)
            assert M.factor.nlev > 1
            np.testing.assert_array_equal(M.solve(b), expected)
    finally:
        torch.set_num_threads(before)
    x, info = si.fgmres(A, b, M=M, tol=1e-9, maxiter=100)
    assert info == 0
    assert np.linalg.norm(A @ x - b) <= 1e-9 * np.linalg.norm(b)


MULTILEVEL = [
    ("GeMSLR", {"nlev": 3, "rank_k": 3, "theta": .5, "ilu_type": "iluk", "partition": "auto"}),
    ("GeMSLR", {"nlev": 2, "rank_k": 2, "ilu_type": "ilut"}),
    ("arms", {"variant": "itsol", "nlev": 3, "bsize": 10}),
    ("arms", {"variant": "armsc", "nlev": 3, "last": "ilut", "tol_ind": .8}),
]


@pytest.mark.parametrize("name,kw", MULTILEVEL)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_multilevel_every_dtype(name, kw, dtype):
    A = fd3d(11, 12, 10, dtype=dtype)  # n = 1320
    if np.issubdtype(dtype, np.complexfloating):
        A.data[::4] += .1j
    b = np.linspace(-1, 2, A.shape[0]).astype(dtype)
    expected = getattr(si, name)(A, backend="cpp", **kw).solve(b)
    before = torch.get_num_threads()
    try:
        for threads in (1, 4):
            torch.set_num_threads(threads)
            M = getattr(parallel, name)(A, **kw)
            assert M.factor.nlev >= 1  # at least one reduction level
            np.testing.assert_array_equal(M.solve(b), expected)
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize("variant", ["itsol", "armsc"])
def test_deep_arms_on_a_small_stack(variant):
    # About 1100 levels: more than Python's recursion limit, and a nested
    # native solve would overflow the 256 KiB thread stack used here.
    import threading

    n = 2200
    A = sparse.diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    kw: dict[str, Any]
    if variant == "itsol":
        kw = dict(nlev=10**6, bsize=1, tol_dd=1.0, scale=False)
    else:
        kw = dict(variant="armsc", nlev=10**6, droptol=0.0, lfil=n, tol_ind=0.9, last="ilut")
    b = np.arange(1.0, n + 1)
    expected = si.arms(A, backend="cpp", **kw).solve(b)
    before = torch.get_num_threads()
    old = threading.stack_size(256 * 1024)
    try:
        for threads in (1, 2, 4):
            torch.set_num_threads(threads)
            M = parallel.arms(A, **kw)
            assert M.factor.nlev > 1000
            out: dict[str, Any] = {}
            t = threading.Thread(target=lambda: out.update(x=M.solve(b)))
            t.start()
            t.join()
            np.testing.assert_array_equal(out["x"], expected)
    finally:
        threading.stack_size(old)
        torch.set_num_threads(before)
