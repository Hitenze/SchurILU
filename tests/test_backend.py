import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy import linalg
from scipy.sparse import csr_matrix

import schurilu as si
from schurilu.utils import fd3d

BACKENDS = ["python", "cpp"] if si.backend.compiled_available() else ["python"]


@pytest.mark.parametrize("name", BACKENDS)
def test_factor_backend_and_mutation(name):
    A = np.array([[3., 1.], [1., 3.]], np.float32)
    with si.use_backend(name):
        M = si.ilu0(A)
    assert M.backend == name
    b = np.array([1., 2.])
    np.testing.assert_allclose(M(b), [.125, .625], rtol=2e-6)
    M.D[0] *= 2
    M.L.data[0] += 1
    M.U.data = M.U.data / 2
    L, U = M.to_complete()
    np.testing.assert_allclose(M(b), [7 / 12, .25], rtol=2e-6)
    np.testing.assert_allclose(L @ (U @ M(b)), b, rtol=2e-6)


@pytest.mark.parametrize("name", BACKENDS)
def test_reciprocal_diagonal_shapes_in_solve_and_krylov(name):
    A = np.array([[2., 1.], [1., 3.]])
    b = np.array([1., 2.])
    M = si.ilu0(A, backend=name)
    M.D = M.D.tolist()
    np.testing.assert_allclose(M.solve(b), [.2, .6], rtol=1e-15)
    M.D = np.asarray(M.D)[:, None]
    np.testing.assert_allclose(M.solve(b), [.2, .6], rtol=1e-15)
    x, info = si.fgmres(A, b, M=M, backend=name, maxiter=1, tol=1e-13)
    assert info == 0
    np.testing.assert_allclose(A @ x, b, atol=1e-13, rtol=0)
    L, U = M.to_complete()
    np.testing.assert_allclose((L @ U).toarray(), A, rtol=1e-15)


@pytest.mark.parametrize("name", BACKENDS)
def test_partial_factors_from_wide_indices(name):
    A = fd3d(4, 4, 1)
    A.indptr = A.indptr.astype(np.int64)
    A.indices = A.indices.astype(np.int64)
    M = si.ilut(A, nB=10, dtype=np.float32, backend=name)
    for block in (M.L, M.U, M.S, M.E, M.F):
        block.check_format(full_check=True)
        assert block.dtype == np.float32
        assert block.indptr.dtype == block.indices.dtype == np.int32
    np.testing.assert_array_equal(M.E.toarray(), M.L[10:, :10].toarray())
    np.testing.assert_array_equal(M.F.toarray(), M.U[:10, 10:].toarray())
    assert A.indices.dtype == A.indptr.dtype == np.int64


def test_factor_storage_respects_scipy_dtype_support():
    A = csr_matrix(np.eye(2))
    A.data = A.data.astype(np.float16)
    try:
        csr_matrix((A.data, A.indices, A.indptr), shape=A.shape, dtype=A.dtype)
    except ValueError:
        with pytest.raises(ValueError, match="float16"):
            si.ilu0(A, backend="python")
    else:
        assert si.ilu0(A, backend="python").dtype == A.dtype


@pytest.mark.skipif(not si.backend.compiled_available(), reason="requires two backends")
def test_backend_is_task_local():
    async def check(name):
        with si.use_backend(name):
            await asyncio.sleep(0)
            assert si.get_backend() == name
            with si.use_backend("auto"):
                assert si.get_backend() == "cpp"
            assert si.get_backend() == name

    async def tasks():
        await asyncio.gather(check("cpp"), check("python"))

    before = si.get_backend()
    asyncio.run(tasks())
    assert si.get_backend() == before


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("factor", [si.ilu0, si.iluk, si.iluc, si.ilut, si.ilutp,
                                     si.fsai0, si.arms, si.GeMSLR])
def test_explicit_factor(name, factor):
    A = fd3d(4, 4, 1)
    options = dict(p=np.arange(16), lev_ptr=[0, 12, 16], rank_k=2) if factor is si.GeMSLR else {}
    outer = "python" if name == "cpp" else "auto"
    with si.use_backend(outer):
        M = factor(A, backend=name, **options)
        assert M.backend == name
        if factor is si.GeMSLR:
            assert M.levels[0]["ilu_B"].backend == M.levels[1]["ilu_C"].backend == name
        assert si.get_backend() == ("python" if name == "cpp" else BACKENDS[-1])
    b = np.ones(16)
    for backend in BACKENDS:
        x, info = si.fgmres(A, b, M=M, backend=backend, tol=1e-9)
        assert info == 0
        assert np.linalg.norm(A @ x - b) <= 1e-9 * np.linalg.norm(b)
        assert M.backend == name


@pytest.mark.parametrize("name", BACKENDS)
def test_nested_armsc(name):
    with si.use_backend("python" if name == "cpp" else "auto"):
        M = si.arms(fd3d(7, 7, 1), variant="armsc", tol_ind=.9, last="ilut", backend=name)
        assert M.levels and M.backend == M.last.backend == name
        for level in M.levels:
            assert level.lower.backend == level.upper.backend == name


def test_process_default_and_temporary_selection(monkeypatch):
    monkeypatch.setattr(si.backend, "_default", "invalid")
    with pytest.raises(ValueError, match="backend"):
        si.get_backend()
    si.set_backend("python")
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(ZeroDivisionError), si.use_backend("auto"):
            assert si.get_backend() == BACKENDS[-1]
            assert pool.submit(si.get_backend).result() == "python"
            raise ZeroDivisionError
        assert si.get_backend() == "python"
        si.set_backend("auto")
        assert pool.submit(si.get_backend).result() == BACKENDS[-1]


@pytest.mark.parametrize("fn,args", [
    (si.ilu0, ()), (si.ilutp, ()), (si.arms, ()), (si.fsai0, ()), (si.GeMSLR, ()),
    (si.ddpq, ()), (si.rcm, ()), (si.amd, ()), (si.nested_dissection, ()),
    (si.permute, ([1, 0],)), (si.fgmres, ([1., 1.],)), (si.fgmrez, ([1., 1.],)),
    (si.pcg, ([1., 1.],)), (si.planczos, ([1., 1.],)), (si.arnoldi, (2,)),
])
def test_explicit_cpp_does_not_fall_back(monkeypatch, fn, args):
    monkeypatch.setattr(si.backend, "_core", None)
    monkeypatch.setattr(si.backend, "_default", "cpp")
    with pytest.raises(ImportError):
        fn(np.eye(2), *args)
    with si.use_backend("python"), pytest.raises(ImportError):
        fn(np.eye(2), *args, backend="cpp")
    with pytest.raises(ValueError, match="backend"):
        fn(np.eye(2), *args, backend="bad")


def test_extended_precision_backend():
    A = np.eye(3, dtype=np.longdouble)
    if A.dtype == np.dtype(np.float64):
        M = si.ilu0(A, backend="auto")
        assert M.backend == BACKENDS[-1]
        np.testing.assert_array_equal(M.solve(np.ones(3)), np.ones(3))
        return
    assert si.ilu0(A, backend="auto").backend == "python"
    if si.backend.compiled_available():
        with pytest.raises(TypeError, match="dtype"):
            si.ilu0(A, backend="cpp")


@pytest.mark.skipif(not si.backend.compiled_available(), reason="requires compiled factors")
@pytest.mark.parametrize("indices", [[1, 0, 1], [0, 0, 1]])
def test_factor_input_canonicalization(indices):
    p = np.array([0, 2, 3], np.int32)
    j = np.array(indices, np.int32)
    a = np.array([2., 1., 3.])
    A = csr_matrix((a, j, p), shape=(2, 2))
    M = si.ilu0(A, backend="cpp")
    np.testing.assert_allclose(M.solve(np.ones(2)), linalg.solve(A.toarray(), np.ones(2)))
    with pytest.raises(ValueError, match="canonical"):
        si.backend._core.ilu0(p, j, a, 2, 2, False)
