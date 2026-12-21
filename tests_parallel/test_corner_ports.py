"""The 2026-12 corner fixes from main, checked on the parallel paths.

D. MILU(0) and ILU(k) keep the row sum and the smallest level of each U row; the
   parallel kernels store them per row. Long pivot rows take the lookup path.
B. The pure-Python FGMRES follows the compiled tiled sums for n >= 65536, so the
   three paths (Python, serial C++, parallel at any thread count) agree.
"""
import warnings

import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
from schurilu import parallel

THREADS = (1, 2, 4)


def _scipy_matvec_fuses():
    a = 1 + 2.0 ** -27
    y = sparse.csr_matrix(np.array([[1.0, a]])) @ np.array([-1.0, a])
    return y[0] != a * a - 1


EXACT = not _scipy_matvec_fuses()


def _arrow(n, seed):
    """Sparse random block with a full first row and column (a long U row)."""
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=2.0 / n, format="lil", random_state=rng)
    A[0, :] = rng.standard_normal(n)
    A[:, 0] = rng.standard_normal((n, 1))
    A = A.tocsr() + 4 * sparse.eye(n)
    A.data = np.where(A.data == 0, 1.0, A.data)
    return A.tocsr()


def _arrows(blocks=40, size=200, dtype=np.float64):
    """Independent arrow blocks: subtrees for ILU(k), wide wavefronts for ILU(0)."""
    A = sparse.block_diag([_arrow(size, seed) for seed in range(blocks)], format="csr")
    if np.issubdtype(dtype, np.complexfloating):
        A = A + 0.25j * sparse.diags(np.cos(np.arange(A.shape[0])))
    A = A.astype(dtype).tocsr()
    A.sort_indices()
    return A


def _factors_equal(f, g):
    np.testing.assert_array_equal(f.D, g.D)
    assert f.n_pivot_replaced == g.n_pivot_replaced
    for name in ("L", "U", "S"):
        X, Y = getattr(f, name), getattr(g, name)
        if X is None:
            assert Y is None
            continue
        np.testing.assert_array_equal(X.indptr, Y.indptr)
        np.testing.assert_array_equal(X.indices, Y.indices)
        np.testing.assert_array_equal(X.data, Y.data)


def _quiet(func, *args, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = func(*args, **kw)
    return out, sorted(str(w.message) for w in caught)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("name, kw", [
    ("ilu0", dict(modified=True)),
    ("ilu0", dict(modified=True, nB=7900)),
    ("iluk", dict(lfil=0, modified=True)),
    ("iluk", dict(lfil=1, modified=True)),
    ("iluk", dict(lfil=1, modified=True, nB=7900)),
    ("iluk", dict(lfil=0)),
    ("iluk", dict(lfil=2)),
    ("iluk", dict(lfil=[2, 1, 1], nB=7900)),
])
def test_long_pivot_rows_parallel_match_serial(name, kw, dtype):
    A = _arrows(dtype=dtype)
    b = np.cos(np.arange(A.shape[0])).astype(dtype)
    ref, ref_msgs = _quiet(getattr(si, name), A, backend="cpp", **kw)
    if name == "ilu0" or kw["lfil"] == 0:
        # Fill makes the blocks dense for lfil >= 1, too slow for the Python kernels;
        # tests/test_corner_fixes.py covers those against Python on small matrices.
        py, py_msgs = _quiet(getattr(si, name), A, backend="python", **kw)
        _factors_equal(py, ref)
        assert py_msgs == ref_msgs
    x_ref = ref.solve(b)
    before = torch.get_num_threads()
    try:
        for threads in THREADS:
            torch.set_num_threads(threads)
            M, msgs = _quiet(getattr(parallel, name), A, **kw)
            assert msgs == ref_msgs
            if threads > 1:
                assert M.setup_widths, "expected the parallel factorization"
            _factors_equal(M.factor, ref)
            np.testing.assert_array_equal(M(b), x_ref)
    finally:
        torch.set_num_threads(before)


def _grid(m):
    rng = np.random.default_rng(m)
    line = sparse.diags([-1.0, 2.2, -1.1], [-1, 0, 1], shape=(m, m))
    A = sparse.kronsum(line, line, format="csr")
    A.data *= 1 + 0.01 * rng.standard_normal(A.nnz)
    return A.tocsr()


@pytest.mark.parametrize("n", [65535, 65536, 70225])
@pytest.mark.parametrize("precondition", [False, True])
def test_python_fgmres_follows_tiled_sums(n, precondition):
    m = int(np.ceil(np.sqrt(n)))
    A = _grid(m)[:n, :n].tocsr()
    b = np.sin(np.arange(n) * 0.37)
    M = si.ilu0(A, backend="cpp") if precondition else None
    hist: dict[str, list[float]] = {}
    result: dict[str, tuple[np.ndarray, int]] = {}
    for key in ("python", "cpp"):
        hist[key] = []
        result[key] = si.fgmres(A, b, M=M, tol=1e-12, maxiter=12, restart=5,
                                callback=hist[key].append, backend=key)
    before = torch.get_num_threads()
    try:
        for threads in THREADS:
            torch.set_num_threads(threads)
            key = f"parallel{threads}"
            hist[key] = []
            PM = parallel.prepare(M, readonly=False) if precondition else None
            result[key] = si.fgmres(parallel.SpMV(A), b, M=PM, tol=1e-12, maxiter=12,
                                    restart=5, callback=hist[key].append)
    finally:
        torch.set_num_threads(before)
    for key in result:
        if key == "cpp":
            continue
        assert result[key][1] == result["cpp"][1]
        if key == "python" and not EXACT:
            np.testing.assert_allclose(result[key][0], result["cpp"][0], rtol=1e-9)
            continue
        assert hist[key] == hist["cpp"], key
        np.testing.assert_array_equal(result[key][0], result["cpp"][0])


@pytest.mark.skipif(not EXACT, reason="SciPy's sparse product fuses multiply-add here")
def test_python_fgmrez_follows_tiled_sums():
    n = 66049
    A = _grid(257)
    b = np.cos(np.arange(n) * 0.11) + 0.5j
    xp, ip = si.fgmrez(A, b, tol=1e-12, maxiter=8, restart=4, backend="python")
    xc, ic = si.fgmrez(A, b, tol=1e-12, maxiter=8, restart=4, backend="cpp")
    assert ip == ic
    np.testing.assert_array_equal(xp, xc)


def test_python_projection_below_threshold_is_untiled():
    from schurilu._arith import _dot, _length, _projection_dot, _projection_length
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal(65535), rng.standard_normal(65535)
    assert _projection_dot(x, y) == _dot(x, y)
    assert _projection_length(x) == _length(x)
    x, y = rng.standard_normal(65536 + 17), rng.standard_normal(65536 + 17)
    tiles = [_dot(x[i:i + 8192], y[i:i + 8192]) for i in range(0, len(x), 8192)]
    total = 0.0
    for t in tiles:
        total += t
    assert _projection_dot(x, y) == total
    assert np.isclose(_projection_length(x), np.linalg.norm(x), rtol=1e-14)
    z = np.zeros(70000)
    z[5] = 1e-200
    assert _projection_length(z) == 1e-200
