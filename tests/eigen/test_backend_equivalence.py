# SPDX-License-Identifier: LGPL-2.1-only
"""The C++ kernels must give the same numbers as the pure-Python path."""
import numpy as np
import pytest
import scipy.sparse as sp

import schurilu.eigen as ae
from schurilu.eigen import _kernels as K
from schurilu import backend
from schurilu.eigen.utils import laplacian

from ._problems import fem_2d

needs_cpp = pytest.mark.skipif(not backend.compiled_available(),
                               reason="compiled kernels not installed")


def _with_int64(A):
    B = A.copy()
    B.indptr = B.indptr.astype(np.int64)
    B.indices = B.indices.astype(np.int64)
    return B


def _rect(seed=0):
    rng = np.random.default_rng(seed)
    return sp.random(37, 23, density=0.2, random_state=rng, format="csr")


def test_python_backend_always_available():
    with ae.use_backend("python"):
        assert ae.get_backend() == "python"
    A = laplacian(6, 5)
    x = np.arange(A.shape[0], dtype=float)
    np.testing.assert_array_equal(K.csr_matvec(A, x, "python"), A @ x)


def test_cpp_unavailable_raises(monkeypatch):
    monkeypatch.setattr(backend, "_core", None)
    with pytest.raises(ImportError):
        K.csr_matvec(laplacian(3, 3), np.ones(9), "cpp")
    with pytest.raises(ImportError):
        ae.evsl(laplacian(5, 5), a=1.0, b=2.0, backend="cpp")
    assert backend._resolve("auto") == "python"


@needs_cpp
@pytest.mark.parametrize("index64", [False, True])
@pytest.mark.parametrize("shape", [None, 1, 4])
def test_csr_matvec_matches(index64, shape):
    rng = np.random.default_rng(1)
    for A in (laplacian(9, 8), _rect()):
        A = _with_int64(A) if index64 else A
        X = rng.standard_normal(A.shape[1] if shape is None else (A.shape[1], shape))
        Yc = K.csr_matvec(A, X, "cpp")
        np.testing.assert_array_equal(Yc, K.csr_matvec(A, X, "python"))
        assert Yc.shape == (A @ X).shape


@needs_cpp
def test_csr_matvec_noncanonical_and_views():
    # duplicate and unsorted entries; non-contiguous and integer input blocks
    A = sp.csr_matrix((np.array([1.0, 2.0, 3.0, 4.0]), np.array([2, 0, 2, 1]),
                       np.array([0, 3, 4])), shape=(2, 3))
    X = np.arange(12.0).reshape(3, 4)[:, ::2]
    np.testing.assert_allclose(K.csr_matvec(A, X, "cpp"), A @ X, rtol=0, atol=1e-14)
    np.testing.assert_allclose(K.csr_matvec(A, np.array([1, 2, 3]), "cpp"),
                               A @ np.array([1.0, 2.0, 3.0]), rtol=0, atol=0)
    with pytest.raises(ValueError):
        K.csr_matvec(A, np.ones(4), "cpp")


@needs_cpp
@pytest.mark.parametrize("deg", [0, 1, 2, 7, 60])
@pytest.mark.parametrize("k", [None, 3])
def test_cheb_apply_matches(deg, k):
    rng = np.random.default_rng(deg)
    A = laplacian(12, 10)
    mu = rng.standard_normal(deg + 1)
    X = rng.standard_normal(A.shape[0] if k is None else (A.shape[0], k))
    Yp = K.cheb_apply(A, mu, 4.0, 4.05, X, "python")
    Yc = K.cheb_apply(A, mu, 4.0, 4.05, X, "cpp")
    np.testing.assert_allclose(Yc, Yp, rtol=0, atol=1e-13 * max(1.0, np.abs(Yp).max()))
    # columns are independent: the block result equals column-by-column results
    if k is not None:
        Ycol = np.column_stack([K.cheb_apply(A, mu, 4.0, 4.05, X[:, j], "cpp") for j in range(k)])
        np.testing.assert_allclose(Yc, Ycol, rtol=0, atol=1e-13 * max(1.0, np.abs(Yp).max()))


@needs_cpp
def test_cheb_apply_bad_args():
    A = laplacian(4, 4)
    with pytest.raises(ValueError):
        K.cheb_apply(A, np.zeros(0), 0.0, 1.0, np.ones(16), "cpp")
    with pytest.raises(ValueError):
        K.cheb_apply(A, np.ones(3), 0.0, 0.0, np.ones(16), "cpp")
    with pytest.raises(ValueError):
        K.cheb_apply(_rect(), np.ones(3), 0.0, 1.0, np.ones(23), "cpp")


@needs_cpp
@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI"])
def test_evsl_same_answer_both_backends(method):
    A = laplacian(20, 15)
    rp = ae.evsl(A, a=1.0, b=2.0, method=method, nslices=2, backend="python")
    rc = ae.evsl(A, a=1.0, b=2.0, method=method, nslices=2, backend="cpp")
    assert rp.info["backend"] == "python" and rc.info["backend"] == "cpp"
    assert len(rp.eigenvalues) == len(rc.eigenvalues)
    np.testing.assert_allclose(rc.eigenvalues, rp.eigenvalues, rtol=1e-12)
    assert rp.info["matvecs"] == rc.info["matvecs"]


@needs_cpp
def test_evsl_generalized_both_backends():
    K_, M = fem_2d(12, 10)
    rp = ae.evsl(K_, M, a=100.0, b=600.0, method="PLanN", backend="python")
    rc = ae.evsl(K_, M, a=100.0, b=600.0, method="PLanN", backend="cpp")
    np.testing.assert_allclose(rc.eigenvalues, rp.eigenvalues, rtol=1e-12)


@needs_cpp
def test_schurcheb_same_answer_both_backends():
    A = laplacian(14, 12)
    rp = ae.schurcheb(A, a=0.0, b=0.6, neig=15, ndom=4, backend="python")
    rc = ae.schurcheb(A, a=0.0, b=0.6, neig=15, ndom=4, backend="cpp")
    assert rc.info["backend"] == "cpp"
    np.testing.assert_allclose(rc.eigenvalues, rp.eigenvalues, rtol=1e-12)
    np.testing.assert_allclose(rc.info["ritz_values"], rp.info["ritz_values"], rtol=1e-12)


@needs_cpp
def test_context_default_reaches_solvers():
    A = laplacian(10, 10)
    with ae.use_backend("python"):
        r = ae.evsl(A, a=1.0, b=2.0)
    assert r.info["backend"] == "python"
    with ae.use_backend("auto"):
        assert ae.evsl(A, a=1.0, b=2.0).info["backend"] == "cpp"


@needs_cpp
@pytest.mark.parametrize("k", [None, 3])
def test_bad_column_index_is_an_error_not_a_wild_read(k):
    A = sp.random(50, 50, density=0.1, format="csr", random_state=0)
    A.indices[3] = 10**6
    X = np.ones(50) if k is None else np.ones((50, k))
    with pytest.raises(ValueError, match="column index"):
        K.csr_matvec(A, X, "cpp")
    with pytest.raises(ValueError, match="column index"):
        K.cheb_apply(A, np.ones(4), 0.0, 1.0, X, "cpp")
    A.indices[3] = -1
    with pytest.raises(ValueError, match="column index"):
        K.csr_matvec(A, X, "cpp")
