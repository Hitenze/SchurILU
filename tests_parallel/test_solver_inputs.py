import numpy as np
import pytest
import torch
from scipy import sparse

import schurilu as si
import schurilu.parallel as sip
from schurilu.utils import fd3d


@pytest.mark.parametrize("backend", ["cpp", "python"])
@pytest.mark.parametrize("dtype, exponent", [(np.float64, 0), (np.float64, -600),
                                             (np.float64, -1074), (np.float32, -149)])
def test_planczos_with_a_product_as_inverse(backend, dtype, exponent, two_threads):
    A = sparse.diags(np.arange(1.0, 5.0)).tocsr().astype(dtype)
    M = sparse.identity(4, format="csr", dtype=dtype) * np.ldexp(dtype(1), exponent)
    v = np.ones(4, dtype)
    expected = si.planczos(A, v, M=M, backend=backend)
    np.testing.assert_allclose(expected, np.ldexp(np.arange(1.0, 5.0), exponent), rtol=1e-6)
    np.testing.assert_array_equal(si.planczos(A, v, M=sip.SpMV(M), backend=backend), expected)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("solver", [si.pcg, si.fgmres])
def test_assembled_matrix_with_a_parallel_preconditioner(solver, threads):
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        # Every entry of the Laplacian in three parts that float32 cannot add exactly.
        A = fd3d(30, 30).tocoo()
        parts = np.stack([A.data * w for w in (0.3, 0.6, 0.1)]).astype(np.float32)
        C = sparse.coo_matrix((parts.ravel(), (np.tile(A.row, 3), np.tile(A.col, 3))), A.shape)
        exact = sparse.csr_matrix((parts.astype(float).sum(axis=0), (A.row, A.col)), A.shape)
        B = np.random.default_rng(0).standard_normal((900, 4))
        X, info = solver(C, B, M=sip.ilu0(exact), tol=1e-10)
        assert not info.any()
        assert (np.linalg.norm(B - exact @ X, axis=0) <= 1.01e-10 * np.linalg.norm(B, axis=0)).all()
    finally:
        torch.set_num_threads(before)
