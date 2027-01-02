# SPDX-License-Identifier: LGPL-2.1-only
"""eigen.evsl with slices and rows distributed over MPI processes."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("mpi4py")
from mpi4py import MPI

import schurilu as si
from schurilu import distributed as dist, eigen
from schurilu.distributed import RowLayout
from schurilu.eigen._evsl._mass import apply_series
from schurilu.eigen._evsl._rows import RowMatrix, RowPencil
from schurilu.eigen._kernels import cheb_apply
from schurilu.utils import fd3d

COMM = MPI.COMM_WORLD
GROUPS = sorted({1, (COMM.size + 1) // 2, COMM.size})


def rows_of(A, rows):
    return dist.matrix(sp.csr_matrix(A)[rows.rows], layout=rows)


def check(A, M, a, b, rows, **options):
    """Compare with the serial result and check the pairs with the whole matrices."""
    r = eigen.evsl(rows_of(A, rows), None if M is None else rows_of(M, rows), a, b, **options)
    options.pop("groups", None)
    s = eigen.evsl(A, M, a, b, **options)
    assert len(r) == len(s) > 0
    np.testing.assert_allclose(r.eigenvalues, s.eigenvalues, rtol=0,
                               atol=1e-13 * abs(s.info["lmax"]))
    X = r.eigenvectors
    assert X.shape == (rows.nloc, len(r))
    X = rows.allgather(X)
    MX = X if M is None else M @ X
    residuals = np.linalg.norm(A @ X - MX * r.eigenvalues, axis=0)
    assert np.all(residuals < r.info["tol"])
    np.testing.assert_allclose(X.conj().T @ MX, np.eye(len(r)), atol=1e-12)
    assert all(x.converged for x in r.info["slice_results"])
    rows.require_same((r.eigenvalues, r.info["matvecs"], r.info["slices"]))
    return r, s


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI"])
@pytest.mark.parametrize("groups", GROUPS)
def test_slices_and_rows(method, groups):
    A = fd3d(7, 8, 9)
    rows = RowLayout.from_global_size(A.shape[0])
    check(A, None, 1., 2., rows, method=method, nslices=3, groups=groups)


def test_one_slice_repeats_the_serial_run():
    A = fd3d(8, 8, 8)    # with repeated eigenvalues
    rows = RowLayout.from_global_size(A.shape[0])
    r, s = check(A, None, 0., 1., rows)
    a, b = r.info["slice_results"][0], s.info["slice_results"][0]
    assert (a.steps, a.filter_degree, r.info["matvecs"]) == (b.steps, b.filter_degree,
                                                             s.info["matvecs"])


def test_uneven_and_empty_rows():
    A = fd3d(5, 6, 7)
    n = A.shape[0]
    rows = RowLayout.from_local_size(n if COMM.rank == COMM.size - 1 else 0)
    for groups in GROUPS:
        check(A, None, 1., 2., rows, nslices=2, groups=groups)


def test_hermitian():
    A = fd3d(6, 7, 8)
    n = A.shape[0]
    A = (A + .3j * sp.diags([np.ones(n-1), -np.ones(n-1)], [1, -1])).tocsr()
    rows = RowLayout.from_global_size(n)
    for groups in GROUPS:
        check(A, None, 1., 2., rows, nslices=2, groups=groups, hermitian=True)


def mass_problem(shape=(5, 6, 7)):
    A = fd3d(*shape)
    n = A.shape[0]
    return A, (sp.diags(np.linspace(1., 30., n)) + .1 * A).tocsr(), RowLayout.from_global_size(n)


@pytest.mark.parametrize("method", ["PLanN", "PLanR", "PSI"])
@pytest.mark.parametrize("groups", GROUPS)
def test_mass_matrix(method, groups):
    A, M, rows = mass_problem()
    check(A, M, 0., .15, rows, method=method, nslices=2, groups=groups)


@pytest.mark.parametrize("groups", GROUPS)
def test_hermitian_pencil(groups):
    A, M, rows = mass_problem()
    K = 1j * sp.diags([np.ones(rows.n - 1), -np.ones(rows.n - 1)], [1, -1])
    check((A + .3 * K).tocsr(), (M + .1 * K).tocsr(), 0., .15, rows, nslices=2, groups=groups,
          hermitian=True)


def test_mass_without_scaling_and_wide_density():
    A, M, rows = mass_problem()
    check(A, M, 0., .15, rows, diag_scale=False, dos="kpm")


def test_solves_with_functions():
    A, M, rows = mass_problem((3, 4, 5))
    D, B = rows_of(A, rows), rows_of(M, rows)

    def solve(x):
        return dist.pcg(B, x, tol=1e-14, M=dist.block_jacobi(B, si.ilu0))[0]

    r = eigen.evsl(D, B, 0., .3, bsolve=solve)
    s = eigen.evsl(A, M, 0., .3)
    np.testing.assert_allclose(r.eigenvalues, s.eigenvalues, rtol=0, atol=1e-12)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="groups=1"):
            eigen.evsl(D, B, 0., .3, groups=2, bsolve=solve)


def test_operator_given_by_functions():
    A = fd3d(6, 7, 8)
    rows = RowLayout.from_global_size(A.shape[0])
    D = rows_of(A, rows)
    op = dist.RowOperator(rows, D.matvec)
    s = eigen.evsl(D, None, 1., 1.5)
    r = eigen.evsl(op, None, 1., 1.5, nslices=2)
    np.testing.assert_allclose(r.eigenvalues, s.eigenvalues, rtol=0, atol=1e-13)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="groups=1"):
            eigen.evsl(op, None, 1., 1.5, groups=2)


def test_bad_input_fails_everywhere():
    A, M, rows = mass_problem()
    D = rows_of(A, rows)
    # An entry that only one process sees.
    wrong = A + sp.csr_matrix(([1.], ([0], [3])), shape=A.shape)
    with pytest.raises(ValueError, match="symmetric"):
        eigen.evsl(rows_of(wrong, rows), None, 0., 1.)
    for groups in GROUPS:
        with pytest.raises(ValueError, match="positive definite"):
            eigen.evsl(D, rows_of(M - 2. * sp.identity(rows.n), rows), 0., 1., groups=groups)
    with pytest.raises(TypeError, match="hermitian=True"):
        eigen.evsl(rows_of(A * (1. + 0j), rows), None, 0., 1.)
    with pytest.raises(ValueError, match="more groups"):
        eigen.evsl(D, None, 0., 1., groups=COMM.size + 1)
    with pytest.raises(ValueError, match="distributed matrix"):
        eigen.evsl(A, None, 0., 1., groups=1)
    with pytest.raises(ValueError, match="like A"):
        eigen.evsl(D, M, 0., 1.)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="same on all ranks"):
            eigen.evsl(D, None, 0., 1. + COMM.rank)


def test_ill_conditioned_mass():
    # Out of reach for the polynomial, but not for a factorization.
    A = fd3d(5, 6, 7)
    n = A.shape[0]
    side = np.full(n - 1, .4999999)
    M = sp.diags([side, np.ones(n), side], [-1, 0, 1]).tocsr()
    rows = RowLayout.from_global_size(n)
    if COMM.size > 1:
        with pytest.raises(ValueError, match="bsolve"):
            eigen.evsl(rows_of(A, rows), rows_of(M, rows), 0., 1., groups=1)
    check(A, M, 1., 1.2, rows, groups=COMM.size)


def test_series_has_the_bits_of_the_serial_one():
    A = fd3d(6, 7, 8)
    rows = RowLayout.from_global_size(A.shape[0])
    mu, x = np.cos(np.arange(20.)), np.random.default_rng(0).standard_normal(rows.n)
    y = apply_series(RowMatrix(rows_of(A, rows)), mu, 6., 6.1, x[rows.rows])
    np.testing.assert_array_equal(rows.allgather(y), cheb_apply(A, mu, 6., 6.1, x))


def test_norms_in_extreme_units():
    A = fd3d(4, 5, 6)
    rows = RowLayout.from_global_size(A.shape[0])
    X = np.random.default_rng(0).standard_normal((rows.n, 4)) * [1e-200, 0., 1., 1e200]
    expected = np.array([np.linalg.norm(x / max(abs(x).max(), 1e-300)) * abs(x).max() for x in X.T])
    pencil = RowPencil(RowMatrix(rows_of(A, rows)))
    np.testing.assert_allclose(pencil.norms(X[rows.rows]), expected, rtol=1e-14)


def test_bounds_that_miss_the_spectrum_fail_everywhere():
    A = fd3d(6, 7, 8)
    rows = RowLayout.from_global_size(A.shape[0])
    for groups in GROUPS:
        with pytest.raises(Exception, match="bounds"):
            eigen.evsl(rows_of(A, rows), None, 1., 2., bounds=(0., 6.), nslices=2, groups=groups)


def test_bounds_far_too_narrow_on_one_process():
    # Only the last process sees the overflow of the filter.
    A = fd3d(5, 5, 5).tolil()
    A[-1, -1] = 1e9
    rows = RowLayout.from_global_size(A.shape[0])
    for method in ("PLanN", "PLanR", "PSI"):
        with pytest.raises(Exception, match="bounds"):
            eigen.evsl(rows_of(A, rows), None, 1., 1.5, bounds=(0., 12.), method=method,
                       filter_deg=200)


@pytest.mark.parametrize("fault", ["raise", "nan", "shape"])
@pytest.mark.parametrize("name", ["bsolve", "bsqrt"])
def test_function_that_fails_on_one_process(name, fault):
    A, M, rows = mass_problem((3, 4, 5))
    K = np.linalg.cholesky(np.linalg.inv(M.toarray()))
    functions = dict(bsolve=K @ K.T, bsqrt=K)
    calls = []

    def function(key):
        def f(x):
            y = (functions[key] @ rows.allgather(x))[rows.rows]
            calls.append(key)
            if key == name and calls.count(key) == 2 and COMM.rank == COMM.size - 1:
                if fault == "raise":
                    raise RuntimeError("stop")
                y = y * np.nan if fault == "nan" else y[:-1]
            return y
        return f

    with pytest.raises((RuntimeError, ValueError)):
        eigen.evsl(rows_of(A, rows), rows_of(M, rows), 0., .3, dos="lanczos",
                   bsolve=function("bsolve"), bsqrt=function("bsqrt"))


def test_functions_that_overwrite_their_input():
    A, M, rows = mass_problem((3, 4, 5))
    D, inverse = rows_of(A, rows), np.linalg.inv(M.toarray())

    def product(x):
        y = D @ x
        x[:] = 7.
        return y

    def solve(x):
        y = (inverse @ rows.allgather(x))[rows.rows]
        x[:] = 7.
        return y

    op = dist.RowOperator(rows, product)
    for B, options in ((None, {}), (M, dict(bsolve=solve))):
        s = eigen.evsl(A, B, 1. if B is None else 0., 3. if B is None else .3)
        r = eigen.evsl(op, None if B is None else rows_of(B, rows), *s.info["slices"], **options)
        np.testing.assert_allclose(r.eigenvalues, s.eigenvalues, rtol=0, atol=1e-12)


def test_warning_that_is_an_error_on_one_process():
    A = fd3d(6, 7, 8)
    rows = RowLayout.from_global_size(A.shape[0])
    for groups in GROUPS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error" if COMM.rank == COMM.size - 1 else "always")
            try:
                eigen.evsl(rows_of(A, rows), None, 1., 1.5, method="PLanR", max_its=5, nslices=2,
                           groups=groups)
            except RuntimeWarning as exc:
                caught.append(exc)
        assert caught
        COMM.Barrier()
