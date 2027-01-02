# SPDX-License-Identifier: LGPL-2.1-only
"""Collective extreme eigenpairs without replicated Krylov vectors."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

pytest.importorskip("mpi4py")
from mpi4py import MPI

import schurilu as si
from schurilu import distributed as dist, eigen
from schurilu.distributed import RowLayout, RowOperator
from schurilu.eigen.linalg._rows import RowSpace

COMM = MPI.COMM_WORLD


@pytest.mark.parametrize("which", ["SA", "LA"])
def test_hidden_multiplicity(which):
    rows = RowLayout.from_global_size(77)
    ids = np.arange(rows.start, rows.stop)
    diag = np.where(ids < 3, 0., 1. + ids % 11)
    if which == "LA":
        diag = -diag
    v0 = np.array(ids >= 3, dtype=float) * 1.e-300
    calls = []

    def mv(x):
        calls.append(1)
        return diag * x

    A = RowOperator(rows, mv)
    res = eigen.extreme(A, 3, which=which, m=24, v0=v0, tol=1e-9)
    w, V = res
    assert res.converged and res.nconv == 3 and res.restarts > 0
    assert len(calls) == res.matvecs <= res.info["budget"]
    rows.require_same(res.info)
    rows.require_same(w)
    np.testing.assert_allclose(w, 0., atol=1.e-10)
    assert V.shape == (rows.nloc, 3)
    np.testing.assert_allclose(rows.dot(V, V), np.eye(3), atol=1.e-12)
    np.testing.assert_allclose(rows.column_norms(V * diag[:, None] - V * w),
                               res.residuals, atol=1.e-12)
    root_V = rows.gather(V)
    if COMM.rank == 0:
        np.testing.assert_allclose(root_V[3:], 0., atol=1.e-10)
    else:
        assert root_V is None


def test_uneven_random_and_budget():
    rows = RowLayout.from_local_size(18 if COMM.rank == 0 else 0)
    diag = np.arange(18.)
    A = SimpleNamespace(shape=(18, 18), dtype=float, layout=rows,
                        matvec=lambda x: x * diag[rows.rows])
    r = eigen.extreme(A, 2, m=7, maxiter=1)
    assert r.matvecs == 9 and not r.converged and r.nconv == 0
    res = eigen.extreme(A, 2, m=9, seed=11)
    expected = eigen.extreme(np.diag(diag), 2, m=9, seed=11)
    assert res.converged
    np.testing.assert_allclose(res.eigenvalues, expected.eigenvalues, atol=1e-11)
    np.testing.assert_allclose(abs(rows.allgather(res.eigenvectors)),
                               abs(expected.eigenvectors), atol=2e-8)


@pytest.mark.parametrize("scale", [1.e-200, 1.e200])
@pytest.mark.parametrize("empty", [True, False])
def test_extreme_scale_collective_norms(scale, empty):
    # The exceptional local norm can occur on one rank only. All processes
    # must agree before using the fallback reduction.
    rows = (RowLayout.from_local_size(25 if COMM.rank == 0 else 0) if empty
            else RowLayout.from_global_size(25))
    d = np.arange(rows.start, rows.stop, dtype=float)
    A = RowOperator(rows, lambda x: (scale*d)*x)
    res = eigen.extreme(A, 3, m=9, tol=scale*1.e-8)
    assert res.converged and res.matvecs <= res.info["budget"]
    rows.require_same(res.info)
    w, V = res
    np.testing.assert_allclose(w/scale, np.arange(3.), atol=1.e-10, rtol=0.)
    reference = rows.column_norms(d[:, None]*V - V*(w/scale))
    np.testing.assert_allclose(res.residuals/scale, reference, atol=1.e-14)
    assert max(reference) <= 1.e-8


def test_small_and_dense():
    rows = RowLayout.from_global_size(2)
    A = RowOperator(rows, lambda x: -x)
    with pytest.raises(ValueError, match="allow_dense"):
        eigen.extreme(A, 2)
    res = eigen.extreme(A, 2, allow_dense=True)
    assert res.info["dense"] and res.converged
    np.testing.assert_allclose(res.eigenvalues, -1.)
    rows = RowLayout.from_global_size(1)
    r = eigen.extreme(RowOperator(rows, lambda x: 3*x), 1)
    np.testing.assert_array_equal(r.eigenvalues, [3.])


def test_collective_checks():
    rows = RowLayout.from_global_size(12)
    A = RowOperator(rows, lambda x: x)
    with pytest.raises(ValueError, match="starting vector"):
        eigen.extreme(A, 2, v0=np.zeros(rows.nloc + int(rows.rank == 0)))
    with pytest.raises(ValueError, match="nonzero"):
        eigen.extreme(A, 2, v0=np.zeros(rows.nloc))
    with pytest.raises(TypeError, match="float64"):
        eigen.extreme(RowOperator(rows, lambda x: x, dtype=np.float32), 2)
    with pytest.raises(ValueError, match="finite"):
        bad = RowOperator(rows, lambda x: x*np.nan if not rows.rank else x)
        eigen.extreme(bad, 2)
    if rows.size > 1:
        with pytest.raises(ValueError, match="same"):
            eigen.extreme(A, rows.rank + 1)
        with pytest.raises(ValueError, match="same"):
            eigen.extreme(A, 1, v0=rows.random() if not rows.rank else None)
        with pytest.raises(ValueError, match="symmetric"):
            A.is_symmetric = rows.rank > 0
            eigen.extreme(A, 1)
    assert rows.sum(1) == rows.size


def test_narrow_spectrum_far_from_zero():
    n = 400
    d = 1e14 + np.r_[np.random.default_rng(0).random(n - 2), -.5, 1.5]
    rows = RowLayout.from_global_size(n)
    local = rows.local(d)
    A = RowOperator(rows, lambda x: local * x)
    for tol in (None, 0.):
        r = eigen.extreme(A, 2, which="LA", tol=tol, maxiter=60)
        V = r.eigenvectors
        np.testing.assert_allclose(rows.dot(V, V), np.eye(2), atol=1e-13)
        np.testing.assert_allclose(r.eigenvalues, [d[-1], d[:-2].max()], rtol=0.,
                                   atol=.5 if r.converged else 2.)


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
def test_products_with_large_rounding_errors(method):
    rows = RowLayout.from_global_size(400)
    A = RowOperator(rows, lambda x: np.round(x * 2.**46) / 2.**46)
    for k in (1, 3):
        r = eigen.extreme(A, k, method=method, seed=k)
        assert r.converged and r.matvecs < 400
        np.testing.assert_allclose(r.eigenvalues, 1., atol=1e-12)


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
def test_distributed_matrix(method):
    """The same pairs as in one process, with rows that only exchange their neighbors."""
    n = 30
    T = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n))
    K = sparse.csr_matrix(sparse.kronsum(T, 1.3*T))
    rows = RowLayout.from_global_size(n*n)
    A = dist.matrix(K[rows.rows], layout=rows)
    mass = np.linspace(1., 2., n*n)
    M = dist.matrix(sparse.diags(mass).tocsr()[rows.rows], layout=rows)
    options = {} if method == "trlan" else dict(M=M, preconditioner=dist.block_jacobi(A, si.ilu0))
    r = eigen.extreme(A, 4, method=method, **options)
    if method == "trlan":
        expected = eigen.extreme(K, 4).eigenvalues
    else:
        expected = eigen.extreme(K, 4, M=sparse.diags(mass).tocsr(),
                                 preconditioner=si.ilu0(K)).eigenvalues
    assert r.converged and r.eigenvectors.shape == (rows.nloc, 4)
    np.testing.assert_allclose(r.eigenvalues, expected, rtol=1e-9)
    V = rows.allgather(r.eigenvectors)
    MV = V if method == "trlan" else V * mass[:, None]
    np.testing.assert_allclose(np.linalg.norm(K @ V - MV * r.eigenvalues, axis=0), r.residuals,
                               atol=1e-12)


def test_threads():
    pytest.importorskip("torch")
    try:
        from schurilu import parallel
    except ImportError as exc:    # a pure Python build
        pytest.skip(str(exc))
    rows = RowLayout.from_global_size(40)
    K = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(40, 40)).tocsr()
    A = dist.matrix(parallel.SpMV(K[rows.rows]), layout=rows)
    for solver, which in ((eigen.extreme, "SA"), (eigen.eigs, "SR")):
        r = solver(A, 2, which=which)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, 2. - 2.*np.cos(np.pi*np.arange(1, 3)/41),
                                   rtol=1e-8)


def test_tensors_are_rejected():
    pytest.importorskip("torch")
    A = RowOperator(RowLayout.from_global_size(8), lambda x: x, device="cpu")
    for solver in (eigen.extreme, eigen.eigs):
        with pytest.raises(TypeError, match="NumPy"):
            solver(A, 1)


@pytest.mark.parametrize("method", ["trlan", "lobpcg"])
def test_callbacks_that_write_into_their_input(method):
    rows = RowLayout.from_global_size(60)
    diag = np.arange(1., 61.)
    fixed = np.isin(np.arange(60), [0, 7, 59])
    d, f = diag[rows.rows], fixed[rows.rows]

    def product(x):
        x[f] = 0.
        x *= d if x.ndim == 1 else d[:, None]
        return x

    def inverse(x):
        x /= d if x.ndim == 1 else d[:, None]
        return x

    def mass(x):
        x *= 2.
        return x

    options = {} if method == "trlan" else dict(M=RowOperator(rows, mass), preconditioner=inverse)
    r = eigen.extreme(RowOperator(rows, product), 5, method=method, maxiter=300, **options)
    expected = np.array([0., 0., 0., 2., 3.]) / (1. if method == "trlan" else 2.)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalues, expected, atol=1e-7)


@pytest.mark.parametrize("flag", ["is_symmetric", "is_hermitian"])
def test_declared_nonsymmetric(flag):
    rows = RowLayout.from_global_size(30)
    A = SimpleNamespace(shape=(30, 30), dtype=float, layout=rows, matvec=lambda x: 2.*x)
    setattr(A, flag, False)
    for method in ("trlan", "lobpcg"):
        with pytest.raises(ValueError, match="symmetric|Hermitian"):
            eigen.extreme(A, 2, method=method)


@pytest.mark.parametrize("entry", [.01, .6])
def test_nonsymmetric_matrix(entry):
    rows = RowLayout.from_global_size(400)
    A = (sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(400, 400)) * 1e200).tocsr()
    assert eigen.extreme(dist.matrix(A[rows.rows], layout=rows), 1, maxiter=1).matvecs
    A = (A + sparse.eye(400, k=1) * entry * 1e200).tocsr()
    for op in (dist.matrix(A[rows.rows], layout=rows),
               RowOperator.from_local_matrix(rows, A[rows.rows])):
        with pytest.raises(ValueError, match="not symmetric"):
            eigen.extreme(op, 1)


def test_matrix_computed_in_single_precision():
    """Its entries differ from their mirror images by about 1e-6."""
    rows = RowLayout.from_global_size(200)
    x = np.linspace(0., 1., 200)
    A = np.exp(-50.*(x[:, None] - x)**2) + np.diag(1. + x)
    A *= 1. + 1e-6*np.random.default_rng(0).standard_normal((200, 200))
    for op in (dist.matrix(sparse.csr_matrix(A[rows.rows]), layout=rows),
               RowOperator.from_local_matrix(rows, A[rows.rows])):
        r = eigen.extreme(op, 2, which="LA", tol=1e-4)
        assert r.converged
        np.testing.assert_allclose(r.eigenvalues, np.linalg.eigvalsh(.5*(A + A.T))[:-3:-1],
                                   rtol=1e-6)


def test_process_without_rows(monkeypatch):
    """SciPy 1.6 rejects the norm of an empty array."""
    from scipy.linalg import norm
    from schurilu.eigen.linalg import _rows

    def strict(x, **options):
        if not np.size(x):
            raise ValueError("size 0")
        return norm(x, **options)

    monkeypatch.setattr(_rows, "norm", strict)
    space = _rows.RowSpace(RowLayout.from_local_size(0, MPI.COMM_SELF), 0)
    assert space.norm(np.zeros(0)) == 0.


def test_mass_without_rows():
    rows = RowLayout.from_global_size(12)
    A = dist.matrix(sparse.eye(12).tocsr()[rows.rows], layout=rows)
    with pytest.raises(ValueError, match="M must be a distributed matrix"):
        eigen.extreme(A, 1, M=sparse.eye(12).tocsr()[rows.rows])


def test_function_with_read_only_result_on_one_process():
    rows = dist.RowLayout.from_global_size(8, COMM)

    def identity(x):
        x.flags.writeable = COMM.rank > 0
        return x

    r = eigen.trlan(identity, 8, 1, m=2, space=RowSpace(rows, 0))
    assert r.converged and abs(r.eigenvalues[0] - 1.) < 1e-14
