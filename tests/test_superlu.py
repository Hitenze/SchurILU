import sys
import warnings
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as sla

import schurilu
from schurilu import backend
from tests.conftest import assert_same


def lap2d(m):
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    I = sp.eye(m)
    return (sp.kron(I, T) + sp.kron(T, I)).tocsr()


def convdiff(m, beta=30.0):
    h = 1.0 / (m + 1)
    T = sp.diags([-1 - beta * h / 2, 2.0, -1 + beta * h / 2], [-1, 0, 1], shape=(m, m))
    I = sp.eye(m)
    return (sp.kron(I, T) + sp.kron(T, I)).tocsr()


ORDERINGS = ["natural", "rcm", "amd", "nd"]


@pytest.mark.parametrize("ordering", ORDERINGS)
@pytest.mark.parametrize("A", [lap2d(20), convdiff(20)], ids=["lap", "convdiff"])
def test_exact_factorization_solves(A, ordering):
    M = schurilu.superlu(A, droptol=None, ordering=ordering)
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    np.testing.assert_allclose(A @ M.solve(b), b, atol=1e-10, rtol=0)
    assert_same(M @ b, M.solve(b))


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_incomplete_preconditions_fgmres(ordering):
    A = convdiff(40)
    b = A @ np.ones(A.shape[0])
    M = schurilu.superlu(A, droptol=1e-4, ordering=ordering)
    x, info = schurilu.fgmres(A, b, M=M, tol=1e-10, maxiter=100)
    assert info == 0
    np.testing.assert_allclose(x, 1., atol=1e-7, rtol=0)
    assert np.linalg.norm(b - A @ x) <= 1e-10 * np.linalg.norm(b)
    assert M.nnz > 0


def test_complex_and_float32():
    A = lap2d(10)
    Az = (A + 0.5j * sp.eye(A.shape[0])).tocsr()
    M = schurilu.superlu(Az, droptol=None)
    b = np.arange(A.shape[0]) + 1j
    np.testing.assert_allclose(Az @ M.solve(b), b, rtol=1e-13, atol=1e-12)
    M32 = schurilu.superlu(A.astype(np.float32), droptol=None)
    assert M32.solve(np.ones(A.shape[0])).dtype == np.float32
    Mr = schurilu.superlu(A, droptol=None)
    np.testing.assert_allclose(A @ Mr.solve(b), b, rtol=1e-13, atol=1e-12)


def test_given_perm_and_errors():
    A = lap2d(8)
    p = np.random.default_rng(1).permutation(A.shape[0])
    M = schurilu.superlu(A, droptol=None, perm=p)
    assert np.array_equal(M.perm, p)
    b = np.ones(A.shape[0])
    np.testing.assert_allclose(A @ M.solve(b), b, rtol=1e-13, atol=1e-12)
    with pytest.raises(ValueError):
        schurilu.superlu(A, perm=[0, 1])
    with pytest.raises(ValueError):
        schurilu.superlu(sp.csr_matrix((3, 4)))
    with pytest.raises(ValueError):
        M.solve(np.ones(3))


def test_uses_python_nd_without_extension(monkeypatch):
    monkeypatch.setattr(backend, "_core", None)
    A = lap2d(8)
    with backend.use_backend("auto"):
        M = schurilu.superlu(A, droptol=None, ordering="nd")
        assert np.array_equal(M.perm, schurilu.nested_dissection(A))


def uneven_rows(dtype, k=4):
    """A well conditioned matrix with half of its rows in units 10**k times larger."""
    rng = np.random.default_rng(3)
    A = np.where(rng.random((24, 24)) < .25, rng.uniform(-.5, 1, (24, 24)), 0).astype(dtype)
    if np.iscomplexobj(A):
        A *= np.exp(1j * rng.uniform(0, 6, A.shape))
    np.fill_diagonal(A, np.abs(A).sum(axis=1) + .1)
    d = np.where(rng.random(24) < .5, 10.**-k, 1)
    return sp.csr_matrix((d[:, None] * A).astype(dtype)), rng.standard_normal(24)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("k", [2, 4, 8, 16])
def test_rows_in_different_units(dtype, k):
    A, x = uneven_rows(dtype, k)
    b = A @ np.column_stack([x, 1j * x] if np.iscomplexobj(A) else [x, 2 * x])
    M = schurilu.superlu(A, droptol=0)
    assert M.dtype == dtype
    tol = 100 * np.finfo(dtype).eps
    np.testing.assert_allclose(M.solve(b)[:, 0], x, rtol=0, atol=tol)
    np.testing.assert_allclose(M.solve(b[:, 1]), M.solve(b)[:, 1], rtol=0, atol=tol)


def test_units_of_the_rows_do_not_matter():
    A = convdiff(12)
    b = np.random.default_rng(0).standard_normal(144)
    x = []
    for seed in (1, 2):
        d = 2.**np.random.default_rng(seed).integers(-40, 40, 144)
        x.append(schurilu.superlu(sp.diags(d) @ A, droptol=0).solve(d * b))
    np.testing.assert_array_equal(x[0], x[1])


def test_when_rows_are_scaled():
    similar = sp.csr_matrix(sp.diags(np.random.default_rng(0).uniform(.2, 1, 144)) @ convdiff(12))
    uneven = sp.csr_matrix(sp.diags([1, .05] * 72) @ similar)
    for A, droptol, scale in [(similar, 0, True), (uneven, 0, False), (uneven, 1e-2, True)]:
        M = schurilu.superlu(A, droptol=droptol, ordering="natural", scale=scale)
        assert M.row_scale is None
        B = A.tocsc()
        lu = (sla.spilu(B, drop_tol=droptol, fill_factor=20, permc_spec="NATURAL") if droptol
              else sla.splu(B, permc_spec="NATURAL"))
        assert_same(M.lu.L.toarray(), lu.L.toarray())
        assert_same(M.lu.U.toarray(), lu.U.toarray())
    M = schurilu.superlu(uneven, droptol=0)
    size = abs(uneven).max(axis=1).toarray().ravel()[M.perm] * M.row_scale
    assert .5 <= size.min() and size.max() < 1


def diffusion(m, seed=0):
    """-div(k grad u) on a cube with random k, symmetric positive definite."""
    k = 10.**np.random.default_rng(seed).normal(size=(m, m, m))
    index = np.arange(m**3).reshape(k.shape)
    diag, rows, cols, entries = np.zeros(m**3), [], [], []
    for axis in range(3):
        K, i = np.moveaxis(k, axis, 0), np.moveaxis(index, axis, 0)
        w = (2 / (1 / K[1:] + 1 / K[:-1])).ravel()
        i, j, ends = i[1:].ravel(), i[:-1].ravel(), i[[0, -1]].ravel()
        rows, cols, entries = rows + [i, j], cols + [j, i], entries + [-w, -w]
        for at, value in ((i, w), (j, w), (ends, 2 * K[[0, -1]].ravel())):
            np.add.at(diag, at, value)
    A = sp.coo_matrix((np.concatenate(entries), (np.concatenate(rows), np.concatenate(cols))))
    return (A.tocsr() + sp.diags(diag)).tocsr()


def test_rows_stay_as_they_are_if_the_diagonal_is_largest_in_its_columns():
    """Scaling the rows would move pivots off the diagonal and nearly double the fill here."""
    A = diffusion(12)
    M = schurilu.superlu(A, droptol=0)
    assert M.row_scale is None
    np.testing.assert_array_equal(M.lu.perm_r, np.arange(12**3))


def test_scaled_rows_keep_diagonal_pivots():
    """Powers of two leave a factor of up to 2 between the rows, which must not cost fill."""
    rng = np.random.default_rng(0)
    A = convdiff(30, beta=0.)
    M = schurilu.superlu(sp.diags(10.**rng.uniform(-4, 4, 900)) @ A, droptol=0)
    assert M.row_scale is not None
    assert M.nnz == schurilu.superlu(A, droptol=0).nnz


def check_ones(A, M):
    np.testing.assert_allclose(M.solve(A @ np.ones(A.shape[0])), 1, rtol=1e4 * np.finfo(A.dtype).eps)


@pytest.mark.parametrize("dtype,n", [(np.float32, 22), (np.complex64, 22), (np.float64, 50), (np.complex128, 50)])
def test_small_pivots_do_not_spoil_the_factors(dtype, n):
    """A pivot of half the largest entry lets U grow by 2.5 in each step here."""
    A = np.eye(n) - 1.5 * np.tri(n, k=-1)
    A[:, -1] = 1
    A[-1] *= 16
    A = sp.csr_matrix(A, dtype=dtype)
    check_ones(A, schurilu.superlu(A, droptol=0, ordering="natural"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_unscaled_rows_give_a_better_pivot(dtype):
    big = 2. / np.finfo(dtype).eps
    A = sp.csr_matrix(np.array([[2 / big, 1, 0], [1, 0, big], [0, 1, big]], dtype=dtype))
    M = schurilu.superlu(A, droptol=0, ordering="natural")
    np.testing.assert_allclose(A @ M.solve(np.array([1, 2, 2], dtype=dtype)), [1, 2, 2], rtol=1e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_scaled_rows_if_the_diagonal_does_not_stay_the_largest(dtype):
    """Each diagonal entry is the largest in its column, but not after the first step."""
    big = 2. / np.finfo(dtype).eps
    A = sp.csr_matrix(np.array([[1, .75, 0], [.5, 1, 0], [0, .875, big]], dtype=dtype))
    M = schurilu.superlu(A, droptol=0, ordering="natural")
    assert M.row_scale is not None
    np.testing.assert_allclose(M.solve(np.array([1.75, 1.5, big], dtype=dtype)), 1, rtol=1e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_unscaled_rows_when_their_pivots_are_better(dtype):
    """The units of the columns hide a good pivot from the scaled rows."""
    eps = np.finfo(dtype).eps
    big = 2.**np.round(-np.log2(eps) + 4)
    A = sp.csr_matrix(np.array([[1, big, 0], [1, 1, 0], [0, 0, 1]], dtype=dtype))
    M = schurilu.superlu(A, droptol=0, ordering="natural")
    np.testing.assert_allclose(M.solve(np.array([1 + big, 2, 1], dtype=dtype)), 1, rtol=1e-5)
    At = sp.csr_matrix(A.T)
    M = schurilu.superlu(At, droptol=0, ordering="natural")
    np.testing.assert_allclose(M.solve(np.array([2, 1 + big, 1], dtype=dtype)), 1, rtol=1e-5)


@pytest.mark.parametrize("dtype,n", [(np.float32, 29), (np.float64, 58)])
def test_scaled_rows_come_first(dtype, n):
    """The elimination of the unscaled rows meets a zero pivot, although the matrix is well conditioned."""
    A = np.eye(n) - np.tri(n, k=-1)
    A[:, -2:] = 1
    A[-1, -2] = A[-2, -1] = 0
    A[0, -1] = 64
    A = sp.csr_matrix(A, dtype=dtype)
    check_ones(A, schurilu.superlu(A, droptol=0, ordering="natural"))


def test_scaled_rows_keep_their_digits():
    """Rows and columns in units from 1e-6 to 1e6, as accurate as the factors of the scaled rows."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        A = sp.random(30, 30, density=4 / 30, random_state=rng).toarray() + np.diag(rng.uniform(1, 2, 30))
        r, c = np.exp(rng.uniform(-15, 15, (2, 30)))
        A = r[:, None] * A * c
        b = A @ rng.standard_normal(30)
        x = schurilu.superlu(sp.csr_matrix(A), droptol=0, ordering="natural").solve(b)
        assert np.max(np.abs(A @ x - b) / (np.abs(A) @ np.abs(x) + np.abs(b))) < 1e-13


def test_inaccurate_factors_warn():
    n = 32
    A = np.eye(n, dtype=np.float32) - np.tri(n, k=-1, dtype=np.float32)
    A[:, -1] = 1
    A[-1] /= 32
    with pytest.warns(RuntimeWarning, match="inaccurate"):
        schurilu.superlu(sp.csr_matrix(A), droptol=0, ordering="natural")


@pytest.mark.parametrize("n", [64, 256])
def test_pivots_of_an_unscaled_matrix_do_not_fill(n):
    """Most diagonal entries are the largest of their columns, but not the first one."""
    A = 2 * np.eye(n)
    A[1:, 0] = A[-1] = A[2, 1] = 1
    A[-1, 0] = A[-1, -1] = 64
    A[1, -1] = 16
    A = sp.csr_matrix(A)
    M = schurilu.superlu(A, droptol=0, ordering="natural")
    assert M.nnz < 6 * n
    check_ones(A, M)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_singular_matrices_with_uneven_rows(dtype):
    for A in ([[5, 3, 0], [105, 63, 256], [0, 0, 512]], [[1, 0, 1], [0, 1, 1], [155, 8, 163]]):
        for units in (1, 2.**20):
            with pytest.raises(RuntimeError, match="singular"):
                schurilu.superlu(sp.csr_matrix(np.array(A, dtype=dtype) * units), droptol=0, ordering="natural")
    # Nearly singular, which is no reason to reject it.
    A = np.array([[1, 1, 0], [1, 1, 1], [2, 0, 4 / np.finfo(dtype).eps]], dtype=dtype)
    M = schurilu.superlu(sp.csr_matrix(A), droptol=0, ordering="natural")
    np.testing.assert_array_equal(M.solve(A[:, 1]), [0, 1, 0])
    eps = np.finfo(dtype).eps
    A = sp.csr_matrix(np.array([[1, 1], [64, 64 * (1 + 4 * eps)]], dtype=dtype))
    np.testing.assert_array_equal(schurilu.superlu(A, droptol=0).solve(A @ np.array([1, 0], dtype=dtype)), [1, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("decades", [1, 4, 12])
def test_uneven_rows_give_no_warning(dtype, decades):
    T = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(20, 20))
    I = sp.eye(20)
    wind = sp.diags([-1, 1], [-1, 0], shape=(20, 20))
    rows = sp.diags(10**np.random.default_rng(0).uniform(-decades, decades, 400))
    for A in (sp.kron(T, I) + sp.kron(I, T), sp.kron(T, I) + sp.kron(I, T + wind)):
        A = sp.csr_matrix(rows @ A, dtype=dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            M = schurilu.superlu(A, droptol=0)
        x = M.solve(A.astype(float) @ np.ones(400))
        np.testing.assert_allclose(x, 1, rtol=1e4 * np.finfo(dtype).eps)


def test_right_hand_sides_of_python_numbers():
    M = schurilu.superlu(sp.diags([1., 64., 1.]), droptol=0)
    for b in ([1, 2**70, 3], [Fraction(1, 2), Fraction(3), 1], [1, 2j, 2**70]):
        x = np.array([complex(v) for v in b]) / [1, 64, 1]
        np.testing.assert_array_equal(M.solve(np.array(b, dtype=object)), x)
    b = np.array([np.complex64(2 + 3j), np.float32(64), np.complex64(1j)], dtype=object)
    np.testing.assert_array_equal(M.solve(b), [2 + 3j, 1, 1j])


@pytest.mark.parametrize("dtype,units", [
    (np.float32, [1e20, 1e10, 1e-5, 1e-20]), (np.complex64, [1e20, 1e10, 1e-5, 1e-20]),
    (np.float64, [1e160, 1, 1e-150, 1e-165]), (np.complex128, [1e160, 1, 1e-150, 1e-165])])
def test_scaling_does_not_underflow(dtype, units):
    A = (np.array([[4, 1, 0, 1], [1, 5, 1, 0], [0, 1, .02, .005], [0, 0, .01, .03]]) * units).astype(dtype)
    x = np.arange(1, 5) / units
    M = schurilu.superlu(sp.csr_matrix(A), droptol=0)
    np.testing.assert_allclose(M.solve(A.astype(complex) @ x) * units, np.arange(1, 5),
                               rtol=1e4 * np.finfo(dtype).eps)


def test_scaled_right_hand_sides_do_not_underflow():
    A = np.array([[1e200, 1e100], [1e202, 5e102]])
    B = np.array([[3e-115, 3e-120, 0, 3], [5e-115, 5e-120, 0, 5]])
    M = schurilu.superlu(sp.csr_matrix(A), droptol=0, ordering="natural")
    assert M.row_scale is not None
    (a, b), (c, d) = [[Fraction(v) for v in row] for row in A.tolist()]
    X = [[float((d * f - b * g) / (a * d - b * c)), float((a * g - c * f) / (a * d - b * c))]
         for f, g in zip(*[[Fraction(v) for v in row] for row in B.tolist()])]
    np.testing.assert_allclose(M.solve(B).T, X, rtol=1e-14)
    np.testing.assert_allclose(M.solve(B[:, 1]), X[1], rtol=1e-14)


@pytest.mark.parametrize("dtype,p,q", [(np.float32, 60, 100), (np.complex64, 60, 100),
                                       (np.float64, 500, 900), (np.complex128, 500, 900)])
def test_scaled_right_hand_sides_keep_small_entries(dtype, p, q):
    """Entries far below the largest one of their column, also farther than dtype reaches."""
    A = sp.csr_matrix(np.array([[1, 2.**p, 0], [0, 2.**(p - 1), 0], [0, 0, 1]], dtype=dtype))
    M = schurilu.superlu(A, droptol=0)
    assert M.row_scale is not None
    unit = 1j if np.iscomplexobj(A) else 1
    b = unit * np.array([[1, 0, 2.**q], [2.**-q, 0, 2.**q], [0, 0, 0]], dtype=dtype).T
    np.testing.assert_array_equal(M.solve(b), b)
    for column in b.T:
        np.testing.assert_array_equal(M.solve(column), column)


@pytest.mark.parametrize("dtype,p", [(np.float32, 80), (np.complex64, 80),
                                     (np.float64, 550), (np.complex128, 550)])
def test_solutions_with_entries_of_very_different_size(dtype, p):
    A = sp.csr_matrix(np.array([[0, 1], [64, 0]], dtype=dtype))
    M = schurilu.superlu(A, droptol=0)
    assert M.row_scale is not None
    x = np.array([[2.**p, 2.**-p, 1, 0], [2.**-p, 2.**p, 2.**-p, 2.**-p]], dtype=dtype)
    np.testing.assert_array_equal(M.solve(A @ x), x)
    for column in x.T:
        np.testing.assert_array_equal(M.solve(A @ column), column)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("units", [1, 64])
def test_overflow_in_one_block_keeps_the_others(dtype, units):
    n = 80
    growth = np.eye(n) - np.tri(n, k=-1)
    growth[:, -1] = 1
    d = np.where(np.arange(n + 1) % 2, units, 1)
    A = sp.diags(d) @ sp.block_diag(([[2.**-45]], 2.**45 * growth))
    b = d * np.r_[2.**-45, np.full(n, 2.**50)]
    M = schurilu.superlu(sp.csr_matrix(A, dtype=dtype), droptol=0, ordering="natural")
    np.testing.assert_allclose(M.solve(b)[[0, -1]], [1, 32], rtol=1e-6)


def test_scale_must_be_a_boolean():
    with pytest.raises(TypeError, match="scale must be a boolean"):
        schurilu.superlu(sp.eye(3), droptol=0, scale="rows")


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_armsc_last_level_with_uneven_rows(dtype):
    A, x = uneven_rows(dtype)
    M = schurilu.arms(A, variant="armsc", nlev=0, droptol_last=0)
    assert M.last_solver == "splu"
    np.testing.assert_allclose(M.solve(A @ x), x, rtol=0, atol=1e-5)


@pytest.mark.parametrize("dtype,z", [(np.complex64, 3e38 + 3e38j), (np.complex128, 1.5e308 + 1.5e308j)])
def test_entries_whose_modulus_overflows(dtype, z):
    """SuperLU itself returns zeros here."""
    B = np.array([[1, .1, 0], [.1, -1, .2], [0, .2, 1]])
    b = np.array([64, 128, -64], dtype=dtype)
    A = (B * z).astype(dtype)
    x = np.linalg.solve(B, b) * 2.**-10 / (z * 2.**-10)
    for M in (schurilu.superlu(A, droptol=0),
              schurilu.arms(A, variant="armsc", nlev=0, droptol_last=0)):
        np.testing.assert_allclose(M.solve(b) / abs(x).max(), x / abs(x).max(),
                                   atol=100 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_ordinary_right_hand_sides_take_the_short_path(monkeypatch, dtype):
    """One multiplication gives the same result as the search for entries out of range."""
    module = sys.modules[schurilu.superlu.__module__]
    A, _ = uneven_rows(dtype, 8)
    M = schurilu.superlu(A, droptol=0)
    assert M.row_scale is not None
    rng = np.random.default_rng(1)
    B = rng.standard_normal((24, 3))
    B[::5] = 0
    blocks = [B, np.asfortranarray(B), B[:, :1], B[:, 1], B.astype(np.float32), np.rint(9 * B).astype(int),
              B + 1j * rng.standard_normal(B.shape), 1j * B, np.zeros((24, 2)), np.zeros((24, 0))]
    with monkeypatch.context() as patch:
        patch.setattr(module, "_scale_ordinary_rhs", lambda *args: None)
        expected = [M.solve(b) for b in blocks]
    monkeypatch.setattr(module, "_scale_rhs", None)
    for b, x in zip(blocks[:-1], expected):
        y = M.solve(b)
        assert y.dtype == x.dtype and y.shape == b.shape
        np.testing.assert_allclose(y, x, rtol=1e3 * np.finfo(dtype).eps, atol=0)
    monkeypatch.undo()
    assert M.solve(blocks[-1]).shape == (24, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_scaled_right_hand_side_does_not_overflow_the_solution(dtype):
    """Scaling this right-hand side up to ordinary size brings the solution out of range."""
    A = np.array([[1.485528e28, 512.], [2.7021598e16, 2.7939677e-09]], dtype=dtype)
    x = np.array([0, -2.**-42], dtype=dtype)
    M = schurilu.superlu(sp.csr_matrix(A), droptol=0)
    assert M.row_scale is not None
    np.testing.assert_allclose(M.solve(A @ x), x, rtol=1e-5, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("units", [1, 64])
def test_substitution_that_leaves_the_range(monkeypatch, dtype, units):
    """The elimination doubles b in each of 124 steps, but b and x are small."""
    n = 125
    A = np.eye(n) - np.tri(n, k=-1)
    A[:, -1] = 1
    d = np.where(np.arange(n) % 3 == 2, units, 1)[:, None]
    # Keep the scaled factors, which a trial solve rejects.
    monkeypatch.setattr(sys.modules[schurilu.superlu.__module__], "_trial_errors", lambda *args: np.zeros(2))
    M = schurilu.superlu(sp.csr_matrix(d * A, dtype=dtype), droptol=0, ordering="natural")
    assert (M.row_scale is None) == (units == 1)
    sizes = np.array([32, 0, 2.**-10, 32j if dtype == np.complex64 else 32])
    b = d * np.ones((n, 1)) * sizes
    # The other entries are rounding errors of numbers up to 2**129 in some BLAS libraries.
    y = M.solve(b)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[-1], sizes, rtol=1e-6)
    np.testing.assert_allclose(M.solve(b[:, 0])[-1], sizes[0], rtol=1e-6)
    b[0, 0] = np.nan
    y = M.solve(b)
    assert np.isnan(y[-1, 0])
    np.testing.assert_allclose(y[-1, 1:], sizes[1:], rtol=1e-6)
