import sys
import warnings

import numpy as np
import pytest
from scipy import sparse

from schurilu import (
    GeMSLR, arms, backend, factor_nnz, fgmres, ilu0, iluc, iluk, ilut, ilutp, nested_dissection,
)
from schurilu.preconditioners._base import _TypicalSize
from schurilu.utils import fd3d


BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("factor, options", [(ilut, {}), (ilutp, {}), (ilut, {"row_scale": "l2"})])
@pytest.mark.parametrize("tol", [0., .5])
def test_large_row_keeps_upper_entry(name, factor, options, tol):
    A = 1.5e308 * np.array([[1., .9], [0., 1.]])
    with np.errstate(over="raise", invalid="raise"):
        M = factor(A, droptol=tol, lfil=2, backend=name, **options)
    assert M.U[0, 1] == A[0, 1]
    np.testing.assert_allclose(M.solve(A[:, 1]), [0., 1.], atol=1e-15)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("factor", [ilu0, iluk, ilut, ilutp, iluc])
@pytest.mark.parametrize("dtype, scale", [(np.complex64, 2e38), (np.complex128, 1e308)])
def test_large_complex_pivot(name, factor, dtype, scale):
    b = np.array([complex(scale, -scale)], dtype=dtype)
    with np.errstate(over="raise", invalid="raise"):
        M = factor(b[:, None], backend=name)
        x = M.solve(b)
    np.testing.assert_allclose(x, [1.], rtol=4 * np.finfo(dtype).eps)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("factor", [ilu0, iluk, ilut])
def test_complex_row_with_unrepresentable_modulus(name, factor):
    A = 1.4e308 * np.array([[1., 1. + 1j], [0., 1.]])
    with np.errstate(over="raise", invalid="raise"):
        M = factor(A, backend=name)
        x = M.solve(A[:, 1])
    assert M.n_pivot_replaced == 0
    np.testing.assert_allclose(x, [0., 1.], atol=1e-15)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("tol", [0., .4])
def test_ilutp_unrepresentable_row_mean(name, tol):
    A = 1.4e308 * np.array([[1. + 1j, 1. + 1j], [0., 1.]])
    with np.errstate(over="raise", invalid="raise"):
        M = ilutp(A, droptol=tol, backend=name)
        x = M.solve(A[:, 1])
    np.testing.assert_allclose(x, [0., 1.], atol=1e-15)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("nB", [1, 2])
@pytest.mark.parametrize("scale", [2.**10, 2.**-10])
@pytest.mark.parametrize("row_scale", ["mean", "l2"])
def test_lower_threshold_in_original_units(name, nB, scale, row_scale):
    A = scale * np.array([[4., 1.], [1., 4.]])
    options = dict(nB=nB, droptol=.1, row_scale=row_scale, backend=name)
    M = ilut(A, drop_lower="coefficient", **options)
    assert M.L[1, 0] == .25
    A[1, 0] = scale * .1
    M = ilut(A, drop_lower="coefficient", **options)
    assert M.L[1, 0] == 0


@pytest.mark.parametrize("name", BACKENDS)
def test_lower_fill_ranks_surviving_multipliers(name):
    A = np.array([[10., 0., 0.], [0., 1., 0.], [3., 2., 1.]])
    M = ilut(A, droptol=.2, lfil=1, drop_lower="coefficient", backend=name)
    np.testing.assert_array_equal(M.L.toarray()[2], [0., 2., 0.])


def test_invalid_lower_threshold():
    with pytest.raises(ValueError, match="drop_lower"):
        ilut(np.eye(1), drop_lower="bad")


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("factor, tol, kept", [(ilutp, .95, True), (ilut, 1.05, False)])
@pytest.mark.parametrize("dtype, scale", [(np.complex64, 2.8e38), (np.complex128, 1.4e308)])
def test_threshold_above_largest_real(name, factor, tol, kept, dtype, scale):
    A = scale * np.array([[1. + 1j, 1. + 1j], [0., 1.]], dtype=dtype)
    with np.errstate(over="raise", invalid="raise"):
        M = factor(A, droptol=tol, backend=name)
    assert M.U[0, 1] == (A[0, 1] if kept else 0.)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("factor, options", [(ilut, {}), (ilutp, {"permtol": 0})])
def test_rank_unrepresentable_moduli(name, factor, options):
    A = 1e308 * np.array([[.9, 1.3 + 1.3j, 1.6 + 1.6j], [0., 1., 0.], [0., 0., 1.]])
    M = factor(A, droptol=0., lfil=1, backend=name, **options)
    assert M.U[0, 1] == 0.
    assert M.U[0, 2] == A[0, 2]


@pytest.mark.parametrize("name", BACKENDS)
def test_ilutp_keeps_smallest_nonzero_with_zero_threshold(name):
    A = np.array([[1e308 + 1e308j, np.nextafter(0., 1.)], [0., 1.]])
    M = ilutp(A, droptol=0., backend=name)
    assert M.U[0, 1] == A[0, 1]


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("exponent", [-600, 600])
def test_iluc_diagonal_update(name, dtype, exponent):
    A = np.array([[2., 1.], [1., 2.]], dtype=dtype) * 2.**exponent
    z = np.ones(2, dtype=dtype)
    with np.errstate(over="raise", invalid="raise"):
        M = iluc(A, droptol=0, lfil=2, backend=name)
    assert M.n_pivot_replaced == 0
    np.testing.assert_allclose(M.solve(A @ z), z, rtol=1e-15)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("drop", [1, "matlab"])
@pytest.mark.parametrize("tol", [0., .01])
def test_iluc_scaled_threshold(name, drop, tol):
    A = np.array([[1.5, 1.2], [0., 1.5]]) * 1e308
    with np.errstate(over="raise", invalid="raise"):
        M = iluc(A, droptol=tol, lfil=2, drop=drop, backend=name)
    assert M.U[0, 1] == A[0, 1]
    np.testing.assert_allclose(M.solve(A[:, 1]), [0., 1.], atol=1e-15)


@pytest.mark.parametrize("name", BACKENDS)
def test_ilutp_near_complex_drop_threshold(name):
    z = 2.75e38 + 2.75e38j
    A = np.array([[z, 1.9543154e36], [0., z]], np.complex64)
    assert abs(complex(A[0, 1])) > .01 * sum(map(abs, map(complex, A[0]))) / 2
    M = ilutp(A, droptol=.01, lfil=2, backend=name)
    assert M.U.dtype == np.complex64
    assert M.U[0, 1] == A[0, 1]
    np.testing.assert_allclose(M.solve(A[:, 1]), [0., 1.], rtol=2e-7, atol=2e-7)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_upper_diagonal_at_dtype_limit(name, dtype):
    A = np.array([[np.finfo(dtype).max]], dtype=dtype)
    with np.errstate(over="raise", invalid="raise"):
        M = ilu0(A, backend=name)
        L, U = M.to_complete()
    assert U.dtype == dtype
    np.testing.assert_array_equal((L @ U).toarray(), A)


@pytest.mark.parametrize("name", BACKENDS)
def test_ilutp_pivot_diagnostics(name):
    result = ilutp(np.diag([2., 0., 0.]), backend=name)
    assert result.n_pivot_replaced == result.nzero_pivots == 2
    assert result.first_pivot_replaced == 1


def _unsymmetric(n, dtype, seed=3):
    rng = np.random.default_rng(seed)
    A = sparse.random(n, n, density=.1, random_state=rng, data_rvs=rng.standard_normal).toarray()
    if np.dtype(dtype).kind == "c":
        A = A + 1j * A[::-1]
    A += np.diag(2. + rng.random(n))
    return (A * 10**rng.uniform(-1, 1, (n, 1)) * 10**rng.uniform(-1, 1, n)).astype(dtype)


_THRESHOLD_RULES = [
    (ilut, {}), (ilut, {"row_scale": "l2"}), (ilut, {"drop_lower": "multiplier"}),
    (ilut, {"drop_fill": False}), (ilut, {"drop_row": False}), (ilut, {"modified": True}),
    (ilut, {"nB": 25}), (ilut, {"nB": 25, "drop_lower": "multiplier"}), (ilutp, {}),
    *((iluc, {"drop": drop}) for drop in (0, 1, 2, 3, 4, "matlab")),
]


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("factor, options", _THRESHOLD_RULES)
def test_drop_rules_do_not_depend_on_units(name, dtype, factor, options):
    A = _unsymmetric(40, dtype)
    M = factor(A, droptol=.05, lfil=6, backend=name, **options)
    assert 0 < M.L.nnz and 0 < M.U.nnz
    for exponent in (-30, 30):
        c = np.finfo(dtype).dtype.type(2.)**exponent
        N = factor(c * A, droptol=.05, lfil=6, backend=name, **options)
        pairs = [(N.L, M.L), (N.U, c * M.U)]
        if M.S is not None:
            pairs.append((N.S, c * M.S))
        for X, Y in pairs:
            np.testing.assert_array_equal(X.toarray(), Y.toarray())
        np.testing.assert_array_equal(N.D[:M.nB] * c, M.D[:M.nB])


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("build", [
    GeMSLR, lambda A: arms(A, variant="armsc"), lambda A: arms(A, variant="armsc", last="ilut"),
], ids=["gemslr", "armsc", "armsc-ilut"])
def test_multilevel_ilut_does_not_depend_on_units(name, build):
    A = fd3d(8, 8, 8).tocsr()
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    with backend.use_backend(name):
        M = build(A)
        x = M.solve(b)
        for c in (2.**-20, 2.**20):
            N = build(c * A)
            assert factor_nnz(N) == factor_nnz(M)
            np.testing.assert_allclose(c * N.solve(b), x, rtol=1e-12)


@pytest.mark.parametrize("name", BACKENDS)
def test_default_ilut_does_not_depend_on_row_scaling(name):
    A = _unsymmetric(40, float)
    d = 2.**np.random.default_rng(1).integers(-20, 21, 40)
    M = ilut(A, droptol=.05, lfil=40, backend=name)
    N = ilut(d[:, None] * A, droptol=.05, lfil=40, backend=name)
    np.testing.assert_array_equal(N.L.toarray(), d[:, None] * M.L.toarray() / d)
    np.testing.assert_array_equal(N.U.toarray(), d[:, None] * M.U.toarray())


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("nB, tol", [(2, .1), (1, [.9, .1, .9])])
def test_multiplier_is_compared_with_the_tolerance(name, nB, tol):
    for multiplier, kept in [(.125, True), (.0625, False)]:
        A = np.array([[8., 1.], [8 * multiplier, 100.]])
        M = ilut(A, droptol=tol, nB=nB, drop_lower="multiplier", backend=name)
        assert (M.L[1, 0] != 0) == kept
        M = ilut(A, droptol=tol, nB=nB, backend=name)
        assert M.L[1, 0] == 0


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("factor, options", [
    (ilu0, {}), (ilu0, {"modified": True}), (iluk, {"lfil": 1}), (ilut, {"droptol": .05}),
    (ilutp, {"droptol": .05}), (ilutp, {"droptol": .05, "permtol": 0}),
    *((iluc, {"droptol": .05, "drop": drop}) for drop in (0, 1, 2, 3, 4, "matlab")),
])
def test_replaced_pivots_do_not_depend_on_units(name, dtype, factor, options):
    A = _unsymmetric(40, dtype)
    A[5] = 0                                   # an all-zero row
    A[9] = 0
    A[:, 9] = 0                                # nothing in the row and column
    A[30:, 30:] = 0                            # nothing right of or below the pivots
    A[20, 20] = 0
    with pytest.warns(RuntimeWarning, match="zero or tiny pivot"):
        M = factor(A, backend=name, **options)
    for exponent in (-30, 30):
        c = np.finfo(dtype).dtype.type(2.)**exponent
        with pytest.warns(RuntimeWarning, match="zero or tiny pivot"):
            N = factor(c * A, backend=name, **options)
        assert N.n_pivot_replaced == M.n_pivot_replaced
        np.testing.assert_array_equal(N.L.toarray(), M.L.toarray())
        np.testing.assert_array_equal(N.U.toarray(), c * M.U.toarray())
        np.testing.assert_array_equal(N.D * c, M.D)


@pytest.mark.parametrize("name", BACKENDS)
def test_iluc_pivot_with_nothing_beyond_it(name):
    A = np.array([[2., 0., 1.], [0., 0., 0.], [3., 0., 1.5]])
    with pytest.warns(RuntimeWarning, match="replaced 2 zero or tiny pivot"):
        M = iluc(A, droptol=0, backend=name)
    np.testing.assert_allclose(1 / M.D, [2., .03 * 7.5 / 4, .03 * 2.], rtol=1e-14)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("drop", [0, 1, 2, 3, 4, "matlab"])
def test_iluc_replaces_the_rounding_error_of_a_zero_pivot(name, drop):
    A = np.array([[1, 1/3, 0], [1/3, 1/9, 1], [0, 1, 1]])
    x = np.array([1., 2, 3])
    with pytest.warns(RuntimeWarning, match=r"replaced 1 zero or tiny pivot\(s\), first in row 1"):
        M = iluc(A.astype(np.float32), droptol=0, drop=drop, backend=name)
    np.testing.assert_allclose(M.solve((A @ x).astype(np.float32)), x, atol=2e-3)
    for c in np.linspace(1, 2, 11):
        with pytest.warns(RuntimeWarning, match=r"replaced 1 zero or tiny pivot\(s\), first in row 1"):
            M = iluc(c * A, droptol=0, drop=drop, backend=name)
        np.testing.assert_allclose(M.D[1] * c, -1e4, rtol=1e-12)
        np.testing.assert_allclose(M.solve(c * A @ x), x, atol=1e-3)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("drop", [0, 1, 2, 3, 4, "matlab"])
@pytest.mark.parametrize("dtype, rows, droptol, sign", [
    (np.float32, [[1e-12, 1], [1, 1e4]], 0, -1),
    (np.float32, [[1e-12, 1], [1, -1e4]], 0, 1),
    (np.float64, [[1, 1, 0], [1, 1 - 2**-52, 1], [0, 1, 2]], .4999, -1),
    (np.float64, [[1, 1, 0], [1, 1 - 2**-52, 1], [0, 1, -2]], .4999, 1),
    (np.complex128, [[0, 1j], [1j, 1e4]], 0, 1), (np.complex128, [[0, 1], [1, 1e4]], 0, -1),
])
def test_iluc_replaced_pivot_does_not_cancel_the_next_one(name, drop, dtype, rows, droptol, sign):
    A = np.array(rows, dtype=dtype)
    b = np.eye(len(A), dtype=dtype)[-1]
    with pytest.warns(RuntimeWarning, match="replaced 1 zero or tiny pivot"):
        M = iluc(A, droptol=droptol, drop=drop, backend=name)
    assert np.sign((1 / M.D[len(A) - 2]).real) == sign
    assert abs(1 / M.D[-1]) > 1.9 * abs(A[-1, -1])
    x, info = fgmres(A, b, M=M, restart=1, maxiter=20, tol=1e-5)
    assert info == 0 and np.linalg.norm(A @ x - b) <= 1.1e-5


def test_iluc_replaces_a_cancelled_pivot_for_long_double_factors():
    A = np.array([[5., 5, 0], [3, 3, 4], [0, 1, 1]])
    with pytest.warns(RuntimeWarning, match=r"replaced 1 zero or tiny pivot\(s\), first in row 1"):
        M = iluc(A, droptol=0, dtype=np.longdouble, backend="python")
    np.testing.assert_allclose(M.solve(A[:, 2]).astype(float), [0, 0, 1], atol=1e-10)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("drop", [0, 1, 2, 3, 4, "matlab"])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_iluc_keeps_exact_pivots_of_single_precision_matrices(name, drop, dtype):
    A = np.array([[1, 1], [1, 1 + 2.**-20]], dtype)
    M = iluc(A, droptol=0, drop=drop, backend=name)
    assert M.n_pivot_replaced == 0
    np.testing.assert_array_equal(M.solve(A[:, 1]), [0, 1])


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("A, pivots", [
    ([[1, 0], [1e20, 1]], [1, 1]), ([[1, 1e20], [0, 1]], [1, 1]),
    ([[1, 2, 0], [1e20, 3e20, 1e20], [0, 1, 4]], [1, 1e20, 3]),
], ids=["lower", "upper", "row"])
def test_iluc_keeps_pivots_next_to_large_entries(name, A, pivots):
    M = iluc(np.array(A, dtype=float), droptol=0, backend=name)
    assert M.n_pivot_replaced == 0
    np.testing.assert_allclose(1 / M.D, pivots, rtol=1e-14)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_iluc_keeps_accurate_pivots_in_badly_scaled_matrices(name, dtype):
    rng = np.random.default_rng(0)
    n, d = 12, np.array([1, 1, 2.**60, 1, 2.**60, 1])
    T = 4*np.eye(6) - np.eye(6, k=1) - np.eye(6, k=-1)
    cases = [(np.array([[4, 1e17], [1e17, 1e36]]), np.ones(2), np.array([1, 1e-17])),
             (d[:, None] * T * d, 1 / d, 1 / d)]
    for _ in range(20):
        row, col = 10.**rng.uniform(-12, 12, (2, n))
        B = rng.uniform(-1, 1, (n, n)) + n*np.eye(n)
        cases.append((row[:, None] * B * col, 1 / row, 1 / col))
    for A, row, col in cases:
        A, y = A.astype(dtype), np.ones(len(A), dtype)
        M = iluc(A, droptol=0, lfil=None, backend=name)
        assert M.n_pivot_replaced == 0
        np.testing.assert_allclose(M.solve(A @ (col * y)) / col, y, rtol=1e-12)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("A", [[[1e-20, 1], [1, 1]], [[1e-20, 1], [1, 0]], [[1e-10, 1e10], [1e10, 1]]])
def test_iluc_replaces_pivots_that_bury_the_rest(name, A):
    A, x = np.array(A, dtype=float), np.array([1., 2.])
    with pytest.warns(RuntimeWarning, match=r"replaced 1 zero or tiny pivot\(s\), first in row 0"):
        M = iluc(A, droptol=0, backend=name)
    np.testing.assert_allclose(M.solve(A @ x), x, rtol=1e-3)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_iluc_size_of_an_accurate_pivot_does_not_grow_with_droptol(name, dtype):
    A = np.array([[np.finfo(dtype).eps / 4, 1], [1, 2]], dtype)
    with pytest.warns(RuntimeWarning, match=r"replaced 1 zero or tiny pivot\(s\), first in row 0"):
        M = iluc(A, droptol=.4999, backend=name)
    np.testing.assert_allclose(M.solve(np.array([0, 1], dtype)), [1, 0], atol=2e-3)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
def test_iluc_sign_of_a_rounding_error(name):
    # The second pivot is zero, in 11 * A it is a negative rounding error.
    A = np.array([[3., 3, 0], [2, 2, 1], [0, 1, -99]])
    x = iluc(A, backend=name).solve(A[:, 1])
    for c in (3, 7, 11):
        np.testing.assert_allclose(iluc(c * A, backend=name).solve(c * A[:, 1]), x, rtol=1e-10)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("k", [4, 20])
def test_iluc_finds_singular_leading_blocks(name, k):
    # The pivot k-1 is zero, but many products cancel in it.
    rng, n = np.random.default_rng(k), k + 6
    for _ in range(20):
        A = rng.uniform(-1, 1, (n, n)) + n*np.eye(n)
        A[k-1, :k] = rng.uniform(-1, 1, k-1) @ A[:k-1, :k]
        x = rng.standard_normal(n)
        with pytest.warns(RuntimeWarning, match=f"first in row {k-1}"):
            M = iluc(A, droptol=0, lfil=None, backend=name)
        assert np.linalg.norm(A @ (M.solve(A @ x) - x)) < .02 * np.linalg.norm(A @ x)


def _saddle_point(m, k, coupling):
    """A grid Laplacian with k constraints and a zero block; nonsingular."""
    rng = np.random.default_rng(1)
    entries = coupling * rng.uniform(.5, 1, 4 * k) * rng.choice([-1, 1], 4 * k)
    C = sparse.csr_matrix((entries, (np.repeat(np.arange(k), 4), rng.permutation(m * m)[:4 * k])),
                          shape=(k, m * m))
    return sparse.bmat([[fd3d(m, m), C.T], [C, None]], format="csr")


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("build, steps", [
    (lambda A: GeMSLR(A, nlev=3), 60), (lambda A: GeMSLR(A, nlev=3, ilu_type="iluk"), 60),
    (lambda A: iluc(A, .05), 60),
], ids=["gemslr", "gemslr-iluk", "iluc"])
def test_saddle_point_does_not_depend_on_units(name, build, steps):
    A = _saddle_point(12, 30, .1)
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    with backend.use_backend(name):
        M = build(A)
        x = M.solve(b)
        for c in (2.**-20, 2.**20):
            np.testing.assert_allclose(c * build(c * A).solve(b), x, rtol=1e-10)
        x, info = fgmres(A, b, M=M, tol=1e-8, restart=steps, maxiter=steps)
    assert info == 0
    assert np.linalg.norm(A @ x - b) <= 1.01e-8 * np.linalg.norm(b)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("ilu_type", ["ilut", "iluk"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_gemslr_zero_block_does_not_depend_on_units(name, ilu_type, dtype):
    A = _saddle_point(12, 30, .1).astype(dtype)
    options = dict(p=np.arange(174), lev_ptr=[0, 144, 174], rank_k=0, ilu_type=ilu_type)
    b = np.random.default_rng(0).standard_normal(174).astype(dtype)
    with backend.use_backend(name):
        with pytest.warns(RuntimeWarning, match=f"{ilu_type}: replaced 30 zero or tiny pivot"):
            M = GeMSLR(A, **options)
        zero = M.levels[-1]["ilu_C"]
        assert (zero.n_pivot_replaced, zero.first_pivot_replaced) == (30, 0)
        schur = -(A[144:, :144] @ sparse.diags(1 / A.diagonal()[:144]) @ A[:144, 144:]).diagonal()
        np.testing.assert_allclose(1 / zero.D, schur, rtol=1e-5)
        assert zero.D.dtype == dtype
        x = M.solve(b)
        for exponent in (-20, 20):
            c = np.finfo(dtype).dtype.type(2.)**exponent
            with pytest.warns(RuntimeWarning, match="zero or tiny pivot"):
                N = GeMSLR(c * A, **options)
            np.testing.assert_array_equal(c * N.solve(b), x)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("build", [
    lambda A: GeMSLR(A, p=np.arange(174), lev_ptr=[0, 144, 174], rank_k=0),
    lambda A: arms(A, variant="armsc", last="ilut", tol_ind=.6, droptol=.1, droptol_last=.1),
], ids=["gemslr", "armsc"])
def test_penalties_do_not_set_the_pivots_of_a_zero_block(name, build):
    """Three huge entries dominate the mean of A, but are not in the rows of the zero block."""
    A = _saddle_point(12, 30, .1).tolil()
    b = np.random.default_rng(0).standard_normal(174)
    steps = []
    with backend.use_backend(name):
        for penalty in (1e4, 1e8, 1e12, 1e30):
            A[0, 0] = A[11, 11] = A[22, 22] = penalty
            K, residuals = A.tocsr(), []
            x, info = fgmres(K, b, M=build(K), tol=1e-8, restart=60, maxiter=60,
                             callback=residuals.append)
            assert info == 0 and np.linalg.norm(K @ x - b) <= 1.01e-8 * np.linalg.norm(b)
            steps.append(len(residuals))
    assert max(steps) <= min(steps) + 1


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("build", [
    lambda A: GeMSLR(A, p=np.arange(174), lev_ptr=[0, 144, 174]),
    lambda A: arms(A, variant="armsc", last="ilut", tol_ind=.6, droptol=.1, droptol_last=.1),
], ids=["gemslr", "armsc"])
def test_huge_entries_in_rows_of_a_zero_block(name, build):
    """Two huge entries set the pivots of their own rows, not those of the whole block."""
    b = np.random.default_rng(0).standard_normal(174)
    for huge in (1e3, 1e6):
        A = _saddle_point(12, 30, .1)
        A[145, A[145].indices[0]] = A[A[:, 160].tocoo().row[0], 160] = huge
        with backend.use_backend(name):
            x, info = fgmres(A, b, M=build(A), tol=1e-8, restart=60, maxiter=45)
        assert info == 0
        assert np.linalg.norm(A @ x - b) <= 1.01e-8 * np.linalg.norm(b)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("seed", range(3))
def test_gemslr_zero_block_follows_row_and_column_scaling(name, dtype, seed):
    rng = np.random.default_rng(seed)
    A = _saddle_point(12, 30, .1).astype(dtype)
    if dtype is np.complex128:
        A.data *= np.exp(.3j * rng.standard_normal(A.nnz))
    rows, columns = 2.**rng.integers(-10, 11, (2, 174))
    K = sparse.csr_matrix(sparse.diags(rows) @ A @ sparse.diags(columns))
    options = dict(p=np.arange(174), lev_ptr=[0, 144, 174], rank_k=0, ilu_type="iluk")
    b = rng.standard_normal(174).astype(dtype)
    with backend.use_backend(name):
        x = GeMSLR(A, **options).solve(b)
        np.testing.assert_allclose(columns * GeMSLR(K, **options).solve(rows * b), x, rtol=1e-12)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("seed", [2, 3, 4])
def test_gemslr_converges_with_badly_scaled_rows_and_columns(name, seed):
    rng = np.random.default_rng(seed)
    rows, columns = 10.**rng.uniform(-3, 3, (2, 174))
    A = sparse.csr_matrix(sparse.diags(rows) @ _saddle_point(12, 30, .1) @ sparse.diags(columns))
    b = rng.standard_normal(174)
    with backend.use_backend(name):
        M = GeMSLR(A, p=np.arange(174), lev_ptr=[0, 144, 174], rank_k=0, ilu_type="iluk")
        x, info = fgmres(A, b, M=M, tol=1e-8, restart=174, maxiter=60)
    assert info == 0
    assert np.linalg.norm(A @ x - b) <= 1.01e-8 * np.linalg.norm(b)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("huge", [1e8, 1e12])
def test_gemslr_zero_block_with_a_dominant_coupling(name, huge):
    """Its square would be a Schur pivot that hides the rest of its row."""
    A = _saddle_point(12, 30, .1)
    for row in (145, 159):
        column = A[row].indices[0]
        A[row, column] = A[column, row] = huge
    b = A @ np.random.default_rng(0).standard_normal(174)
    with backend.use_backend(name):
        M = GeMSLR(A, p=np.arange(174), lev_ptr=[0, 144, 174])
        x, info = fgmres(A, b, M=M, tol=1e-8, restart=100, maxiter=100)
    assert info == 0


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype, tol, steps", [(np.float32, 1e-4, 20), (np.float64, 1e-8, 26)])
@pytest.mark.parametrize("seed", [1, 2])
def test_gemslr_zero_block_below_a_nearly_singular_inner_level(name, dtype, tol, steps, seed):
    """The constraints mostly act on the first level, so the second one is nearly singular."""
    k, n, rng = 40, 144, np.random.default_rng(seed)
    C = sparse.random(k, n, 4 / n, random_state=rng, format="csr") + sparse.eye(k, n)
    A = sparse.csr_matrix(sparse.bmat([[fd3d(12, 12), C.T], [C, None]])).astype(dtype)
    b = (A @ np.ones(n + k)).astype(dtype)
    with backend.use_backend(name):
        M = GeMSLR(A, p=np.arange(n + k), lev_ptr=[0, 72, n, n + k])
        x, info = fgmres(A, b, M=M, tol=tol, restart=60, maxiter=steps)
    assert info == 0


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("small", [1e-20, 1e-8])
@pytest.mark.parametrize("scale", [1., 1e3])
def test_gemslr_zero_block_with_a_misleading_diagonal(name, dtype, small, scale):
    """Without the coupling in the first block, the Schur diagonal looks like -small instead of 1."""
    A = np.array([[1, 1, 0, 1], [0, 1, 1, 1], [1, small, 0, 0], [0, 1, 0, 0]], dtype=dtype)
    d = scale**np.array([1, -1, 1, -1])
    A, b = d[:, None] * A / d, d * np.arange(1., 5.)
    with backend.use_backend(name):
        M = GeMSLR(A, p=np.arange(4), lev_ptr=[0, 2, 4])
        x, info = fgmres(A, b, M=M, tol=1e-8, restart=4, maxiter=8)
    assert info == 0 and np.linalg.norm(A @ x - b) <= 1.01e-8 * np.linalg.norm(b)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
def test_zero_block_ignores_tiny_entries(name):
    n = 60
    A = np.full((n, n), 1e-16)
    np.fill_diagonal(A, 1)
    A[0, -1] = A[-1, 0] = 1
    A[-1, -1] = 0
    b, steps = np.arange(1., n + 1), []
    with backend.use_backend(name):
        M = GeMSLR(A, p=np.arange(n), lev_ptr=[0, n-1, n], rank_k=0)
        x, info = fgmres(A, b, M=M, tol=1e-8, restart=4, maxiter=4, callback=steps.append)
    assert info == 0
    np.testing.assert_allclose(1 / M.levels[-1]["ilu_C"].D, .02)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_armsc_finds_a_singular_last_level(name, dtype):
    # Dropping leaves the singular Schur complement [[3, 9], [34, 102]].
    A = np.array([[16, 0, 1], [0, 102, 34], [3, 9, 3]], dtype)
    b = np.ones(3, dtype)
    with backend.use_backend(name):
        with pytest.warns(RuntimeWarning, match="using ILUT there"):
            M = arms(A, variant="armsc", nlev=1, droptol=.5, tol_ind=.9, droptol_last=0)
        x, info = fgmres(A, b, M=M, tol=1e-8, restart=3, maxiter=30)
    assert info == 0
    np.testing.assert_allclose(A @ x, b, atol=1e-7)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("A", [
    [[1, 1, 0], [0, 2.**-54, 1], [0, 0, 1]], [[1, 1, 0], [1, 1 + 2.**-50, 1], [0, 0, 1]],
], ids=["triangular", "exact difference"])
def test_armsc_keeps_exact_small_pivots_of_the_last_level(name, dtype, A):
    A = np.array(A, dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = arms(A, variant="armsc", nlev=0, droptol_last=0, backend=name)
    np.testing.assert_allclose(M.solve(A[:, 1]), [0, 1, 0], atol=1e-14)


@pytest.mark.parametrize("name", BACKENDS)
def test_armsc_keeps_the_lu_of_a_last_level_with_growth(name):
    n = 103
    A = np.eye(n) - np.tri(n, k=-1)
    A[:, -2:] = 1
    A[-1, :-1] = 0
    q = np.argsort(nested_dissection(A, backend="python"))
    A = A[q][:, q]
    M = arms(A, variant="armsc", nlev=0, droptol_last=0, backend=name)
    np.testing.assert_allclose(A @ M.solve(np.ones(n)), 1, atol=1e-12)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("n", [50, 53])
def test_armsc_keeps_an_exact_lu_whose_error_bound_is_large(name, dtype, n):
    B = np.eye(n, dtype=dtype) - np.tri(n, k=-1)
    B[:, -2:] = B[0, 1] = 1
    B[-2, -1] = B[1, 1] = 0
    q = np.r_[1:n, 0]
    A = B[q][:, q]
    M = arms(A, variant="armsc", nlev=0, droptol_last=0, backend=name)
    np.testing.assert_allclose(A @ M.solve(A[:, -2]), A[:, -2], atol=1e-12)


@pytest.mark.parametrize("name", BACKENDS)
def test_armsc_of_an_empty_matrix(name):
    M = arms(np.empty((0, 0)), variant="armsc", backend=name)
    assert M.solve(np.empty(0)).shape == (0,)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
def test_isolated_zero_block_does_not_depend_on_other_entries(name):
    for a in (1., 4., 1e10):
        M = GeMSLR(np.diag([a, 0.]), p=[0, 1], lev_ptr=[0, 1, 2], rank_k=0, backend=name)
        np.testing.assert_allclose(1 / M.levels[-1]["ilu_C"].D, .02, rtol=1e-15)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
def test_armsc_zero_block_with_couplings_far_above_the_median(name):
    A = _saddle_point(12, 30, 1.)
    d = np.repeat([1e-6, 1e3], [144, 30])
    A = sparse.csr_matrix(sparse.diags(d) @ A @ sparse.diags(d))
    b, steps = A @ np.random.default_rng(0).standard_normal(174), []
    with backend.use_backend(name):
        M = arms(A, variant="armsc", last="ilut", tol_ind=.6, droptol=.1, droptol_last=.1)
        x, info = fgmres(A, b, M=M, tol=1e-8, restart=60, maxiter=60, callback=steps.append)
    assert info == 0 and len(steps) <= 35


@pytest.mark.filterwarnings("ignore:.*(zero or tiny pivot|SuperLU failed|LU .* inaccurate)")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("seed", [123, 162])
def test_armsc_last_level_emptied_by_dropping(name, seed):
    """A circuit with conductances over 12 decades and controlled sources."""
    n, rng = 500, np.random.default_rng(seed)
    i = np.r_[np.arange(n - 1), rng.integers(0, n, 2 * n)]
    j = np.r_[np.arange(1, n), rng.integers(0, n, 2 * n)]
    g, k = 10.**rng.uniform(-6, 6, len(i)), n // 5
    A = sparse.coo_matrix((np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])), (n, n))
    A = A + sparse.diags(10.**rng.uniform(-6, 0, n))
    sources = 10.**rng.uniform(-3, 3, k) * rng.choice([-1, 1], k)
    A = sparse.csr_matrix(A + sparse.coo_matrix((sources, (rng.integers(0, n, k), rng.integers(0, n, k))), (n, n)))
    b = A @ np.ones(n)
    with backend.use_backend(name):
        M = arms(A, variant="armsc")
        x, info = fgmres(A, b, M=M, tol=1e-8, restart=50, maxiter=70)
    assert M.last.n_pivot_replaced == M.last.n > 0
    assert info == 0 and np.linalg.norm(A @ x - b) <= 1.01e-8 * np.linalg.norm(b)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
def test_armsc_dropped_schur_complement_does_not_depend_on_units(name):
    A = _saddle_point(12, 30, .1)
    options = dict(variant="armsc", last="ilut", tol_ind=.6, droptol=.1, droptol_last=.1)
    b = np.random.default_rng(0).standard_normal(174)
    with backend.use_backend(name):
        M = arms(A, **options)
        assert M.n_pivot_replaced == 30
        for c in (2.**-20, 2.**20):
            np.testing.assert_array_equal(c * arms(c * A, **options).solve(b), M.solve(b))


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.float32, np.float64])
def test_armsc_zero_schur_complement_of_any_dtype(name, dtype):
    A = sparse.csr_matrix(np.array([[10, 0, 1], [0, 10, 1], [1, 1, 0]], dtype=dtype))
    with pytest.warns(RuntimeWarning, match="ilut: replaced 1 zero or tiny pivot"):
        M = arms(A, variant="armsc", last="ilut", droptol=.5, tol_ind=.6, backend=name)
    np.testing.assert_allclose(1 / M.last.D, .02, rtol=1e-7)    # its row and column hold ones


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("drop", [0, 1, 2, 3, 4, "matlab"])
@pytest.mark.parametrize("dtype, scale", [(np.complex64, 3e38), (np.complex128, 1.4e308)])
def test_iluc_threshold_of_unrepresentable_pivot(name, drop, dtype, scale):
    A = scale * np.array([[1 + 1j, .7], [.7, 1]], dtype=np.complex128)
    A[1, 0] = 0
    M = iluc(A.astype(dtype), droptol=0, drop=drop, backend=name)
    assert M.U[0, 1] == dtype(A[0, 1])
    M = iluc(A.T.astype(dtype), droptol=0, drop=drop, backend=name)
    assert M.L[1, 0] != 0


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("scale", [2.**1023, 1., 2.**-900])
def test_iluc_replaced_pivot_near_the_overflow_limit(name, scale):
    A = scale * np.array([[1., 0., 1.], [0., 1., 1.], [.001, .001, 0.]])
    B = scale * np.array([[0., 1., 1.], [1., 1., 0.], [1., 0., 1.]])
    with pytest.warns(RuntimeWarning, match="replaced 1 zero or tiny pivot"):
        M = iluc(A, backend=name)
    np.testing.assert_allclose(1 / M.D[2] / scale, .03 * 2.002 / 4, rtol=1e-12)
    with pytest.warns(RuntimeWarning, match="replaced 1 zero or tiny pivot"):
        M = iluc(B, backend=name)
    np.testing.assert_allclose(abs(1 / M.D[0] / scale), 1e-4 + 1e-2, rtol=1e-12)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("factor", [ilu0, iluk, ilut, ilutp, iluc])
@pytest.mark.parametrize("dtype, scale", [(np.complex64, 3e38), (np.complex128, 1.5e308)])
def test_zero_row_next_to_unrepresentable_modulus(name, factor, dtype, scale):
    A = sparse.csr_matrix(np.diag([complex(scale, scale), 0]).astype(dtype))
    with pytest.warns(RuntimeWarning, match="replaced 1 zero or tiny pivot"):
        M = factor(A, backend=name)
    assert M.D.dtype == dtype
    np.testing.assert_allclose(1 / M.D[1], .03 * scale * 2**.5, rtol=1e-6)


@pytest.mark.parametrize("name", BACKENDS)
def test_mean_of_many_single_precision_entries(name):
    if name == "python":
        mean = _TypicalSize(np.full(10**6, .1, np.float32)).times(1)
    else:
        n = 10**6
        A = sparse.diags(np.full(n, .1, np.float32), dtype=np.float32, format="csr")
        A = sparse.vstack([A, sparse.csr_matrix((1, n), dtype=np.float32)], format="csr")
        A = sparse.csr_matrix((A.data, A.indices, A.indptr), shape=(n + 1, n + 1))
        with pytest.warns(RuntimeWarning, match="replaced 1 zero or tiny pivot"):
            mean = 1 / ilu0(A, backend=name).D[n] / .03
    np.testing.assert_allclose(mean, .1, rtol=1e-6)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("ilu_type", ["ilut", "iluk"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gemslr_zero_block_with_tiny_entries(name, ilu_type, dtype):
    tiny = np.finfo(dtype).tiny
    A = sparse.csr_matrix(np.array([[0, tiny / 100], [tiny / 100, 0]], dtype=dtype))
    with pytest.warns(RuntimeWarning) as caught:
        M = GeMSLR(A, p=[0, 1], lev_ptr=[0, 1, 2], rank_k=0, ilu_type=ilu_type, backend=name)
    messages = [str(w.message) for w in caught if "tiny pivot" in str(w.message)]
    assert messages == [f"{ilu_type}: replaced 1 zero or tiny pivot(s), first in row 0"] * 2
    for ilu in (M.levels[0]["ilu_B"], M.levels[1]["ilu_C"]):
        np.testing.assert_allclose(1 / ilu.D, tiny)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("scale", [2.**-30, 1., 2.**30])
def test_arms_zero_schur_row_follows_the_units(name, dtype, scale):
    # The first two pivots cancel the last row exactly.
    A = scale * np.array([[8., 0., 1.], [0., 8., 1.], [1., 1., .25]], dtype=dtype)
    options = dict(nlev=1, bsize=1, tol_dd=.5, last_ordering=False, backend=name)
    with pytest.warns(RuntimeWarning, match="arms: replaced 1 zero or tiny .* in row 2"):
        M = arms(A.astype(dtype), scale=False, **options)
    assert [(level.n, level.nB) for level in M.levels] == [(3, 2)]
    np.testing.assert_allclose(M.last.piv, scale * 2.25 / 3, rtol=1e-6)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype,z", [(np.complex64, 3e38 + 3e38j), (np.complex128, 1.5e308 + 1.5e308j)])
def test_zero_block_next_to_entries_whose_modulus_overflows(name, dtype, z):
    b = np.array([1, 2], dtype=dtype)
    x = [GeMSLR(sparse.csr_matrix(np.array([[0, v], [v, 0]], dtype=dtype)), lev_ptr=[0, 1, 2],
                p=[0, 1], rank_k=0, backend=name).solve(b) for v in (z, z / 2)]
    assert x[1].all()
    np.testing.assert_allclose(2 * x[0], x[1], rtol=100 * np.finfo(dtype).eps)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype,small", [(np.float32, 2e-38), (np.float64, 1e-307), (np.complex128, 1e-307)])
def test_zero_block_next_to_tiny_entries_with_strict_underflow(name, dtype, small):
    A = np.array([[1, small, 1, 0], [0, 1, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=dtype)
    with np.errstate(under="raise"):
        M = GeMSLR(sparse.csr_matrix(A), lev_ptr=[0, 2, 4], p=np.arange(4), rank_k=0, backend=name)
    np.testing.assert_allclose(1 / M.levels[-1]["ilu_C"].D, -1, rtol=1e-6)


@pytest.mark.filterwarnings("ignore:.*zero or tiny pivot")
@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("factor", [
    ilu0, iluk, ilut, ilutp, iluc, lambda A: GeMSLR(A, p=np.arange(4), lev_ptr=[0, 2, 4], rank_k=0),
    lambda A: arms(A, variant="armsc", last="ilut"),
], ids=["ilu0", "iluk", "ilut", "ilutp", "iluc", "gemslr", "armsc"])
@pytest.mark.parametrize("unused", [1., 2.**30, np.nan])
def test_zero_row_ignores_unused_storage(name, factor, unused):
    A = sparse.csr_matrix([[2., 1, 0, 0], [1, 2, 0, 1], [0, 3, 1, 0], [0, 0, 0, 1]])
    A.data[-1] = unused
    A.indptr[-1] -= 1
    with backend.use_backend(name):
        x = factor(A).solve(np.ones(4))
        np.testing.assert_array_equal(x, factor(sparse.csr_matrix(A.toarray())).solve(np.ones(4)))
    assert len(A.data) == A.indptr[-1] + 1


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("scale", [False, True])
def test_arms_cancelled_row_with_fill_among_its_multipliers(name, scale):
    """The fill limit keeps the multiplier of an entry that the row of A does not have."""
    A = np.array([[4., -2, 0, 0], [0, 1, 1, 0], [4, 0, 2 + 2**-51, 1], [0, 0, 1, 1.25]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        M = arms(A, backend=name, droptol=0, nlev=1, bsize=1, scale=scale, tol_dd=0,
                 lfil=[5, 5, 5, 1, 5, 5, 5])
    np.testing.assert_allclose(M.solve(A[:, 3]), [0, 0, 0, 1], atol=1e-14)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("scale", [False, True])
def test_arms_schur_row_of_rounding_errors(name, scale):
    A = np.array([[3., 0., 3.], [0., 4., 2.], [2., .5, 2.]])
    options = dict(nlev=1, bsize=1, tol_dd=.5, last_ordering=False, droptol=.2, scale=scale, backend=name)
    for c in range(1, 20):
        with pytest.warns(RuntimeWarning, match="arms: replaced 1 zero or tiny .* in row 2"):
            M = arms(c * A, **options)
        assert np.abs(M.solve(c * A[:, 2])).max() < 2


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("scale", [False, True])
def test_arms_schur_row_of_many_cancelled_terms(name, scale):
    A = 10*np.eye(32)
    A[:-1, -1] = A[-1, :-1] = 1
    A[-1, -2:] = [.01, 3]       # dropping the .01 leaves 3 - 30/10
    options = dict(nlev=1, bsize=1, tol_dd=.6, last_ordering=False, scale=scale,
                   droptol=[0, 0, 0, .01, 0, 0, 0], backend=name)
    for c in (1, 3, 7, .1):
        with pytest.warns(RuntimeWarning, match="arms: replaced 1 zero or tiny .* in row 31"):
            M = arms(c * A, **options)
        assert np.abs(M.solve(c * A[:, -1])).max() < 2


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("n, pivot", [(3, 2), (3, 8), (32, 8)])
def test_arms_keeps_exact_small_schur_entries(name, dtype, n, pivot):
    # No operation is rounded.
    A = pivot * np.eye(n, dtype=dtype)
    A[:-1, -1] = A[-1, :-1] = 1
    for small in (4, 1, -1):
        small = small * np.finfo(dtype).eps * 4
        A[-1, -1] = (n - 1) / pivot + small
        M = arms(A, nlev=1, bsize=1, tol_dd=0, last_ordering=False, droptol=0, scale=False, backend=name)
        assert M.levels[0].nB == n - 1 and M.n_pivot_replaced == 0
        np.testing.assert_array_equal(M.last.piv, A.dtype.type(small))


def test_arms_cancelled_rows_are_not_computed_twice(monkeypatch):
    module = sys.modules["schurilu.preconditioners.arms"]
    calls, subtract = [], module._subtract_scaled
    monkeypatch.setattr(module, "_subtract_scaled", lambda *a: calls.append(1) or subtract(*a))
    A = sparse.kron(sparse.eye(50), [[3., 0., 3.], [0., 4., 2.], [2., .5, 2.]], format="csr")
    with pytest.warns(RuntimeWarning, match="arms: replaced 50 zero or tiny"):
        arms(A, nlev=1, bsize=1, tol_dd=.5, last_ordering=False, backend="python", scale=False, droptol=.2)
    assert len(calls) == 50


@pytest.mark.parametrize("name", BACKENDS)
def test_arms_keeps_a_small_schur_entry_next_to_cancelled_ones(name):
    # Column 2 cancels to rounding, column 3 has entries in units 1e20 times smaller.
    A = 11 * np.array([[3., 0, 3, 0], [0, 4, 2, 1e-20], [2, 0, 2, 1e-20], [0, 1, 1, 3e-20]])
    M = arms(A, nlev=1, bsize=1, tol_dd=.5, last_ordering=False, droptol=0, scale=False, backend=name)
    assert M.levels[0].nB == 2 and M.n_pivot_replaced == 0


@pytest.mark.parametrize("name", BACKENDS)
def test_arms_schur_row_emptied_by_dropping(name):
    with pytest.warns(RuntimeWarning, match="arms: replaced 1 zero or tiny .* in row 1"):
        M = arms(np.array([[8., 1.], [1., 1.]]), nlev=1, bsize=1, scale=False, last_ordering=False,
                 droptol=[0, 0, 0, 0, 1, 0, 0], backend=name)
    np.testing.assert_array_equal(M.last.piv, 1)
