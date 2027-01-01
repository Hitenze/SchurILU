"""Pivots that are zero or so small that their reciprocals overflow."""

import warnings

import numpy as np
import pytest
from scipy import sparse

import schurilu as si
from schurilu import backend

BACKENDS = ["python", pytest.param("cpp", marks=pytest.mark.skipif(
    not backend.compiled_available(), reason="requires C++"))]
TINY = {np.float32: 1e-42, np.float64: 1e-315, np.complex64: 1e-42j, np.complex128: 1e-315j}
CROUT_DROPS = ["matlab", 0, 1, 2, 3, 4]


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", TINY)
@pytest.mark.parametrize("method, options", [
    *((si.iluc, {"drop": drop}) for drop in CROUT_DROPS), (si.ilutp, {"permtol": 0})])
def test_tiny_pivot_is_replaced(name, dtype, method, options):
    A = np.array([[TINY[dtype], 1, 0], [1, 2, 1], [0, 1, 3]], dtype=dtype)
    with pytest.warns(RuntimeWarning, match=r"replaced 1 zero or tiny pivot\(s\), first in row 0"):
        M = method(A, droptol=0, backend=name, **options)
    assert M.n_pivot_replaced == 1 and M.first_pivot_replaced == 0
    # The replacement is about 1e-4 times the size of the row. ILUTP keeps the phase. Crout ILU
    # lets the next pivot grow.
    pivot = 1 / M.D[0]
    assert 1e-5 < abs(pivot) < 2e-4
    phase = 1j if np.iscomplexobj(A) else -1 if method is si.iluc else 1
    np.testing.assert_allclose(pivot / abs(pivot), phase, atol=1e-6)
    np.testing.assert_allclose(M.solve(A @ np.ones(3, dtype)), 1, atol=5e-3)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", TINY)
@pytest.mark.parametrize("method", [si.iluc, si.ilutp])
def test_tiny_pivot_alone_in_its_row(name, dtype, method):
    with pytest.warns(RuntimeWarning, match="replaced 1 zero or tiny"):
        M = method(np.diag(np.array([TINY[dtype], 1], dtype=dtype)), backend=name)
    np.testing.assert_allclose(np.abs(M.D), [1 / np.finfo(dtype).tiny, 1], rtol=1e-6)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype, smallest", [(np.float32, 2.**-127), (np.float64, 2.**-1023)])
@pytest.mark.parametrize("method", [si.iluc, si.ilutp, si.arms])
def test_smallest_invertible_pivot_is_kept(name, dtype, smallest, method):
    A = np.diag(np.array([smallest, 1], dtype=dtype))
    options = {"scale": False, "last_ordering": False} if method is si.arms else {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = method(A, backend=name, **options)
    assert M.n_pivot_replaced == 0 and M.first_pivot_replaced == -1
    np.testing.assert_array_equal(M.solve(A @ np.ones(2, dtype)), [1, 1])


# Elimination cancels the last pivot of the leading block exactly.
CANCELLING = np.array([[0., 0, 1, 1], [1, 0, 0, -1], [-2, 1, 0, 1], [-1, 0, 1, 2]])


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", TINY)
def test_arms_zero_pivot_follows_the_scale_of_the_row(name, dtype):
    options = dict(nlev=1, bsize=1, tol_dd=.3, scale=False, droptol=0, lfil=50, backend=name)
    b = np.array([1., -2, 3, 1])
    solutions = []
    for scale in (2.**-60, 1, 2.**60):
        A = (scale * CANCELLING).astype(dtype)
        with pytest.warns(RuntimeWarning, match=r"arms: replaced 1 zero or tiny .* in row 3"):
            M = si.arms(A, **options)
        assert M.nlev == 1 and M.n_pivot_replaced == 1 and M.first_pivot_replaced == 3
        assert np.min(np.abs(M.levels[0].piv)) == pytest.approx(1e-4 * scale * 4 / 3, rel=1e-6)
        solutions.append(M.solve(scale * b))
    np.testing.assert_array_equal(solutions[0], solutions[1])
    np.testing.assert_array_equal(solutions[2], solutions[1])


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("scale", [False, True])
def test_arms_counts_pivots_of_the_last_level(name, scale):
    with pytest.warns(RuntimeWarning, match=r"arms: replaced 1 zero or tiny .* in row 0"):
        M = si.arms(np.array([[0., 2], [1, 1]]), nlev=0, last_ordering=False, last_pivot=False,
                    scale=scale, backend=name)
    assert M.n_pivot_replaced == 1 and np.isfinite(M.solve(np.ones(2))).all()


@pytest.mark.parametrize("name", BACKENDS)
def test_armsc_counts_pivots(name):
    A = np.eye(6)
    A[4:, 4:] = 1
    with pytest.warns(RuntimeWarning, match="ilut: replaced 1 zero or tiny"):
        M = si.arms(A, variant="armsc", last="ilut", droptol=0, backend=name)
    assert M.n_pivot_replaced == 1 and M.first_pivot_replaced in (4, 5)


@pytest.mark.skipif(not backend.compiled_available(), reason="requires C++")
@pytest.mark.parametrize("scale", [False, True])
def test_arms_backends_agree_on_random_cancellations(scale):
    rng = np.random.default_rng(5)
    replaced = 0
    for _ in range(300):
        A = rng.integers(-2, 3, (6, 6)) * (rng.random((6, 6)) < .6) * 1.
        results = []
        for name in ("python", "cpp"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    results.append(si.arms(A, nlev=2, bsize=1, tol_dd=0, scale=scale,
                                           last_ordering=False, last_pivot=False, backend=name))
                except (ValueError, RuntimeError) as error:
                    results.append(str(error))
        x, y = results
        if isinstance(x, str):
            assert x == y
            continue
        assert x.n_pivot_replaced == y.n_pivot_replaced
        assert x.first_pivot_replaced == y.first_pivot_replaced
        for a, b in zip([*x.levels, x.last], [*y.levels, y.last]):
            np.testing.assert_array_equal(a.piv, b.piv)
        replaced += x.n_pivot_replaced > 0
    assert replaced > 5
