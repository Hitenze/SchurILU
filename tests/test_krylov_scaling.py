import numpy as np
import pytest
from scipy.sparse import csr_matrix

from schurilu import backend, fgmres, fgmrez, pcg, planczos
from schurilu._arith import _length

BACKENDS = ["python"] + (["cpp"] if backend.compiled_available() else [])


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("exponent", [-600, 600])
@pytest.mark.parametrize("weighted", [False, True])
def test_scaled_ritz_values(implementation, exponent, weighted):
    scale = 2.**exponent
    A = scale * np.array([[2., 1.], [1., 2.]])
    inv = np.diag([1., 9.]) if weighted else None
    expected = [10 - np.sqrt(73), 10 + np.sqrt(73)] if weighted else [1., 3.]
    eigs = planczos(A, [1., 0.], M=inv, m=2, backend=implementation)
    np.testing.assert_allclose(eigs / scale, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("exponent", [-600, 600])
def test_scaled_invariant_subspace(implementation, exponent):
    scale = 2.**exponent
    eigs = planczos(np.diag([scale, -scale]), [1., 0.], m=2, backend=implementation)
    np.testing.assert_array_equal(eigs / scale, [1.])


@pytest.mark.parametrize("implementation", BACKENDS)
def test_subnormal_inverse_action(implementation):
    scale = np.nextafter(0., 1.)
    A = np.array([[2., 1.], [1., 2.]])
    eigs = planczos(A, [1., 0.], M=lambda v: scale * v, m=2, backend=implementation)
    np.testing.assert_array_equal(eigs / scale, [1., 3.])


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("sparse", [False, True])
def test_subnormal_system(implementation, solver, sparse):
    A = np.array([[2., 1.], [1., 2.]])
    expected = np.array([.5, -.25])
    b = A @ expected
    scale = 2.**-1050
    matrix = csr_matrix(A * scale) if sparse else A * scale
    x, info = solver(matrix, b * scale, tol=1e-12, maxiter=2, backend=implementation)
    assert info == 0
    np.testing.assert_allclose(A @ x, b, atol=1e-14)
    np.testing.assert_allclose(x, expected, atol=1e-14)


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
def test_subnormal_initial_residual(implementation, solver):
    tiny = np.nextafter(0., 1.)
    for budget in (0, 1):
        x, info = solver(np.array([[tiny]]), [tiny], x0=[.75], tol=.01,
                         maxiter=budget, backend=implementation)
        assert (info == 0) == (budget == 1)
        assert x[0] == (1. if budget else .75)


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
def test_subnormal_absolute_units(implementation, solver):
    scale = 2.**-1050
    A = np.diag([1., 3.]) * scale
    b = np.full(2, scale)
    history = []
    _, info = solver(A, b, tol=0., atol=.75 * scale, maxiter=1, callback=history.append,
                     backend=implementation)
    assert info == 0
    assert len(history) == 1
    assert .5 * scale < history[0] < .75 * scale


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("scale", [1., .25])
def test_overflow_size_correction(implementation, solver, scale):
    expected = np.array([1.e308])
    x, info = solver(np.eye(1) * scale, expected * scale, x0=-expected,
                     maxiter=1, tol=1e-12, backend=implementation)
    assert info == 0
    np.testing.assert_array_equal(x, expected)


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
def test_subnormal_matrix_normal_rhs(implementation, solver):
    scale = np.nextafter(0., 1.)
    b = np.array([np.finfo(float).tiny])
    x, info = solver(np.array([[scale]]), b, maxiter=1, backend=implementation)
    assert info == 0
    np.testing.assert_array_equal(x, b / scale)


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [fgmres, fgmrez])
@pytest.mark.parametrize("exponent", [-600, 600])
def test_scaled_complex_triangular_solve(implementation, solver, exponent):
    scale = 2.**exponent
    A = np.diag([1., 3.]).astype(np.complex128)
    b = np.array([.5, .75])
    with np.errstate(over="raise", under="raise"):
        x, info = solver(A * scale, b * scale, backend=implementation, maxiter=2, tol=1e-12)
    assert info == 0
    np.testing.assert_allclose(A @ x, b, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_krylov_norm_widens_before_squaring(dtype):
    # Rounding the squares to subnormal float32 before accumulation
    # changes this norm by about 0.4 percent.
    x = np.array([1.e-22, 2.e-22], dtype=dtype)
    if np.iscomplexobj(x):
        x.imag = x.real[::-1]
    expected = np.linalg.norm(x.astype(np.complex128))
    with np.errstate(over="raise", under="raise"):
        np.testing.assert_allclose(_length(x), expected, rtol=1.e-15, atol=0.)


@pytest.mark.parametrize("implementation", BACKENDS)
def test_subnormal_matrix_wider_than_rhs(implementation):
    b = np.array([1.125], dtype=np.float32)
    A = np.array([[2.**-127]])
    x, info = fgmres(A, b, maxiter=1, backend=implementation)
    assert info == 0 and x.dtype == b.dtype
    np.testing.assert_array_equal(A @ x, b)


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("target", [0., 1.])
def test_subnormal_residual_in_mixed_diagonal(implementation, solver, target):
    tiny = np.nextafter(0., 1.)
    A = np.diag([1., tiny])
    b = [0., target * tiny]
    x0 = [0., target + .25]
    for budget in (0, 1):
        x, info = solver(A, b, x0=x0, tol=1e-10, maxiter=budget, backend=implementation)
        assert (info == 0) == (budget == 1)
        np.testing.assert_array_equal(x, [0., target] if budget else x0)


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
def test_subnormal_system_does_not_overflow_absolute_tolerance(implementation, solver):
    tiny = np.nextafter(np.finfo(float).tiny, 0.)
    x0 = np.full(2, 1.5e308)
    A = tiny * np.eye(2)
    assert np.linalg.norm(A @ x0) > 4.1
    x, info = solver(A, np.zeros(2), x0=x0, tol=0, atol=4.1, maxiter=0, backend=implementation)
    assert info != 0
    np.testing.assert_array_equal(x, x0)


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("scale_inverse", [False, True])
def test_subnormal_lanczos_eigenvector(implementation, scale_inverse):
    tiny = np.nextafter(0., 1.)
    A = np.array([[2., 1.], [1., 2.]])
    M = tiny * np.eye(2) if scale_inverse else None
    if not scale_inverse:
        A *= tiny
    eigs = planczos(A, [1., 1.], M=M, m=2, backend=implementation)
    np.testing.assert_array_equal(eigs / tiny, [3.])


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres])
@pytest.mark.parametrize("budget", [0, 1])
def test_wide_matvec_residual(implementation, solver, budget):
    def matvec(x):
        assert x.dtype == np.float32
        return 3. * x.astype(np.float64)

    b = np.ones(1, dtype=np.float32)
    x0 = b / np.float32(3) if not budget else None
    x, info = solver(matvec, b, x0=x0, maxiter=budget, tol=1e-12, backend=implementation)
    assert x.dtype == b.dtype
    assert abs(1. - 3. * float(x[0])) > 1e-12
    assert info != 0


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("zero", [False, True])
def test_underflow_in_initial_product(implementation, solver, zero):
    A = np.array([[2.**-512]])
    b = [0. if zero else 2.**-1074]
    x0 = [(0.5 if zero else 0.75) * 2.**-562]
    for budget in (0, 1):
        x, info = solver(A, b, x0=x0, maxiter=budget, tol=.01, atol=0, backend=implementation)
        assert (info == 0) == (budget == 1)
        if budget:
            assert np.ldexp(x[0].real, 562) == int(not zero)
        else:
            np.testing.assert_array_equal(x, x0)


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
def test_unrelated_tiny_entry_and_large_guess(implementation, solver):
    A = np.eye(3)
    A[1, 2] = A[2, 1] = np.nextafter(0., 1.)
    x, info = solver(A, np.zeros(3), x0=[2.**1000, 0., 0.], maxiter=1, backend=implementation)
    assert info == 0
    np.testing.assert_array_equal(x, np.zeros(3))


@pytest.mark.parametrize("implementation", BACKENDS)
@pytest.mark.parametrize("solver", [pcg, fgmres, fgmrez])
@pytest.mark.parametrize("dtype, exponent", [(np.float32, -125), (np.float64, -1020)])
def test_small_preconditioned_operator(implementation, solver, dtype, exponent):
    A = np.array([[2.**exponent]], dtype=dtype)
    M = np.array([[1. / 32]], dtype=dtype)
    x, info = solver(A, A[:, 0], M=M, maxiter=1, backend=implementation)
    assert info == 0
    np.testing.assert_array_equal(x, [1.])


@pytest.mark.parametrize("implementation", BACKENDS)
def test_empty_ritz_dtype(implementation):
    result = planczos(np.eye(2), np.ones(2, np.float32), m=0, backend=implementation)
    assert result.shape == (0,) and result.dtype == np.float64
