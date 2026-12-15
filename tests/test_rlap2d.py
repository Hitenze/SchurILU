from decimal import Inexact, localcontext

import numpy as np
import pytest

from schurilu.utils import fd3d, rlap2d


class TestRLap2DStructure:
    @pytest.mark.parametrize("theta", [0.37, 0.25, np.float32(0.37)])
    def test_reduces_to_5pt_when_epsilon_one(self, theta):
        nx, ny = 4, 5
        A = rlap2d(nx, ny, epsilon=1.0, theta=theta)
        B = fd3d(nx, ny, 1)
        np.testing.assert_array_equal(A.toarray(), B.toarray())

    def test_theta_zero_axis_aligned_coeffs(self):
        nx, ny = 4, 4
        eps = 3.0
        A = rlap2d(nx, ny, epsilon=eps, theta=0.0)
        M = A.toarray()
        n = nx * ny
        diag = np.diag(M)
        np.testing.assert_array_equal(diag, 2 * (eps + 1) * np.ones(n))
        for j in range(ny):
            for i in range(nx):
                r = j * nx + i
                if i > 0:
                    assert M[r, r - 1] == -1
                if i < nx - 1:
                    assert M[r, r + 1] == -1
                if j > 0:
                    assert M[r, r - nx] == -eps
                if j < ny - 1:
                    assert M[r, r + nx] == -eps
        if nx >= 3 and ny >= 3:
            r = 1 + 1 * nx
            assert M[r, r - nx - 1] == 0
            assert M[r, r - nx + 1] == 0
            assert M[r, r + nx - 1] == 0
            assert M[r, r + nx + 1] == 0

    def test_corners_nonzero_for_rotated_anisotropy(self):
        nx, ny = 5, 5
        A = rlap2d(nx, ny, epsilon=2.0, theta=np.pi / 4)
        M = A.toarray()
        r = 2 + 2 * nx
        assert np.count_nonzero(M[r, :]) == 9
        assert M[r, r - nx - 1] != 0
        assert M[r, r - nx + 1] != 0
        assert M[r, r + nx - 1] != 0
        assert M[r, r + nx + 1] != 0


class TestRLap2DProperties:
    def test_symmetric_spd(self):
        A = rlap2d(4, 4, epsilon=2.5, theta=0.7)
        M = A.toarray()
        np.testing.assert_allclose(M, M.T, rtol=0, atol=1e-14)
        w = np.linalg.eigvalsh(M)
        assert np.all(w > 0)

    def test_shift_reduces_eigenvalues(self):
        A0 = rlap2d(5, 6, epsilon=1.7, theta=0.3, shift=0.0)
        A1 = rlap2d(5, 6, epsilon=1.7, theta=0.3, shift=0.5)
        e0 = np.linalg.eigvalsh(A0.toarray())
        e1 = np.linalg.eigvalsh(A1.toarray())
        np.testing.assert_allclose(e1, e0 - 0.5, rtol=1e-10)

    def test_dtype_respected(self):
        A = rlap2d(3, 4, epsilon=2.0, theta=0.2, dtype=np.float32)
        assert A.dtype == np.float32


@pytest.mark.parametrize("nx, ny", [(3, 1), (1, 3)])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_scaled_shifted_isotropic_strip(nx, ny, dtype):
    A = rlap2d(nx, ny, 1, 0.37, D=np.uint8(2), shift=np.float64(0.5), dtype=dtype)
    assert A.dtype == dtype
    np.testing.assert_array_equal(A.toarray(), [[7.5, -2, 0], [-2, 7.5, -2], [0, -2, 7.5]])


@pytest.mark.parametrize("epsilon", [np.nextafter(1., 0.), np.nextafter(1., 2.)])
def test_weak_anisotropy_keeps_corner_couplings(epsilon):
    A = rlap2d(3, 3, epsilon, np.pi / 4)
    expected = (epsilon - 1) * 0.25 * np.array([-1, 1, 1, -1])
    np.testing.assert_allclose(A.toarray()[4, [0, 2, 6, 8]], expected, atol=0, rtol=5e-16)


@pytest.mark.parametrize("epsilon, theta, scale", [
    (np.float16(40000), np.float16(0.25), 1.),
    (np.nextafter(1., 2.), np.float32(0.37), 1.),
    (np.float32(1e30), 0.25, 1e10),
    (1., 0.37, np.float32(1e38)),
    (float(np.finfo(np.float64).max), 0.003, 1e-300),
    (1e307, 0.3, np.nextafter(0., 1.)),
])
def test_scaled_diffusion_tensor(epsilon, theta, scale):
    A = rlap2d(3, 3, epsilon, theta, D=scale).toarray()
    e, t, d = float(epsilon), float(theta), float(scale)
    angle_cos, angle_sin = np.cos(t), np.sin(t)
    expected = [2 * (d + d * e),
                -(d * e * angle_cos**2 + d * angle_sin**2),
                -(d * e * angle_sin**2 + d * angle_cos**2),
                -(d * (e - 1)) * np.sin(2 * t) / 4]
    np.testing.assert_allclose(A[4, [4, 1, 3, 0]], expected, atol=0, rtol=1e-15)


def test_extended_precision_ratio():
    epsilon = np.nextafter(np.longdouble(1), np.longdouble(2))
    A = rlap2d(3, 3, epsilon, 0., dtype=np.longdouble)
    assert A[4, 1] == -epsilon


@pytest.mark.parametrize("shift", [0.4, np.nextafter(0.4, 0.), np.nextafter(0.4, 1.)])
def test_shift_near_isotropic_diagonal(shift):
    A = rlap2d(1, 1, 1., 0.37, D=0.1, shift=shift)
    assert A[0, 0] == 0.4 - shift
    assert A.nnz == int(shift != 0.4)


@pytest.mark.parametrize("epsilon, scale, shift, expected", [
    (3., 0.1, 0.8, 0.),
    (np.nextafter(1., 2.), 1., 4., 2.**-51),
    (2.**54, 1., 2.**55, 2.),
    (2.**1023, 1., 2.**1023, 2.**1023),
    (float(np.finfo(np.float64).max), 1e-300, 359538626.97246313, 1.9687838584696228e-8),
    (1., 0., np.nextafter(0., 1.), -np.nextafter(0., 1.)),
])
def test_shifted_trace(epsilon, scale, shift, expected):
    A = rlap2d(1, 1, epsilon, 0., D=scale, shift=shift)
    assert A[0, 0] == expected


def test_complex_shift_promotes_real_matrix():
    epsilon = 2.**1023
    A = rlap2d(1, 1, epsilon, 0., shift=complex(epsilon, 1.25))
    assert A.dtype == np.complex128
    assert A[0, 0] == complex(epsilon, -1.25)


@pytest.mark.parametrize("epsilon, units", [(0.5, 3), (3.5, 9)])
def test_subnormal_scale(epsilon, units):
    scale = np.nextafter(0., 1.)
    A = rlap2d(1, 1, epsilon, 0., D=scale)
    assert A[0, 0] == units * scale


def test_subnormal_rotated_stencil():
    scale = np.nextafter(0., 1.)
    A = rlap2d(3, 3, 4., 0.7, D=scale)
    units = [-1, -3, 1, -2, 10, -2, 1, -3, -1]
    np.testing.assert_array_equal(A.toarray()[4], np.array(units) * scale)


def test_tiny_rotation_with_large_scale():
    scale = 2.**600
    theta = np.nextafter(0., 1.)
    A = rlap2d(3, 3, 2., theta, D=scale)
    assert A[4, 2] == scale * theta / 2


@pytest.mark.parametrize("real_exp, imag_exp", [(600, -600), (-600, 600)])
def test_complex_diffusion_components_at_different_scales(real_exp, imag_exp):
    scale = complex(2.**real_exp, 2.**imag_exp)
    stencil = rlap2d(3, 3, 4., 0.7).toarray()[4]
    rotated = rlap2d(3, 3, 4., 0.7, D=scale, dtype=np.complex128).toarray()[4]
    np.testing.assert_array_equal(rotated.real / scale.real, stencil)
    np.testing.assert_array_equal(rotated.imag / scale.imag, stencil)


@pytest.mark.parametrize("epsilon, scale, shift, lower", [
    (1 + 2.**-23, 0.25, -2.**-60, 1.),
    (1., 2.**-152, -2.**-205, 0.),
])
def test_shift_rounds_to_float32(epsilon, scale, shift, lower):
    A = rlap2d(1, 1, epsilon, 0., D=scale, shift=shift, dtype=np.float32)
    assert A[0, 0] == np.nextafter(np.float32(lower), np.float32(np.inf))


def test_extended_precision_shift():
    scale = np.longdouble('0.1')
    with localcontext() as context:
        context.traps[Inexact] = True
        A = rlap2d(1, 1, 1., 0., D=scale, shift=0.25, dtype=np.longdouble)
    assert A[0, 0] == 4 * scale - np.longdouble(0.25)


@pytest.mark.parametrize("integer", [np.int8, np.uint8])
def test_numpy_integer_grid_sizes(integer):
    A = rlap2d(integer(16), integer(16), 1., 0.)
    np.testing.assert_array_equal(A.toarray(), fd3d(16, 16, 1).toarray())


@pytest.mark.parametrize("nx, ny", [(-2, -2), (-1, 0)])
def test_negative_grid_size(nx, ny):
    with pytest.raises(ValueError):
        rlap2d(nx, ny, 1., 0.)


@pytest.mark.parametrize("units, expected", [(1, 1), (3, 2)])
def test_rotation_at_subnormal_angle(units, expected):
    tiny = np.nextafter(0., 1.)
    A = rlap2d(3, 3, 2., units * tiny, D=1.5)
    assert A[4, 2] == expected * tiny


def test_large_integer_anisotropy():
    A = rlap2d(3, 3, 2**100, .7)
    np.testing.assert_array_equal(A.toarray(), rlap2d(3, 3, 2.**100, .7).toarray())


def test_stencil_output_precision():
    A = rlap2d(3, 3, .5, .3)
    B = rlap2d(3, 3, .5, .3, dtype=np.int64)
    assert B.dtype == np.float64
    np.testing.assert_array_equal(B.toarray(), A.toarray())
    C = rlap2d(3, 3, .5, .3, D=1+1j, shift=1j)
    np.testing.assert_allclose(C.toarray(), (1+1j)*A.toarray() - 1j*np.eye(9), rtol=2e-15)
