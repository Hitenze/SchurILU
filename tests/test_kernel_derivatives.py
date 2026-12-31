import numpy as np
import pytest

from schurilu import kernels


@pytest.mark.parametrize("kind,nu", [
    ("gaussian", None), ("matern32", None), ("matern52", None),
    ("matern", 1.1), ("matern", 2.), ("matern", 2.01), ("matern", 68.2),
])
@pytest.mark.parametrize("ard", [True, False])
def test_directional_derivatives(kind, nu, ard):
    rng = np.random.default_rng(93)
    x, y = rng.normal(size=(9, 3)), rng.normal(size=(8, 3))
    ell = np.array([.8, 1.5, 1.2]) if ard else .97
    params = dict(kind=kind, nu=nu, length_scale=ell, amplitude=1.2, block_size=4)
    a = kernels.matrix(x, y, **params)
    eye = np.eye(len(y))
    step = 2.e-5
    delta = step * np.eye(3)

    def fd(f):
        return (f(1.) - f(-1.)) / (2.*step)

    for i in range(3):
        dx = a.derivative("x", axis=i)
        dy = a.derivative("y", axis=i)
        xr = fd(lambda s: kernels.matrix(x + s*delta[i], y, **params) @ eye)
        yr = fd(lambda s: kernels.matrix(x, y + s*delta[i], **params) @ eye)
        np.testing.assert_allclose(dx @ eye, xr, atol=1e-8)
        np.testing.assert_allclose(dy @ eye, yr, atol=1e-8)
        np.testing.assert_allclose(dx.T @ np.eye(len(x)), xr.T, atol=1e-8)
        np.testing.assert_allclose(dy.diag(), yr.diagonal(), atol=1e-8)
        axis = i if ard else None
        change = delta[i] if ard else step
        dl = a.derivative("length_scale", axis=axis)
        expected = fd(lambda s: a.with_params(length_scale=ell+s*change) @ eye)
        np.testing.assert_allclose(dl @ eye, expected, atol=1e-8)
        j = (i+1) % 3
        dxy = a.derivative("xy", axis=(i, j))
        ref = fd(lambda s: kernels.matrix(x, y+s*delta[j], **params).derivative("x", axis=i) @ eye)
        np.testing.assert_allclose(dxy @ eye, ref, atol=1e-8)
        np.testing.assert_allclose(dxy.diag(), ref.diagonal(), atol=1e-8)
        assert dxy.derivative_axis == (i, j)
        np.testing.assert_allclose(dxy.with_params(amplitude=.6) @ eye, .25*ref, atol=1e-8)


@pytest.mark.parametrize("kind,nu,h0", [
    ("gaussian", None, 1.), ("matern32", None, 3.), ("matern52", None, 5./3.),
    ("matern", 1.125, 9.), ("matern", 2., 2.), ("matern", 100., 100./99.),
])
def test_coincident_points_and_skew_symmetry(kind, nu, h0):
    x = np.array([[.1, .2], [.1, .2], [1., .3], [.5, .6], [.3, .5]])
    a = kernels.matrix(x, kind=kind, nu=nu, noise=.75, block_size=2,
                       amplitude=1.5, length_scale=[2., .91])
    dx = a.derivative("x", axis=0)
    assert not dx.is_symmetric and dx.is_self
    k = dx.block(slice(None), slice(None))
    np.testing.assert_allclose(k, -k.T, atol=1e-14)
    np.testing.assert_array_equal(k[:2, :2], 0.)
    for op in [dx, dx.cached(max_bytes=k.nbytes)]:
        np.testing.assert_allclose(op @ np.eye(len(x)), k)
        np.testing.assert_allclose(op.T @ np.eye(len(x)), -k)
    h = a.derivative("xy", axis=(0, 0))
    assert h.is_symmetric
    np.testing.assert_allclose(h.diag(), h0 * 1.5**2 / 4.)
    np.testing.assert_allclose(h.block([0, 1], [0, 1]), h0 * 1.5**2 / 4.)
    np.testing.assert_array_equal(a.derivative("xy", axis=(0, 1)).diag(), 0.)


# Values and first two radial derivatives at 3/4, evaluated independently
# with mpmath at 60 digits. Coordinate partials require sufficient smoothness.
@pytest.mark.parametrize("nu,value,slope,curvature", [
    (.001, .006999767701235086, -.002642007681625458, .003529631090418746),
    (.5, .4723665527410147, -.4723665527410147, .4723665527410147),
    (.65, .5138020144892957, -.5185926392788819, .4605055631245318),
    (1., .5767068787494993, -.5794729879470577, .3807831069029217),
    (1.01, .5780586834305732, -.580599299767621, .3780634928457932),
    (3.718, .7017934004967915, -.618710545786759, -.09082570415063224),
    (24.3, .7471971306063453, -.5769662124010541, -.30434173291851446),
    (50., .7511583845015743, -.5714703468246564, -.3182473306972084),
    (500., .7544743860432088, -.5666692781183023, -.32909241036970893),
    (1.e4, .7548213567545771, -.5661567073421317, -.3301850888477708),
])
def test_general_matern_reference_and_tails(nu, value, slope, curvature):
    x = np.array([.75, 0., 1e-310, 1e-180, 1e-12, 1e4, 1e290])
    a = kernels.matrix(x[:, None], [[0.]], kind="matern", nu=nu)
    cases = [(a, value), (a.derivative("length_scale"), -.75*slope)]
    if nu > .5:
        cases.append((a.derivative("x", axis=0), slope))
    else:
        with pytest.raises(ValueError, match="unsupported"):
            a.derivative("x", axis=0)
    if nu > 1.:
        cases.append((a.derivative("xy", axis=(0, 0)), -curvature))
    else:
        with pytest.raises(ValueError, match="unsupported"):
            a.derivative("xy", axis=(0, 0))
    for op, target in cases:
        z = op @ np.ones(1)
        assert np.isfinite(z).all()
        assert z[-1] == 0.
        np.testing.assert_allclose(z[0], target, atol=1.e-13, rtol=2.e-12)


@pytest.mark.parametrize("kind,nu", [("matern32", 1.5), ("matern52", 2.5)])
def test_half_integer_matern(kind, nu):
    x = np.array([[0., 1.], [1., 1.], [1., 0.], [1.e4, 0.]])
    a = kernels.matrix(x, kind="matern", nu=nu, length_scale=.76, amplitude=2.)
    b = a.with_params(kind=kind)
    for op, other in [(a, b)] + [
        (a.derivative(name, axis=axis), b.derivative(name, axis=axis))
        for name, axis in [("length_scale", None), ("x", 0), ("xy", (0, 0))]
    ]:
        np.testing.assert_allclose(op @ np.eye(len(x)), other @ np.eye(len(x)), atol=1.e-13)


def test_scale_and_partial_validation():
    x = np.ones((3, 2))
    for kw in (dict(kind="matern"), dict(kind="matern", nu=0.), dict(nu=.5),
               dict(kind="matern", nu=2., engine="torch"), dict(length_scale=[.5, 0.]),
               dict(length_scale=[1., 2., 3.]), dict(length_scale=[1., np.nan])):
        with pytest.raises(ValueError):
            kernels.matrix(x, **kw)
    ell = np.array([.2, 1.4])
    a = kernels.matrix(x, length_scale=ell)
    ell.fill(0.)
    np.testing.assert_array_equal(a.length_scale, [.2, 1.4])
    for name, axis in [("x", None), ("x", 2), ("y", True), ("xy", 0), ("xy", (0, 2)),
                       ("length_scale", None), ("noise", 1), ("amplitude", 0)]:
        with pytest.raises((TypeError, ValueError)):
            a.derivative(name, axis=axis)


@pytest.mark.parametrize("kind,nu,curvature", [
    ("gaussian", None, 1.), ("matern32", None, 3.),
    ("matern52", None, 5./3.), ("matern", 3., 1.5),
])
@pytest.mark.parametrize("ard", [False, True])
def test_physical_partials_do_not_square_tiny_amplitudes_first(kind, nu, curvature, ard):
    # Both f² and ell² underflow separately. The mixed diagonal is O(1).
    x = np.array([[0., 0.], [1., .5]])
    ell = np.array([1., 2.]) if ard else 1.
    a = kernels.matrix(x, kind=kind, nu=nu, length_scale=ell)
    unit = 1.e-170
    b = kernels.matrix(x * unit, kind=kind, nu=nu, length_scale=ell * unit, amplitude=unit)
    for name, axis, scale in [("xy", (0, 0), 1.), ("xy", (1, 0), 1.),
                              ("x", 0, unit), ("y", 1, unit),
                              ("length_scale", 0 if ard else None, unit)]:
        expected = a.derivative(name, axis=axis) @ np.eye(2)
        partial = b.derivative(name, axis=axis)
        np.testing.assert_allclose((partial @ np.eye(2)) / scale, expected, atol=1.e-12)
        np.testing.assert_allclose(partial.local_blocks([[0, 1]])[0] / scale, expected,
                                   atol=1.e-12)
    np.testing.assert_allclose(b.derivative("xy", axis=(0, 0)).diag(), curvature)


def test_derivative_scale_outside_range_can_multiply_a_small_slope():
    # f²/ell is ~1e350, but the off-diagonal normalized difference is ~1e-50.
    a = kernels.matrix([[0.], [1.e-200]], amplitude=1.e100, length_scale=1.e-150)
    d = a.derivative("x", axis=0)
    np.testing.assert_allclose(d @ np.eye(2), [[0., 1.e300], [-1.e300, 0.]], rtol=1.e-12)
    with pytest.raises(FloatingPointError, match="kernel derivative"):
        a.derivative("xy", axis=(0, 0)).diag()
