"""Stationary signal kernels. Observation noise belongs to the sample indices."""

from __future__ import annotations

import math

import numpy as np
from scipy import __version__ as _scipy_version
from scipy.spatial.distance import cdist

from ._matern import matern

KINDS = ("gaussian", "matern32", "matern52", "matern")

# Early SciPy versions evaluate weighted Euclidean metrics one pair at a
# time in Python. The standardized Euclidean metric has a compiled loop there.
_WEIGHTED = np.lib.NumpyVersion(_scipy_version) >= "1.8.0"

# Coefficients above this power of two get the tail correction of `signal`.
_TAIL = 64


def _derivative_scale(amplitude, length, axis, dtype):
    """Combine f² with the one or two inverse lengths of a physical partial.

    Keep large powers of two separate until after evaluation. For example
    (f / ell)² can be one even if f² vanishes and 1 / ell² overflows.
    """
    m, e = math.frexp(amplitude)
    m, e = m * m, 2 * e
    indices = axis if isinstance(axis, tuple) else (axis,)
    for j in indices:
        a, b = math.frexp(length[j] if np.ndim(length) else length)
        m, e = m / a, e - b
    if abs(e) < np.finfo(dtype).maxexp - 2:
        return math.ldexp(m, e), 0
    return m, e


def _coefficient(amplitude, length, derivative, axis, dtype):
    if derivative in (None, "amplitude"):
        return (2. * amplitude if derivative else amplitude * amplitude), 0
    return _derivative_scale(amplitude, length, axis, dtype)


def _log2(factor, power):
    return math.frexp(factor)[1] + power


def _finish(value, factor, power, dtype, check=True):
    if factor != 1.:
        value *= factor
    if power:
        np.ldexp(value, power, out=value)
    result = value.astype(dtype, copy=False)
    if check and not np.isfinite(result).all():
        raise FloatingPointError("kernel derivative exceeds the working precision")
    return result


def _difference(X, Y, scales, j, paired):
    a, b = X[..., j], Y[..., j]
    if not paired:
        a, b = a[..., :, None], b[..., None, :]
    diff = a - b
    if scales[j] > 1. and not np.isfinite(diff).all():
        diff *= .5
        np.copyto(diff, a * .5 - b * .5, where=~np.isfinite(diff))
        diff /= scales[j] * .5
    else:
        diff /= scales[j]
    return diff


def _batched_distances(x, y, scales, squared):
    """Fuse a batch of low-dimensional neighborhoods without a (B, k, k, d) array."""
    r = _difference(x, y, scales, 0, False)
    np.square(r, out=r)
    if x.shape[-1] > 1:
        work = np.empty_like(r)
        for j in range(1, x.shape[-1]):
            np.subtract(x[..., :, j, None], y[..., None, :, j], out=work)
            work /= scales[j]
            np.square(work, out=work)
            r += work
    return r if squared else np.sqrt(r, out=r)


def _radius(x, y, scales, paired, scalar, robust, squared):
    """Scaled Euclidean distances without an (n, m, d) work array."""
    # cdist takes differences directly, avoiding cancellation in a
    # Gram-matrix formula for large offsets or closely spaced samples.
    shape = (len(x),) if paired else x.shape[:-1] + (y.shape[-2],)
    small, large = (scales[0], scales[0]) if scalar else (scales.min(), scales.max())
    if not paired and not robust and small >= 1e-70 and large <= 1e70:
        # For small low-dimensional neighborhoods, one broadcast per
        # coordinate costs less than dispatching cdist for every row.
        if x.ndim == 3 and (x.shape[-1] == 1 or (x.shape[-1] <= 3 and x.shape[-2] <= 24)):
            return _batched_distances(x, y, scales, squared)
        metric = "sqeuclidean" if squared else "euclidean"
        kwargs = {}
        if not scalar:
            if _WEIGHTED:
                kwargs["w"] = 1. / np.square(scales)
            else:
                metric, kwargs["V"] = "seuclidean", np.square(scales)
        if x.ndim == 2:
            r = cdist(x, y, metric, **kwargs)
        else:
            r = np.empty(shape)
            for a, b, out in zip(x, y, r):
                cdist(a, b, metric, out=out, **kwargs)
        if scalar:
            r /= scales[0]**2 if squared else scales[0]
        elif squared and not _WEIGHTED:
            np.square(r, out=r)
        return r
    # At extreme scales even a distance of one length unit can underflow
    # or overflow when squared. Normalize each difference before hypot.
    r = np.zeros(shape)
    for j in range(x.shape[-1]):
        np.hypot(r, _difference(x, y, scales, j, paired), out=r)
    return np.square(r, out=r) if squared else r


def _profile(r, kind, nu, mode, shift=0.):
    """k, -k' or the regularized mixed partial factors h and -r h', times exp(shift)."""
    if kind == "matern":
        return matern(r, nu, mode, shift)
    if kind == "gaussian":
        value = np.exp(shift - .5 * r * r)
        if mode == "value":
            return value
        if mode == "slope":
            return value * r
        return value, value * r * r
    scale = math.sqrt(3. if kind == "matern32" else 5.)
    if mode == "value":
        # This branch owns its radius buffer. Reuse it for the polynomial.
        r *= scale
        e = np.negative(r)
        if shift:
            e += shift
        np.exp(e, out=e)
        if kind == "matern52":
            r *= 1. + r / 3.
        r += 1.
        r *= e
        return r
    t = r * scale
    e = np.exp(shift - t)
    if kind == "matern32":
        h = 3. * e
        return r * h if mode == "slope" else (h, h * t)
    h = (5. / 3.) * (1. + t) * e
    return r * h if mode == "slope" else (h, (5. / 3.) * t * t * e)


def _tiny_coordinates(x, y, limit):
    # Differences of distinct floats are bounded below by the spacing
    # at the smaller nonzero magnitude. Also account for a zero endpoint.
    return any(np.any((a != 0.) & (np.abs(a) < limit)) for a in (x, y))


def _scaled_product(h, u, v, factor, power, dtype):
    """Apply the physical coefficient before rounding a tiny quadratic term."""
    c, shift = math.frexp(factor)
    a, p = np.frexp(h)
    b, q = np.frexp(u)
    d, s = (b, q) if u is v else np.frexp(v)
    out = np.ldexp(c * a * b * d, p + q + s + shift + power).astype(dtype, copy=False)
    if not np.isfinite(out).all():
        raise FloatingPointError("kernel derivative exceeds the working precision")
    return out


def signal_with_length(X, Y, kind, length, amplitude, dtype):
    """Evaluate a stationary tile and its scalar length partial together."""
    if not amplitude:
        shape = (len(X), len(Y))
        return np.zeros(shape, dtype=dtype), np.zeros(shape, dtype=dtype)
    x, y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    factor, power = _derivative_scale(amplitude, length, None, dtype)
    if (_tiny_coordinates(x, y, 1.e-130 * max(1., length))
            or max(_log2(factor, power), _log2(amplitude * amplitude, 0)) > _TAIL):
        # The separate calls may use different distance algorithms here.
        return (signal(x, y, kind, length, amplitude, None, dtype),
                signal(x, y, kind, length, amplitude, "length_scale", dtype))
    scales = np.broadcast_to(np.asarray(length, dtype=float), (x.shape[1],))
    with np.errstate(under="ignore", over="ignore"):
        squared = kind == "gaussian"
        r = _radius(x, y, scales, False, True, False, squared)
        np.minimum(r, 1.e8 if squared else 1.e4, out=r)
        if squared:
            value = -.5 * r
            np.exp(value, out=value)
            partial = np.multiply(r, value, out=r)
        else:
            t = r * math.sqrt(3. if kind == "matern32" else 5.)
            e = np.negative(t)
            np.exp(e, out=e)
            if kind == "matern32":
                partial = 3. * e
            else:
                partial = 1. + t
                partial *= 5. / 3.
                partial *= e
            partial *= r
            partial *= r
            if kind == "matern52":
                # Reuse the radius workspace for the quadratic term.
                np.divide(t, 3., out=r)
                r += 1.
                t *= r
            t += 1.
            value = np.multiply(t, e, out=t)
        return (_finish(value, amplitude * amplitude, 0, dtype),
                _finish(partial, factor, power, dtype))


def signal(X, Y, kind, length, amplitude, derivative, dtype, *, paired=False,
           axis=None, nu=None):
    """Signal and physical partials for scalar or per-coordinate length scales."""
    args = X, Y, kind, length, amplitude, derivative, dtype, paired, axis, nu
    result = _signal(*args)
    if derivative == "noise" or not amplitude:
        return result
    factor, power = _coefficient(amplitude, length, derivative, axis, dtype)
    # Far from the diagonal the profile can underflow while its product with
    # a large coefficient does not. Move the coefficient into the exponent there.
    size = _log2(factor, power)
    if size > (_TAIL if dtype == np.float64 else 850):
        lost = np.abs(result) <= math.ldexp(1.e-270, min(size, 1000))
        if lost.any():
            tail = _signal(*args, moved=min(size, 1000))
            np.copyto(result, tail, where=lost & ~np.isnan(tail))
            if not np.isfinite(result).all():
                raise FloatingPointError("kernel derivative exceeds the working precision")
    return result


def _signal(X, Y, kind, length, amplitude, derivative, dtype, paired, axis, nu, moved=0):
    """With `moved`, that power of two of the coefficient goes into the exponent.

    The closed forms then hold beyond one length scale only and give NaN before.
    """
    if kind == "matern" and nu in (1.5, 2.5):
        kind, nu = "matern32" if nu == 1.5 else "matern52", None
    shape = (len(X),) if paired else X.shape[:-1] + (Y.shape[-2],)
    if derivative == "noise" or amplitude == 0.:
        return np.zeros(shape, dtype=dtype)
    x = np.asarray(X, dtype=np.float64)
    y = x if X is Y else np.asarray(Y, dtype=np.float64)
    scales = np.broadcast_to(np.asarray(length, dtype=np.float64), (x.shape[-1],))
    with np.errstate(under="ignore", over="ignore"):
        robust = False
        # Values of low order are not flat at zero distance.
        if kind == "matern" or derivative not in (None, "amplitude"):
            largest = scales.max() if np.ndim(length) else length
            robust = _tiny_coordinates(x, y, 1.e-130 * max(1., largest))
        squared = kind == "gaussian" and axis is None and not robust
        r = _radius(x, y, scales, paired, np.ndim(length) == 0, robust, squared)
        factor, power = _coefficient(amplitude, length, derivative, axis, dtype)
        shift, near = 0., None
        if moved:
            factor, exponent = math.frexp(factor)
            power += exponent - moved
            shift = moved * math.log(2.)
            near = r <= 1. if kind != "matern" else None

        def finish(value):
            if near is not None:
                value[near] = np.nan
            return _finish(value, factor, power, dtype, check=not moved and derivative not in
                           (None, "amplitude"))

        if squared:
            # The Gaussian value needs neither a square root nor a temporary.
            if derivative == "length_scale":
                np.minimum(r, 1.e8, out=r)
                value = np.exp(shift - .5 * r)
                value *= r
            else:
                r *= -.5
                if shift:
                    r += shift
                value = np.exp(r, out=r)
            return finish(value)

        def direction(j):
            delta = _difference(x, y, scales, j, paired)
            return np.divide(delta, r, out=np.zeros_like(r), where=(r > 0.) & np.isfinite(r))

        # All profiles are below float64 range at the cut. For small nu
        # use the Matérn argument sqrt(2*nu) * r instead of r itself.
        cut = 1.e4 if nu is None or nu >= .5 else 1.e4 / math.sqrt(2. * nu)
        radius = np.minimum(r, cut, out=r if axis is None else None)
        cross_axes = derivative == "xy" and axis[0] != axis[1]
        if robust and not moved and kind != "matern" and (derivative == "length_scale" or cross_axes):
            # The normalized radius can be representable while its square
            # rounds to zero. Keep the two components separate in that case.
            def component(j):
                return np.clip(_difference(x, y, scales, j, paired), -cut, cut)

            h, q = _profile(radius, kind, nu, "mixed")
            if derivative == "length_scale":
                u = radius if axis is None else component(axis)
                return _scaled_product(h, u, u, factor, power, dtype)
            i, j = axis
            if kind == "matern32":
                return _scaled_product(-q, direction(i), direction(j), factor, power, dtype)
            cross = h if kind == "gaussian" else (25. / 3.) * np.exp(-math.sqrt(5.) * radius)
            return _scaled_product(-cross, component(i), component(j), factor, power, dtype)
        if derivative == "xy":
            i, j = axis
            h, q = _profile(radius, kind, nu, "mixed", shift)
            u = direction(i)
            v = u if i == j else direction(j)
            value = (h if i == j else 0.) - q * u * v
        elif derivative in ("x", "y", "length_scale"):
            if derivative == "length_scale":
                value = (matern(radius, nu, "length", shift) if kind == "matern"
                         else _profile(radius, kind, nu, "slope", shift) * radius)
                if axis is not None:
                    value *= direction(axis) ** 2
            else:
                g = _profile(radius, kind, nu, "slope", shift)
                value = (-g if derivative == "x" else g) * direction(axis)
        else:
            value = _profile(radius, kind, nu, "value", shift)
        return finish(value)
